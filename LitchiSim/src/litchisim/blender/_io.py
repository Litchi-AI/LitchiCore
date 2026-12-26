"""Scene IO inside Blender. No simulator or scene-specific knowledge lives here."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import bpy
import numpy as np

from .data import ObjectTrack, SceneData, normalize_frames, validate_data, world_vertices
from ._timeline import complete_range, resolve_frames


def _open_scene(source: Path) -> None:
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)


def _source_digest(source: Path) -> str:
    with source.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _topology_digest(mesh) -> str:
    sizes = np.empty(len(mesh.polygons), dtype="<i8")
    indices = np.empty(len(mesh.loops), dtype="<i8")
    mesh.polygons.foreach_get("loop_total", sizes)
    mesh.loops.foreach_get("vertex_index", indices)
    digest = hashlib.sha256(np.asarray([len(mesh.vertices)], dtype="<i8").tobytes())
    digest.update(sizes.tobytes())
    digest.update(indices.tobytes())
    return digest.hexdigest()


def _select_objects(objects: Sequence[str], collections: Sequence[str]) -> list:
    scene = bpy.context.scene
    selected = {}
    if not objects and not collections:
        return list(scene.objects)
    for name in objects:
        obj = scene.objects.get(name)
        if obj is None:
            raise ValueError(f"object not found in scene: {name!r}")
        selected[obj.name] = obj
    for name in collections:
        collection = scene.collection if name == scene.collection.name else bpy.data.collections.get(name)
        if collection is None:
            raise ValueError(f"collection not found: {name!r}")
        for obj in collection.all_objects:
            if obj.name in scene.objects:
                selected[obj.name] = obj
    if not selected:
        raise ValueError("selection contains no scene objects")
    return list(selected.values())


def _apply_modifier_selection(disable_modifiers: Mapping[str, Sequence[str]] | None) -> None:
    for name, modifiers in (disable_modifiers or {}).items():
        obj = _select_objects([name], [])[0]
        for modifier_name in modifiers:
            modifier = obj.modifiers.get(modifier_name)
            if modifier is None:
                raise ValueError(f"{name}: modifier not found: {modifier_name!r}")
            # This private copy can discard the modifier so animation/drivers
            # cannot re-enable it on a later selected frame.
            obj.modifiers.remove(modifier)


def inspect_scene(source: Path) -> dict[str, object]:
    _open_scene(source)
    scene = bpy.context.scene
    objects = []
    for obj in scene.objects:
        modifiers = []
        for modifier in obj.modifiers:
            info = dict(name=modifier.name, type=modifier.type,
                        viewport=modifier.show_viewport, render=modifier.show_render)
            cache = getattr(modifier, "point_cache", None)
            if cache is not None:
                info["cache_baked"] = cache.is_baked
                info["cache_frames"] = [cache.frame_start, cache.frame_end]
            modifiers.append(info)
        objects.append(dict(name=obj.name, type=obj.type,
                            collections=[c.name for c in obj.users_collection],
                            visible=obj.visible_get(), hide_render=obj.hide_render,
                            vertices=len(obj.data.vertices) if obj.type == "MESH" else 0,
                            modifiers=modifiers, vertex_groups=[g.name for g in obj.vertex_groups]))
    return dict(blender_version=bpy.app.version_string, scene=scene.name,
                frame_start=scene.frame_start, frame_end=scene.frame_end,
                complete_frame_range=list(complete_range()),
                fps=scene.render.fps / scene.render.fps_base,
                meters_per_unit=scene.unit_settings.scale_length,
                camera=scene.camera.name if scene.camera else None, objects=objects)


def _attribute_only_nodes(group, visiting=None) -> bool:
    """Recognize normal/material attribute graphs, including Smooth by Angle."""
    if group is None:
        return False
    visiting = set() if visiting is None else visiting
    if group.name in visiting:
        return False
    visiting = visiting | {group.name}
    for node in group.nodes:
        if node.bl_idname == "GeometryNodeGroup":
            if not _attribute_only_nodes(node.node_tree, visiting):
                return False
        elif node.bl_idname.startswith("GeometryNode"):
            if not (node.bl_idname.startswith("GeometryNodeInput") or node.bl_idname in {
                "GeometryNodeSetShadeSmooth", "GeometryNodeSetMaterial",
                "GeometryNodeSetMaterialIndex", "GeometryNodeStoreNamedAttribute",
                "GeometryNodeRemoveAttribute",
            }):
                return False
    return True


def _require_readable_evaluation(obj, frames: tuple[int, ...]) -> None:
    for modifier in obj.modifiers:
        if not modifier.show_viewport:
            continue
        cache = getattr(modifier, "point_cache", None)
        if modifier.type in {"CLOTH", "SOFT_BODY", "PARTICLE_SYSTEM"}:
            if (cache is None or not cache.is_baked or frames[0] < cache.frame_start
                    or frames[-1] > cache.frame_end):
                raise ValueError(f"{obj.name}/{modifier.name}: bake simulation or disable modifier")
        if modifier.type in {"FLUID", "DYNAMIC_PAINT"}:
            raise ValueError(f"{obj.name}/{modifier.name}: extract a fixed-topology cache first")
        if len(frames) > 1 and modifier.type in {
            "BOOLEAN", "BUILD", "DECIMATE", "REMESH", "WELD", "MASK", "EXPLODE",
            "PARTICLE_INSTANCE", "MESH_TO_VOLUME", "VOLUME_TO_MESH", "SKIN", "NODES",
        }:
            if modifier.type == "NODES" and _attribute_only_nodes(modifier.node_group):
                continue
            raise ValueError(f"{obj.name}/{modifier.name}: stable vertex identity is not supported; "
                             "disable this modifier for sequence reads")
    if obj.rigid_body and bpy.context.scene.rigidbody_world:
        cache = bpy.context.scene.rigidbody_world.point_cache
        if not cache.is_baked:
            raise ValueError(f"{obj.name}: bake rigid body motion before reading transforms")


def _read_track(obj, frames: tuple[int, ...], geometry: str,
                include_vertex_groups: bool, meters_per_unit: float) -> ObjectTrack:
    matrices, positions = [], []
    topology, triangles = None, np.empty((0, 3), dtype=np.int32)
    groups = {}
    if geometry == "evaluated":
        _require_readable_evaluation(obj, frames)
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        if geometry == "evaluated":
            _require_readable_evaluation(obj, frames)
        graph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(graph)
        matrix = np.array(evaluated.matrix_world, dtype=np.float64)
        matrix[:3, 3] *= meters_per_unit
        matrices.append(matrix)
        if obj.type != "MESH":
            continue
        mesh = evaluated.to_mesh() if geometry == "evaluated" else obj.data
        try:
            fingerprint = _topology_digest(mesh)
            if topology is not None and fingerprint != topology:
                raise ValueError(f"{obj.name}: topology changes at frame {frame}")
            if topology is None:
                topology = fingerprint
                mesh.calc_loop_triangles()
                triangles = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
                mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
            vertices = np.empty((len(mesh.vertices), 3), dtype=np.float64)
            mesh.vertices.foreach_get("co", vertices.ravel())
            vertices *= meters_per_unit
            positions.append(vertices)
        finally:
            if geometry == "evaluated":
                evaluated.to_mesh_clear()
    if include_vertex_groups and obj.type == "MESH":
        groups = {group.name: np.zeros(len(obj.data.vertices)) for group in obj.vertex_groups}
        names = {group.index: group.name for group in obj.vertex_groups}
        for vertex in obj.data.vertices:
            for membership in vertex.groups:
                groups[names[membership.group]][vertex.index] = membership.weight
    if not positions:
        vertices = np.empty((1, 0, 3))
    elif all(np.array_equal(positions[0], sample) for sample in positions[1:]):
        vertices = positions[0][None]
    else:
        vertices = np.stack(positions)
    return ObjectTrack(obj.type, geometry, topology, vertices, triangles, np.stack(matrices), groups)


def read_scene(source: Path, options: dict) -> SceneData:
    _open_scene(source)
    scene = bpy.context.scene
    frames = resolve_frames(options["frames"])
    _apply_modifier_selection(options.get("disable_modifiers"))
    selected = _select_objects(options["objects"], options["collections"])
    data = SceneData(
        source_sha256=_source_digest(source), scene_frame_start=int(scene.get("litchisim_time_origin", scene.frame_start)),
        frames=frames, fps=scene.render.fps / scene.render.fps_base,
        meters_per_unit=scene.unit_settings.scale_length,
        objects={obj.name: _read_track(obj, frames, options["geometry"],
                                      options["include_vertex_groups"], scene.unit_settings.scale_length)
                 for obj in selected},
        schema_version=2 if options["frames"] == "complete" or "litchisim_time_origin" in scene else 1,
    )
    validate_data(data)
    return data


def _validate_write_targets(data: SceneData, keep_modifiers: Mapping | None, *, bound_units=False) -> None:
    scene = bpy.context.scene
    if data.schema_version == 1:
        normalize_frames(data.frames, scene.frame_start, scene.frame_end)
    if (data.scene_frame_start != scene.get("litchisim_time_origin", scene.frame_start)
            or not np.isclose(data.fps, scene.render.fps / scene.render.fps_base)
            or (not bound_units and not np.isclose(data.meters_per_unit, scene.unit_settings.scale_length))):
        raise ValueError("source scene timing or units do not match input data")
    keep_modifiers = keep_modifiers or {}
    if set(keep_modifiers) - data.objects.keys():
        raise ValueError("keep_modifiers contains objects that are not being written")
    for name, track in data.objects.items():
        obj = _select_objects([name], [])[0]
        if obj.type != "MESH" or track.object_type != "MESH" or track.geometry != "base":
            raise ValueError(f"{name}: writing requires source base mesh data")
        if obj.library or obj.override_library:
            raise ValueError(f"{name}: make linked objects local before writing")
        if _topology_digest(obj.data) != track.topology_sha256.lower():
            raise ValueError(f"{name}: input topology does not match source control mesh")
        if len(obj.modifiers) and name not in keep_modifiers:
            raise ValueError(f"{name}: explicitly provide keep_modifiers, including an empty list")
        unknown = set(keep_modifiers.get(name, ())) - {m.name for m in obj.modifiers}
        if unknown:
            raise ValueError(f"{name}: unknown modifiers: {sorted(unknown)}")


def _prepare_write_targets(data: SceneData, keep_modifiers: Mapping | None) -> dict:
    targets = {}
    for name in data.objects:
        obj = bpy.context.scene.objects[name]
        obj.data = obj.data.copy()
        obj.data.animation_data_clear()
        if obj.data.shape_keys:
            obj.shape_key_clear()
        # Removing disabled deformations also prevents authored drivers from
        # re-enabling them during playback. The source .blend remains intact.
        keep = (keep_modifiers or {}).get(name, ())
        for modifier in list(obj.modifiers):
            if modifier.name not in keep:
                obj.modifiers.remove(modifier)
        targets[name] = obj
    return targets


def _target_local_vertices(track: ObjectTrack, index: int, obj, meters_per_unit: float) -> np.ndarray:
    graph = bpy.context.evaluated_depsgraph_get()
    matrix = np.array(obj.evaluated_get(graph).matrix_world, dtype=np.float64)
    # Blender matrices use authored units; exchange coordinates use metres.
    inverse = np.linalg.inv(matrix)
    world = world_vertices(track, index) / meters_per_unit
    return world @ inverse[:3, :3].T + inverse[:3, 3]


def _write_snapshot(data: SceneData, output: Path, targets: dict) -> Path:
    scene = bpy.context.scene
    scene.frame_set(data.frames[0])
    for name, obj in targets.items():
        vertices = _target_local_vertices(data.objects[name], 0, obj, data.meters_per_unit)
        obj.data.vertices.foreach_set("co", np.asarray(vertices, dtype=np.float32).ravel())
        obj.data.update()
    scene.frame_start = scene.frame_end = data.frames[0]
    bpy.ops.wm.save_as_mainfile(filepath=str(output), copy=True, relative_remap=False)
    return output


def _write_animation(data: SceneData, output: Path, targets: dict) -> Path:
    """Bake temporary absolute shape keys to Alembic, then remove the proxies.

    Native temporary animation makes the exporter sample every frame without
    frame handlers or dependencies on Python while opening the output scene.
    """
    if not bpy.app.build_options.alembic:
        raise RuntimeError("this Blender build does not include Alembic")
    scene = bpy.context.scene
    proxies = {}
    imported = []
    cache_files = set()
    cache_path = output.with_suffix(".abc")
    try:
        for index, (name, obj) in enumerate(targets.items()):
            mesh = obj.data.copy()
            proxy = bpy.data.objects.new(f"litchisim_cache_{index:03d}", mesh)
            scene.collection.objects.link(proxy)
            proxies[name] = proxy
        for frame_index, frame in enumerate(data.frames):
            scene.frame_set(frame)
            for name, proxy in proxies.items():
                vertices = _target_local_vertices(data.objects[name], frame_index,
                                                   targets[name], data.meters_per_unit)
                key = proxy.shape_key_add(name=f"sample_{frame_index:06d}", from_mix=False)
                key.data.foreach_set("co", np.asarray(vertices, dtype=np.float32).ravel())
                key.interpolation = "KEY_LINEAR"
                keys = proxy.data.shape_keys
                keys.use_relative = False
                keys.eval_time = key.frame
                keys.keyframe_insert(data_path="eval_time", frame=frame)
        for obj in bpy.context.view_layer.objects:
            obj.select_set(False)
        for proxy in proxies.values():
            proxy.select_set(True)
        bpy.context.view_layer.objects.active = next(iter(proxies.values()))
        scene.frame_set(data.frames[0])
        result = bpy.ops.wm.alembic_export(
            filepath=str(cache_path), start=data.frames[0], end=data.frames[-1],
            selected=True, xsamples=1, gsamples=1, sh_open=0.0, sh_close=0.0,
            apply_subdiv=False, triangulate=False, use_instancing=False,
            as_background_job=False, evaluation_mode="VIEWPORT",
        )
        if "FINISHED" not in result:
            raise RuntimeError("Alembic export did not finish")
        # Free the proxy names so the importer can retain their exact names.
        proxy_names = {name: proxy.name for name, proxy in proxies.items()}
        for proxy in proxies.values():
            proxy.name += "_exported"
        before = set(bpy.data.objects)
        try:
            result = bpy.ops.wm.alembic_import(
                filepath=str(cache_path), relative_path=False, set_frame_range=False,
                validate_meshes=False, always_add_cache_reader=True,
                as_background_job=False,
            )
        finally:
            imported = list(set(bpy.data.objects) - before)
        if "FINISHED" not in result:
            raise RuntimeError("Alembic import did not finish")
        readers = {obj.name: obj for obj in imported if obj.type == "MESH"}
        for name, proxy_name in proxy_names.items():
            imported_obj = readers.get(proxy_name)
            if imported_obj is None:
                raise RuntimeError(f"Alembic object not found after import: {proxy_name}")
            reader = next((m for m in imported_obj.modifiers if m.type == "MESH_SEQUENCE_CACHE"), None)
            if reader is None or reader.cache_file is None:
                raise RuntimeError(f"Alembic did not produce a cache reader for {proxy_name}")
            obj = targets[name]
            modifier = obj.modifiers.new("LitchiSim animation", "MESH_SEQUENCE_CACHE")
            modifier.cache_file = reader.cache_file
            modifier.object_path = reader.object_path
            modifier.read_data = {"VERT"}
            modifier.use_vertex_interpolation = False
            modifier.cache_file.override_frame = False
            modifier.cache_file.frame_offset = 0
            cache_files.add(modifier.cache_file)
            # Blender can insert cache modifiers before an appearance node
            # group, so the new modifier is not necessarily the last one.
            obj.modifiers.move(obj.modifiers.find(modifier.name), 0)
    finally:
        for obj in [*imported, *proxies.values()]:
            mesh = obj.data if obj.type == "MESH" else None
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh is not None and mesh.users == 0:
                bpy.data.meshes.remove(mesh)
    scene.frame_start, scene.frame_end = data.frames[0], data.frames[-1]
    scene.frame_set(data.frames[0])
    for cache in cache_files:
        cache.filepath = f"//{cache_path.name}"
    bpy.ops.wm.save_as_mainfile(filepath=str(output), copy=True, relative_remap=False)
    return output


def write_scene(source: Path, data: SceneData, options: dict) -> Path:
    validate_data(data)
    if any(b != a + 1 for a, b in zip(data.frames, data.frames[1:])):
        raise ValueError("animation write requires consecutive integer frames")
    if _source_digest(source) != data.source_sha256.lower():
        raise ValueError("source .blend fingerprint does not match input data")
    output = Path(options["output"]).resolve()
    if output == source.resolve() or output.suffix.lower() != ".blend":
        raise ValueError("output must be a different .blend file")
    for path in (output, output.with_suffix(".abc")):
        if path.exists():
            raise FileExistsError(path)
    _open_scene(source)
    _validate_write_targets(data, options.get("keep_modifiers"))
    # External textures retain their source locations. Only the new Alembic
    # cache is bundle-relative; texture repacking is outside this API.
    bpy.ops.file.make_paths_absolute()
    targets = _prepare_write_targets(data, options.get("keep_modifiers"))
    return _save_derived(output, data, targets)


def _save_derived(output, data, targets):
    if data is not None and data.schema_version == 2:
        bpy.context.scene["litchisim_frame_range"] = [data.frames[0], data.frames[-1]]
        bpy.context.scene["litchisim_time_origin"] = data.scene_frame_start
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".litchisim-write-", dir=output.parent) as directory:
        staged = Path(directory) / output.name
        if data is None:
            bpy.ops.wm.save_as_mainfile(filepath=str(staged), copy=True, relative_remap=False)
            artifacts = [staged]
        elif len(data.frames) == 1:
            _write_snapshot(data, staged, targets)
            artifacts = [staged]
        else:
            _write_animation(data, staged, targets)
            artifacts = [staged.with_suffix(".abc"), staged]
        created = []
        try:
            for artifact in artifacts:
                destination = output.parent / artifact.name
                with destination.open("xb") as target:
                    created.append(destination)
                    with artifact.open("rb") as origin:
                        shutil.copyfileobj(origin, target)
        except Exception:
            for path in created:
                path.unlink(missing_ok=True)
            raise
    return output


def prepare_scene(source: Path, payload: dict | None, options: dict):
    from .binding import SceneBinding
    from .exchange import PreparedSimulation, world_space_surface
    from .motion import MotionData
    from . import _rig

    binding = SceneBinding.from_dict(options["binding"])
    if binding.meters_per_unit is None:
        raise ValueError("simulation preparation requires meters_per_unit")
    _open_scene(source)
    digest = _source_digest(source)
    motion = (MotionData.from_payload(payload) if payload else
              _rig.read_motion(binding, digest, resolve_frames(options["frames"], complete=True)))
    if motion.source_sha256 != digest or motion.binding_sha256 != binding.fingerprint:
        raise ValueError("motion source/binding does not match preparation")
    resolved = _rig.resolve_motion(motion)
    _rig.apply_resolved(resolved)
    frames = motion.frames
    objects, vertex_sets = {}, {}
    for alias in options["objects"]:
        spec = binding.meshes[alias]
        obj = bpy.context.scene.objects[spec.object]
        track = _read_track(obj, frames, "base", True, binding.meters_per_unit)
        if options.get("geometry") == "evaluated":
            # Omit the declared appearance stack, then require exactly the
            # source control topology. Unbaked stateful deformation still fails.
            _apply_modifier_selection({spec.object: spec.keep_modifiers})
            deformed = _read_track(obj, frames, "evaluated", False, binding.meters_per_unit)
            if deformed.topology_sha256 != track.topology_sha256:
                raise ValueError(f"{spec.object}: evaluated control vertex identity differs from base mesh")
            track = replace(track, vertices=deformed.vertices)
        objects[alias] = track
        selections = {name: np.flatnonzero(track.vertex_groups[name] > 0) for name in spec.vertex_groups}
        selections.update({name: np.asarray(ids, dtype=np.int64) for name, ids in spec.vertex_sets.items()})
        vertex_sets[alias] = selections
    colliders = {}
    for alias, spec in binding.colliders.items():
        track = _read_track(bpy.context.scene.objects[spec.object], frames, "evaluated", False, binding.meters_per_unit)
        if spec.world_space:
            track = world_space_surface(track, len(frames))
        if spec.rigid_frame:
            vertices, matrices = [], []
            for index, frame in enumerate(frames):
                bpy.context.scene.frame_set(frame)
                matrix = np.asarray(_rig._world(spec.rigid_frame)).copy()
                matrix[:3, 3] *= binding.meters_per_unit
                inverse = np.linalg.inv(matrix)
                vertices.append(world_vertices(track, index) @ inverse[:3, :3].T + inverse[:3, 3])
                matrices.append(matrix)
            track = replace(track, vertices=np.asarray(vertices), world_from_local=np.asarray(matrices))
        colliders[alias] = track
    geometry = SceneData(digest, motion.scene_frame_start, frames, motion.fps,
                         binding.meters_per_unit, objects, schema_version=2)
    result = PreparedSimulation(resolved, geometry, colliders, vertex_sets)
    result.validate()
    return result


def apply_scene(source: Path, payload: dict, options: dict) -> Path:
    from .binding import SceneBinding
    from .data import MeshUpdates
    from .motion import ResolvedMotion
    from . import _rig

    binding = SceneBinding.from_dict(options["binding"])
    resolved = ResolvedMotion.from_payload(payload["motion"]) if payload["motion"] is not None else None
    updates = MeshUpdates.from_payload(payload["meshes"]) if payload["meshes"] is not None else None
    digest = _source_digest(source)
    for expected in (resolved.motion.source_sha256 if resolved else digest,
                     updates.template.source_sha256 if updates else digest):
        if digest != expected:
            raise ValueError("source fingerprint does not match supplied motion/meshes")
    output = Path(options["output"]).resolve()
    if output == source.resolve() or output.suffix.lower() != ".blend":
        raise ValueError("output must be a different .blend file")
    for path in (output, output.with_suffix(".abc")):
        if path.exists():
            raise FileExistsError(path)
    _open_scene(source)
    _rig.validate_binding(binding)
    scene = bpy.context.scene
    bpy.ops.file.make_paths_absolute()
    if resolved:
        _rig.validate_timing(resolved.motion)
        _rig.apply_resolved(resolved)
    data, targets = None, {}
    frames = resolved.motion.frames if resolved else updates.template.frames
    if updates:
        if not set(updates.template.objects) <= binding.meshes.keys():
            raise ValueError("unbound mesh aliases in updates")
        objects, keep = {}, {}
        for alias, template in updates.template.objects.items():
            spec = binding.meshes[alias]
            obj = scene.objects[spec.object]
            for name in spec.keep_modifiers:
                mod = obj.modifiers[name]
                if mod.type not in {"SUBSURF", "SOLIDIFY", "BEVEL", "TRIANGULATE", "WEIGHTED_NORMAL", "NORMAL_EDIT"}:
                    if mod.type != "NODES" or not _attribute_only_nodes(mod.node_group):
                        raise ValueError(f"{spec.object}/{name}: retained modifier could double-deform simulation")
            matrices = np.repeat(np.eye(4)[None], len(frames), axis=0)
            if updates.spaces[alias] == "local":
                matrices = _read_track(obj, frames, "base", False, updates.template.meters_per_unit).world_from_local
            objects[spec.object] = replace(template, vertices=updates.positions[alias], world_from_local=matrices)
            keep[spec.object] = spec.keep_modifiers
            _rig.override_visibility(spec.hide_objects, hidden=True)
            if spec.hide_objects:
                _rig.override_visibility([spec.object], hidden=False)
        data = replace(updates.template, objects=objects, schema_version=2)
        _validate_write_targets(data, keep, bound_units=True)
        targets = _prepare_write_targets(data, keep)
    if binding.meters_per_unit is not None:
        scene.unit_settings.scale_length = binding.meters_per_unit
    scene["litchisim_frame_range"] = [frames[0], frames[-1]]
    scene["litchisim_time_origin"] = resolved.motion.scene_frame_start if resolved else updates.template.scene_frame_start
    scene.frame_start, scene.frame_end = max(0, frames[0]), max(0, frames[-1])
    scene.frame_set(frames[0])
    return _save_derived(output, data, targets)
