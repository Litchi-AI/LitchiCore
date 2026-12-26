"""Blender-side evaluated animation export for the released OVRTX demos.

Executed as a Blender script, never imported by the simulator. Blender reads
the authored animation and caches; no Blender renderer is invoked here.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import hashlib
from pathlib import Path
import sys

import bpy


def _bake_camera(scene, start: int, end: int, override: str | None):
    """Preserve active-camera cuts, constraints and lens animation in one USD camera."""
    scene.frame_set(start)
    source = bpy.data.objects.get(override) if override else scene.camera
    if source is None or source.type != 'CAMERA':
        raise ValueError('release scene requires a valid camera')
    camera = bpy.data.objects.new('ReleaseCamera', source.data.copy())
    camera.data.name = 'ReleaseCamera'
    camera.data.animation_data_clear()
    camera.rotation_mode = 'QUATERNION'
    scene.collection.objects.link(camera)
    samples = []
    renderables = [o for o in scene.objects if o.type in ('MESH', 'CURVE', 'CURVES', 'SURFACE', 'FONT', 'META')]
    visibility = {o.name: [] for o in renderables}
    transforms = {o.name: [] for o in renderables}
    animated = source.data.animation_data is not None
    parent = source
    while parent is not None:
        animated |= parent.animation_data is not None or bool(parent.constraints)
        parent = parent.parent
    if not override:
        animated |= any(m.camera is not None and m.camera != source for m in scene.timeline_markers)
    frames = range(start, end + 1)
    # Camera transforms do not require viewport cloth simulation. Evaluating
    # the release timeline with those legacy solvers enabled can take minutes
    # and replace the authored cache state. Render evaluation remains intact.
    geometry_parenting = any(o.parent_type in ('VERTEX', 'VERTEX_3') for o in scene.objects)
    geometry_constraints = any(
        c.type == 'SHRINKWRAP' or (getattr(c, 'subtarget', '') and
        getattr(getattr(c, 'target', None), 'type', None) == 'MESH')
        for o in scene.objects for c in o.constraints)
    # Rigid world poses do not need mesh deformation. Avoid replaying particle
    # systems and mesh caches during this pass; retain geometry evaluation when
    # vertex parenting or a mesh-dependent constraint actually requires it.
    modifiers = [(m, m.show_viewport) for o in scene.objects for m in o.modifiers
                 if m.type == 'CLOTH' or (o.type == 'MESH' and not
                    (geometry_parenting or geometry_constraints))]
    try:
        for modifier, _ in modifiers:
            modifier.show_viewport = False
        for frame in frames:
            scene.frame_set(frame)
            allowed = set()
            def collect(collection):
                if collection.exclude or collection.collection.hide_render:
                    return
                allowed.update(o.name for o in collection.collection.objects)
                for child in collection.children:
                    collect(child)
            collect(bpy.context.view_layer.layer_collection)
            dg = bpy.context.evaluated_depsgraph_get()
            for obj in renderables:
                visible = obj.name in allowed and not obj.hide_render
                previous = visibility[obj.name]
                if not previous or previous[-1][1] != visible:
                    previous.append([frame, visible])
                if not obj.get('litchisim_direct_pose_replay', False):
                    transforms[obj.name].append([frame, [list(row) for row in obj.evaluated_get(dg).matrix_world]])
            if not animated and frame != start:
                continue
            current = source if override else scene.camera
            evaluated = current.evaluated_get(bpy.context.evaluated_depsgraph_get())
            if evaluated.data.type != source.data.type or evaluated.data.type not in ('PERSP', 'ORTHO'):
                raise ValueError('release cameras must keep one perspective or orthographic projection')
            camera.location, camera.rotation_quaternion, camera.scale = evaluated.matrix_world.decompose()
            for prop in ('location', 'rotation_quaternion', 'scale'):
                camera.keyframe_insert(prop, frame=frame)
            for prop in ('lens', 'sensor_width', 'sensor_height', 'shift_x', 'shift_y', 'clip_start', 'clip_end', 'ortho_scale'):
                setattr(camera.data, prop, getattr(evaluated.data, prop))
                camera.data.keyframe_insert(prop, frame=frame)
            samples.append({'frame': frame, 'ortho_scale': evaluated.data.ortho_scale,
                            'clip_start': evaluated.data.clip_start, 'clip_end': evaluated.data.clip_end})
    finally:
        for modifier, visible in modifiers:
            modifier.show_viewport = visible
    scene.frame_set(start)
    bpy.context.view_layer.update()
    # Blender's USD exporter drops rigid mesh motion inherited from bones when
    # armatures are omitted. Keep evaluated world poses for those links too.
    bone_parented = {o.name for o in renderables if o.parent_type == 'BONE'}
    transforms = {name: values for name, values in transforms.items()
                  if values and (len(visibility[name]) > 1 or name in bone_parented)}
    return camera, samples, visibility, transforms


def _bake_material_assignments(scene, start: int, end: int, visibility=None):
    """Capture material partitions that change with evaluated mesh topology.

    Blender exports animated points/faces but only the initial USD material
    subsets. Geometry Nodes can insert faces before the flesh faces, so those
    initial indices subsequently assign rind to flesh. Evaluate at render
    subdivision levels, and retain only partitions that actually change.
    """
    objects = [o for o in scene.objects if o.type == 'MESH' and len(o.data.materials) > 1
               and (visibility is None or any(visible for _, visible in visibility.get(o.name, [])))
               and any(m.show_render and m.type in ('NODES', 'MESH_SEQUENCE_CACHE',
                       'MESH_CACHE', 'BUILD', 'REMESH', 'BOOLEAN', 'MASK', 'DECIMATE')
                       for m in o.modifiers)]
    if not objects:
        return {}
    settings = []
    for obj in scene.objects:
        for modifier in obj.modifiers:
            settings.append((modifier, modifier.show_viewport,
                             modifier.levels if modifier.type == 'SUBSURF' else None))
            modifier.show_viewport = modifier.show_render and modifier.type != 'CLOTH'
            if modifier.type == 'SUBSURF':
                modifier.levels = modifier.render_levels
    result = {o.name: [] for o in objects}
    try:
        for frame in range(start, end + 1):
            scene.frame_set(frame)
            dg = bpy.context.evaluated_depsgraph_get()
            for obj in objects:
                evaluated = obj.evaluated_get(dg)
                mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=dg)
                try:
                    partitions = {m.name: [] for m in mesh.materials if m}
                    for polygon in mesh.polygons:
                        material = mesh.materials[polygon.material_index]
                        if material is not None:
                            partitions[material.name].append(polygon.index)
                    sample = {'face_count': len(mesh.polygons), 'point_count': len(mesh.vertices),
                              'partitions': partitions}
                    samples = result[obj.name]
                    if not samples or samples[-1][1] != sample:
                        samples.append([frame, sample])
                finally:
                    evaluated.to_mesh_clear()
    finally:
        for modifier, viewport, levels in settings:
            modifier.show_viewport = viewport
            if levels is not None:
                modifier.levels = levels
        scene.frame_set(start)
    return {name: samples for name, samples in result.items() if len(samples) > 1}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--end', type=int, required=True)
    parser.add_argument('--camera')
    parser.add_argument('--bake-materials', action='store_true')
    parser.add_argument('--bake-material', action='append', default=[],
                        help='bake one named procedural material; repeatable')
    parser.add_argument('--bake-object-material', action='append', nargs=2, default=[],
                        metavar=('OBJECT', 'MATERIAL'), help='bake a material only on this object; repeatable')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    if args.end < args.start:
        raise ValueError('end must be greater than or equal to start')
    if args.output.exists():
        raise FileExistsError(args.output)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = args.start, args.end
    scene.frame_set(args.start)
    # Resolve cache paths before exporting, and reject LFS pointers explicitly.
    paths = [bpy.path.abspath(c.filepath) for c in bpy.data.cache_files]
    paths += [bpy.path.abspath(m.filepath) for o in scene.objects
              for m in o.modifiers if m.type == 'MESH_CACHE' and m.show_render]
    for value in sorted(set(paths)):
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(f'missing animation cache: {path}')
        with path.open('rb') as stream:
            if stream.read(42).startswith(b'version https://git-lfs.github.com/spec/v1'):
                raise ValueError(f'fetch Git LFS animation cache before export: {path}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    baked_materials = []
    if args.bake_materials or args.bake_material or args.bake_object_material:
        spec = importlib.util.spec_from_file_location('release_materials', Path(__file__).with_name('usd_materials.py'))
        materials = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(materials)
        for object_name, material_name in args.bake_object_material:
            args.bake_material.append(materials.isolate_object_material(object_name, material_name))
        baked_materials = materials.prepare_materials(
            scene, args.output.parent / 'baked_materials', (args.start + args.end) // 2,
            material_names=None if args.bake_materials else args.bake_material)
    camera, camera_samples, object_visibility, visibility_transforms = _bake_camera(scene, args.start, args.end, args.camera)
    material_assignments = _bake_material_assignments(scene, args.start, args.end, object_visibility)
    # Stable source IDs avoid collisions when different Unicode names are
    # converted to the same ASCII USD identifier.
    for obj in scene.objects:
        obj['litchisim_source_object'] = obj.name
    # Blender's ASCII material identifiers can collapse distinct Unicode names
    # (for example the tea cloth and floor) to the same USD material. Assign
    # stable, collision-free export names in memory and retain the source map.
    material_names = {}
    fully_transparent_materials = []
    for material in list(bpy.data.materials):
        original_name = material.name
        if material.use_nodes:
            output = next((n for n in material.node_tree.nodes
                           if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
            if output and output.inputs['Surface'].is_linked and not output.inputs['Volume'].is_linked:
                shader = output.inputs['Surface'].links[0].from_node
                if (shader.type == 'BSDF_TRANSPARENT' and not shader.inputs['Color'].is_linked
                        and all(abs(v - 1.0) < 1e-6 for v in shader.inputs['Color'].default_value[:3])):
                    fully_transparent_materials.append(original_name)
        export_name = 'LSMat_' + hashlib.sha256(original_name.encode('utf-8')).hexdigest()[:16]
        material_names[original_name] = export_name
        material.name = export_name
    if len(set(material_names.values())) != len(material_names):
        raise ValueError('release material export identifiers collide')
    result = bpy.ops.wm.usd_export(
        filepath=str(args.output), check_existing=False,
        export_animation=True, selected_objects_only=False,
        export_materials=True, export_textures_mode='NEW',
        relative_paths=True, root_prim_path='/World',
        generate_preview_surface=True, evaluation_mode='RENDER',
        export_armatures=False, export_shapekeys=False,
        export_subdivision='TESSELLATE', allow_unicode=False,
        export_custom_properties=True, convert_scene_units='METERS',
    )
    if result != {'FINISHED'} or not args.output.is_file():
        raise RuntimeError(f'USD export failed: {result}')
    metadata = {
        'schema': 'litchisim.release-usd/v1',
        'source_scene': bpy.data.filepath,
        'source_frames_inclusive': [args.start, args.end],
        'fps': scene.render.fps / scene.render.fps_base,
        'camera_name': camera.name,
        'camera_projection': camera.data.type,
        'camera_samples': camera_samples,
        'object_visibility': object_visibility,
        'visibility_transforms': visibility_transforms,
        'material_assignments': material_assignments,
        'material_names': material_names,
        'fully_transparent_materials': fully_transparent_materials,
        'source_aspect_ratio': (scene.render.resolution_x * scene.render.pixel_aspect_x /
                                (scene.render.resolution_y * scene.render.pixel_aspect_y)),
        'source_unit_scale_m': scene.unit_settings.scale_length,
        'blender_version': bpy.app.version_string,
        'animation_caches': sorted(set(paths)),
        'baked_materials': baked_materials,
        'rendering': 'Blender evaluates geometry only; OVRTX renders RGB',
    }
    args.output.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Exported evaluated animation to {args.output}', flush=True)


if __name__ == '__main__':
    main()
