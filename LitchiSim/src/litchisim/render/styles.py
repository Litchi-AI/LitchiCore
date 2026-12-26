"""Blender render styles."""

from __future__ import annotations

from pathlib import Path

from .base import RenderRecipe, RenderStyle
from .blender import animation as banim
from .blender import camera as bcam
from .blender import lighting as blight
from .blender import materials as bmat
from .blender import scene as bscene
from .cache import Cache


class NaturalStyle(RenderStyle):
    """Honours the recipe's materials, lighting, and camera. Cycles + denoise."""

    def __init__(self, samples: int = 48, res: str = "1280x720",
                 use_gpu: bool = False) -> None:
        self.samples = samples
        self.res = res
        self.use_gpu = use_gpu
        self._objects: list = []
        self._particle_emitters: list = []
        self._line_curves: list[tuple[object, object, "LineSpec"]] = []
        self._dough_objs: list = []   # marching-cubes-driven surfaces

    def setup_scene(self, recipe: RenderRecipe, cache: Cache) -> None:
        bscene.reset()
        bscene.setup_cycles(self.samples, self.res, self.use_gpu,
                            exposure=recipe.lighting.exposure)
        blight.setup(recipe.lighting)
        bcam.setup(recipe.camera)
        self._build_objects(recipe, cache)

    def _build_objects(self, recipe: RenderRecipe, cache: Cache) -> None:
        for spec in recipe.objects:
            if spec.name not in cache.mesh_names:
                print(f"[render] no mesh '{spec.name}' in cache, skipping", flush=True)
                self._objects.append(None)
                continue
            mat = bmat.resolve(spec.material)
            mesh = banim.load_obj_to_mesh(cache.mesh_dir / f"{spec.name}.obj",
                                          view_up=spec.view_up)
            obj = banim.make_object(spec.name, mesh, mat)
            self._objects.append(obj)

        for spec in recipe.particles:
            if spec.name not in cache.particle_names:
                print(f"[render] no particles '{spec.name}' in cache, skipping", flush=True)
                self._particle_emitters.append(None)
                continue
            mat = bmat.resolve(spec.material)
            if spec.reconstruct == "marching_cubes":
                # Per-frame surface mesh, replaced from a sidecar PLY directory.
                obj = banim.make_object(spec.name, _empty_mesh(spec.name), mat)
                self._dough_objs.append((spec, obj))
                self._particle_emitters.append(None)
            else:
                radius = spec.radius or cache.particle_radius(spec.name, 0.005)
                emitter = banim.build_particle_emitter(
                    spec.name, _max_n(cache.particles), mat, radius)
                self._particle_emitters.append(emitter)

        for spec in recipe.lines:
            if spec.name not in cache.line_names and not cache.line_names:
                print(f"[render] no lines '{spec.name}' in cache, skipping", flush=True)
                self._line_curves.append((None, None, spec))
                continue
            radius = spec.radius or cache.line_radius(spec.name, 0.001)
            mat = bmat.resolve(spec.material)
            obj_main, curve_main = banim.make_curve_object(
                spec.name + "_main", radius, mat)
            target_curve = None
            target_obj = None
            if spec.target_index is not None and spec.target_material is not None:
                tmat = bmat.resolve(spec.target_material)
                target_obj, target_curve = banim.make_curve_object(
                    spec.name + "_target", radius, tmat)
            self._line_curves.append(((curve_main, target_curve, spec.target_index),
                                      None, spec))

    def render_frames(self, recipe: RenderRecipe, cache: Cache,
                      out_dir, frame_range=None) -> None:
        import bpy
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        bpy.context.scene.render.fps = int(recipe.fps)

        F = cache.n_frames
        f0, f1 = (0, F) if frame_range is None else frame_range
        f1 = min(f1, F)

        # Pre-resolve marching-cubes ply directories (one per dough spec).
        # We expect a sidecar dir alongside the cache: <stem>_<name>_surface/
        for i in range(f0, f1):
            self._frame(recipe, cache, i)
            out_png = out_dir / f"frame_{i:04d}.png"
            banim.render_to(out_png)
            print(f"[render] frame {i:4d}/{f1}  t={cache.times[i]:.2f}s  -> {out_png.name}",
                  flush=True)
            if (i + 1) % 32 == 0:
                banim.orphans_purge()

    def _frame(self, recipe: RenderRecipe, cache: Cache, i: int) -> None:
        # Effector poses
        for slot, spec in enumerate(recipe.objects):
            obj = self._objects[slot]
            if obj is None:
                continue
            try:
                eidx = cache.mesh_names.index(spec.name)
            except ValueError:
                continue
            banim.apply_pose(obj, cache.pos[i, eidx], cache.quat[i, eidx],
                             view_up=spec.view_up)

        # Particles: spheres path
        # When multiple particle clouds are present, the cache concatenates them
        # along axis=1; we render the whole concatenated set to one emitter.
        for slot, spec in enumerate(recipe.particles):
            emitter = self._particle_emitters[slot]
            if emitter is None:
                continue
            banim.update_particles(emitter, cache.particles[i],
                                   view_up=spec.view_up)

        # Particles: marching-cubes path — pull pre-built PLY from sidecar dir.
        for spec, obj in self._dough_objs:
            ply_dir = cache.path.with_suffix("").with_name(
                cache.path.stem + f"_{spec.name}_surface")
            vf = banim.load_ply_verts_faces(ply_dir / f"frame_{i:04d}.ply")
            if vf is None:
                obj.data.clear_geometry()
            else:
                banim.update_surface_mesh(obj, vf[0], vf[1], view_up=spec.view_up)

        # Lines
        if cache.lines.size and self._line_curves:
            strips = cache.lines[i]   # (S, P, 3)
            S = strips.shape[0]
            for tup, _unused, spec in self._line_curves:
                if tup is None:
                    continue
                main_curve, target_curve, tidx = tup
                if tidx is None or target_curve is None:
                    banim.update_curve_with_strips(main_curve, strips)
                else:
                    mask = [s for s in range(S) if s != tidx]
                    banim.update_curve_with_strips(main_curve, strips[mask])
                    banim.update_curve_with_strips(target_curve, strips[tidx:tidx + 1])


def _empty_mesh(name: str):
    import bpy
    return bpy.data.meshes.new(name + "Mesh")


def _max_n(particles) -> int:
    # Allocate emitter for the max particle count across frames.
    # Cache stacks particles to a fixed N at write time, so this is just shape[1].
    return int(particles.shape[1])


_PARTICLE_RADIUS = 0.0025


class XrayStyle(RenderStyle):
    """Particles as gradient-coloured emissive icospheres + wireframe pin ghosts."""

    def __init__(self, samples: int = 16, res: str = "1280x720",
                 use_gpu: bool = False, engine: str = "cycles") -> None:
        self.samples = samples
        self.res = res
        self.use_gpu = use_gpu
        self.engine = engine
        self._objects: list = []
        self._emitters: list = []

    def setup_scene(self, recipe: RenderRecipe, cache: Cache) -> None:
        bscene.reset()
        if self.engine == "eevee":
            bscene.setup_eevee(self.samples, self.res)
        else:
            bscene.setup_cycles(self.samples, self.res, self.use_gpu, exposure=0.0)
        bscene.world_dark_gradient()
        bcam.setup(recipe.camera)
        self._build(recipe, cache)

    def _build(self, recipe: RenderRecipe, cache: Cache) -> None:
        edge = _emission_material("PinEdge", color=(0.85, 0.85, 0.95, 1.0),
                                  strength=0.9)
        transparent = _transparent_material("PinTransparent")
        for spec in recipe.objects:
            if spec.name not in cache.mesh_names:
                self._objects.append(None)
                continue
            mesh = banim.load_obj_to_mesh(cache.mesh_dir / f"{spec.name}.obj",
                                          view_up=spec.view_up)
            obj = banim.make_object(spec.name, mesh, transparent)
            obj.data.materials.append(edge)
            banim.add_wireframe_modifier(obj, thickness=0.0008, material_offset=1)
            self._objects.append(obj)

        pmat = _particle_emission_material()
        for spec in recipe.particles:
            if spec.name not in cache.particle_names:
                self._emitters.append(None)
                continue
            radius = spec.radius or _PARTICLE_RADIUS
            emitter = banim.build_particle_emitter(
                spec.name, int(cache.particles.shape[1]), pmat, radius)
            self._emitters.append(emitter)

    def render_frames(self, recipe: RenderRecipe, cache: Cache,
                      out_dir, frame_range=None) -> None:
        import bpy
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        bpy.context.scene.render.fps = int(recipe.fps)
        F = cache.n_frames
        f0, f1 = (0, F) if frame_range is None else frame_range
        f1 = min(f1, F)
        for i in range(f0, f1):
            for slot, spec in enumerate(recipe.objects):
                obj = self._objects[slot]
                if obj is None:
                    continue
                try:
                    eidx = cache.mesh_names.index(spec.name)
                except ValueError:
                    continue
                banim.apply_pose(obj, cache.pos[i, eidx], cache.quat[i, eidx],
                                 view_up=spec.view_up)
            for slot, spec in enumerate(recipe.particles):
                emitter = self._emitters[slot]
                if emitter is None:
                    continue
                banim.update_particles(emitter, cache.particles[i],
                                       view_up=spec.view_up)
            out_png = out_dir / f"frame_{i:04d}.png"
            banim.render_to(out_png)
            print(f"[render-xray] frame {i:4d}/{f1}  t={cache.times[i]:.2f}s",
                  flush=True)
            if (i + 1) % 32 == 0:
                banim.orphans_purge()


def _particle_emission_material():
    """Object-Y gradient: cyan at -Y → warm yellow at +Y."""
    import bpy
    m = bpy.data.materials.new("Particle")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.6
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
    map_node = nt.nodes.new("ShaderNodeMapRange")
    map_node.inputs["From Min"].default_value = -0.08
    map_node.inputs["From Max"].default_value = 0.08
    map_node.clamp = True
    nt.links.new(sep.outputs["Y"], map_node.inputs["Value"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.20, 0.65, 0.95, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.98, 0.78, 0.30, 1.0)
    nt.links.new(map_node.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return m


def _transparent_material(name: str):
    import bpy
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(transp.outputs["BSDF"], out.inputs["Surface"])
    if hasattr(m, "blend_method"):
        m.blend_method = "BLEND"
    if hasattr(m, "shadow_method"):
        m.shadow_method = "NONE"
    return m


def _emission_material(name: str, color, strength: float):
    import bpy
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = color
    emit.inputs["Strength"].default_value = float(strength)
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return m
