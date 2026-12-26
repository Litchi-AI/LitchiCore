"""Scene reset, render engine config, world background."""
from __future__ import annotations

import math


def reset() -> None:
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_cycles(samples: int, res: str, use_gpu: bool, exposure: float = 0.0) -> None:
    import bpy
    w, h = (int(x) for x in res.lower().split("x"))
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.render.resolution_x = w
    s.render.resolution_y = h
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGB"
    s.render.image_settings.color_depth = "8"
    s.cycles.samples = samples
    s.cycles.use_denoising = True
    try:
        s.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    s.view_settings.exposure = float(exposure)
    if use_gpu:
        prefs = bpy.context.preferences.addons.get("cycles")
        if prefs:
            cprefs = prefs.preferences
            for dev_type in ("OPTIX", "CUDA"):
                try:
                    cprefs.compute_device_type = dev_type
                    cprefs.get_devices()
                    enabled = False
                    for d in cprefs.devices:
                        d.use = True
                        enabled = True
                    if enabled:
                        s.cycles.device = "GPU"
                        print(f"[render] Cycles GPU enabled: {dev_type}", flush=True)
                        break
                except Exception as e:
                    print(f"[render] GPU setup {dev_type} failed: {e}", flush=True)


def setup_eevee(samples: int, res: str) -> None:
    import bpy
    w, h = (int(x) for x in res.lower().split("x"))
    s = bpy.context.scene
    s.render.resolution_x = w
    s.render.resolution_y = h
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"
    s.render.engine = "BLENDER_EEVEE"
    try:
        s.eevee.taa_render_samples = max(samples, 8)
    except Exception:
        pass


def world_nishita(elevation_deg: float = 30.0, rotation_deg: float = 120.0,
                  intensity: float = 1.0, strength: float = 1.0) -> None:
    import bpy
    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation = math.radians(elevation_deg)
    sky.sun_rotation = math.radians(rotation_deg)
    sky.sun_intensity = float(intensity)
    sky.sun_size = math.radians(1.5)
    sky.sun_disc = True
    sky.air_density = 1.0
    sky.ozone_density = 1.0
    bg.inputs["Strength"].default_value = float(strength)
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def world_dark_gradient() -> None:
    import bpy
    w = bpy.data.worlds.new("World")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tex = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex.outputs["Generated"], sep.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.30
    ramp.color_ramp.elements[0].color = (0.02, 0.02, 0.04, 1.0)
    ramp.color_ramp.elements[1].position = 0.95
    ramp.color_ramp.elements[1].color = (0.10, 0.12, 0.18, 1.0)
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.7
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def world_flat(color: tuple[float, float, float] = (0.97, 0.97, 0.97),
               strength: float = 1.0) -> None:
    import bpy
    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (color[0], color[1], color[2], 1.0)
    bg.inputs["Strength"].default_value = float(strength)
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def ground_plane(size: float, mat) -> None:
    import bpy
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0.0, 0.0, -0.001))
    plane = bpy.context.active_object
    plane.name = "GroundPlane"
    if plane.data.materials:
        plane.data.materials[0] = mat
    else:
        plane.data.materials.append(mat)
