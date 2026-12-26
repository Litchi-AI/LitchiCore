"""Render the authored scene without rebuilding its geometry or materials."""
from __future__ import annotations

from pathlib import Path
import json

import bpy

from ._timeline import resolve_frames
from ._io import _open_scene, _select_objects


def _configure_cycles_device(requested: str) -> None:
    """Select one compute backend in this worker, without saving preferences."""
    if requested not in {"auto", "cpu", "gpu"}:
        raise ValueError("device must be 'auto', 'cpu', or 'gpu'")
    scene = bpy.context.scene
    if requested == "cpu":
        scene.cycles.device = "CPU"
        print("[render] Cycles device: CPU", flush=True)
        return
    preferences = bpy.context.preferences.addons["cycles"].preferences
    supported = {item[0] for item in preferences.get_device_types(bpy.context)}
    errors = []
    for backend in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        if backend not in supported:
            continue
        try:
            devices = preferences.get_devices_for_type(backend)
        except RuntimeError as exc:
            errors.append(f"{backend}: {exc}")
            continue
        names = [device.name for device in devices if device.type == backend]
        if not names:
            continue
        preferences.compute_device_type = backend
        for device in preferences.devices:
            device.use = device.type == backend
        scene.cycles.device = "GPU"
        print(f"[render] Cycles device: {backend}; {', '.join(names)}", flush=True)
        return
    detail = "; ".join(errors) or "no compatible compute devices found"
    if requested == "gpu":
        raise RuntimeError(f"Cycles GPU requested but unavailable: {detail}")
    scene.cycles.device = "CPU"
    print(f"[render] Cycles device: CPU ({detail})", flush=True)


def _configure_render(mode: str, resolution: tuple[int, int],
                      samples: int | None, camera: str | None,
                      *, device: str | None = None) -> None:
    scene = bpy.context.scene
    if camera is not None:
        obj = scene.objects.get(camera)
        if obj is None or obj.type != "CAMERA":
            raise ValueError(f"camera not found: {camera!r}")
        scene.camera = obj
    if scene.camera is None:
        raise ValueError("scene has no active camera; pass camera= with an existing camera name")
    engines = {"clay": ("BLENDER_WORKBENCH",),
               "eevee": ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"), "cycles": ("CYCLES",)}
    if mode not in engines:
        raise ValueError(f"unknown render mode: {mode}")
    for engine in engines[mode]:
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    else:
        raise RuntimeError(f"Blender {bpy.app.version_string} has no {mode} render engine")
    if mode == "clay":
        shading = scene.display.shading
        shading.light = "STUDIO"
        shading.color_type = "SINGLE"
        shading.single_color = (1.0, 1.0, 1.0)
        shading.show_shadows = True
        shading.show_cavity = True
        shading.cavity_type = "BOTH"
        shading.background_type = "VIEWPORT"
        shading.background_color = (0.05, 0.05, 0.05)
        aa = str(16 if samples is None else samples)
        choices = {item.identifier for item in scene.display.bl_rna.properties["render_aa"].enum_items}
        if aa not in choices:
            raise ValueError(f"Workbench samples must be one of {sorted(choices)}")
        scene.display.render_aa = aa
    elif mode == "eevee":
        scene.eevee.taa_render_samples = 32 if samples is None else samples
    else:
        if device is not None:
            _configure_cycles_device(device)
        scene.cycles.samples = 64 if samples is None else samples
        # Avoid inheriting a GPU-only denoiser from an authored Cycles scene.
        scene.cycles.use_denoising = False
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.use_border = False
    scene.render.use_crop_to_border = False
    scene.render.use_motion_blur = False
    # Render camera images only; source compositor file-output nodes must not
    # write to unrelated artist paths, and the VSE must not replace the camera.
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.use_file_extension = True


def _isolate_geometry(selected: list) -> None:
    names = {obj.name for obj in selected}
    geometry_types = {"MESH", "CURVE", "SURFACE", "META", "FONT", "VOLUME", "POINTCLOUD", "CURVES"}
    def reveal(layer):
        contains_selected = any(obj.name in names for obj in layer.collection.all_objects)
        if contains_selected:
            layer.exclude = False
            layer.hide_viewport = False
            layer.collection.hide_viewport = False
            layer.collection.hide_render = False
            for child in layer.children:
                reveal(child)

    for view_layer in bpy.context.scene.view_layers:
        reveal(view_layer.layer_collection)
    for obj in bpy.context.scene.objects:
        if obj.type in geometry_types or obj.is_instancer:
            obj.hide_render = obj.name not in names
            if obj.name in names:
                obj.hide_viewport = False
                obj.hide_set(False)


def render_scene(source: Path, options: dict) -> list[Path]:
    _open_scene(source)
    scene = bpy.context.scene
    frames = resolve_frames(options["frames"], complete=True)
    output_dir = Path(options["output_dir"])
    indexed = options.get("frame_naming", "source") == "index"
    indices = range(len(frames)) if indexed else frames
    paths = [output_dir / f"frame_{frame:06d}.png" for frame in indices]
    manifest = output_dir / "frames.json"
    for path in [*paths, *([manifest] if indexed else [])]:
        if path.exists():
            raise FileExistsError(path)
    fps = scene.render.fps / scene.render.fps_base
    origin = scene.get("litchisim_time_origin", scene.frame_start)
    _configure_render(options["mode"], tuple(options["resolution"]),
                      options.get("samples"), options.get("camera"),
                      device=options.get("device", "auto"))
    cycles_device = scene.cycles.device if options["mode"] == "cycles" else None
    selected = None
    if options["objects"] or options["collections"]:
        selected = _select_objects(options["objects"], options["collections"])
    output_dir.mkdir(parents=True, exist_ok=True)
    for frame, path in zip(frames, paths):
        scene.frame_set(frame)
        if selected is not None:
            _isolate_geometry(selected)
        # Camera markers and animation may change the active camera/settings.
        _configure_render(options["mode"], tuple(options["resolution"]),
                          options.get("samples"), options.get("camera"))
        if cycles_device is not None:
            scene.cycles.device = cycles_device
        if path.exists():
            raise FileExistsError(path)
        scene.render.filepath = str(path)
        result = bpy.ops.render.render(write_still=True)
        if "FINISHED" not in result:
            raise RuntimeError(f"render did not finish at frame {frame}")
    if indexed:
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump(dict(frames=frames, fps=fps, scene_frame_start=origin,
                           times=[(frame - origin) / fps for frame in frames]), stream, indent=2)
    return paths
