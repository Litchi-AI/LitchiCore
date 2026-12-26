"""Blender-side colored Workbench frames and MP4 of a solved replay.

Run with ``blender --background --python demos/food/banana/render_physics.py --
SOURCE.blend OUTPUT_DIR [--preview-only]``. The replay scene is read-only;
all camera/color/render changes are saved to a second derived scene.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import bpy
import numpy as np


def main() -> None:
    arguments = sys.argv[sys.argv.index("--")+1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--start-frame", type=int, default=-20)
    parser.add_argument("--end-frame", type=int,
                        help="Last rendered frame; defaults to the replay source end")
    parser.add_argument("--preview-frames", type=int, nargs="+",
                        help="Frames to render for a quick prefix or full-run review")
    parser.add_argument("--camera", default="MetricPeelCloseupCamera")
    parser.add_argument("--field-of-view", type=float, default=1.35,
                        help="Multiplier of the source camera field of view")
    parser.add_argument("--resolution", type=int, nargs=2, default=(960, 540))
    parser.add_argument("--ffmpeg", type=Path,
                        help="FFmpeg executable; otherwise use one on PATH")
    parser.add_argument("--vertex-thickness", type=Path,
                        help="NPZ with source-order thickness_m (1495,); drives Solidify")
    args = parser.parse_args(arguments)
    source = args.source.resolve()
    output_dir = args.output_dir.resolve()
    if (not source.is_file() or args.field_of_view <= 0
            or any(n <= 0 for n in args.resolution)
            or (args.end_frame is not None and args.start_frame > args.end_frame)):
        raise ValueError("render needs an existing replay, positive field of view and resolution")
    output_dir.mkdir(parents=True, exist_ok=True)
    render_scene = output_dir / "colored_render_scene.blend"
    video = output_dir / "banana_peel_physics.mp4"
    if render_scene.exists() or video.exists():
        raise FileExistsError("render output already exists; choose a fresh output directory")
    bpy.ops.wm.open_mainfile(filepath=str(source))
    scene = bpy.context.scene
    source_frames = tuple(map(int, scene.get("litchisim_frame_range",
                                            (scene.frame_start, scene.frame_end))))
    if len(source_frames) != 2:
        raise ValueError("replay source needs an inclusive frame range")
    if args.end_frame is None:
        args.end_frame = source_frames[1]
    if not source_frames[0] <= args.start_frame <= args.end_frame <= source_frames[1]:
        raise ValueError("render frames must belong to the replay source timeline")
    ffmpeg = str(args.ffmpeg) if args.ffmpeg else shutil.which("ffmpeg")
    if not args.preview_only and (ffmpeg is None or not Path(ffmpeg).is_file()):
        raise FileNotFoundError("final MP4 needs an FFmpeg executable")
    camera = bpy.data.objects.get(args.camera)
    if camera is None or camera.type != "CAMERA":
        raise ValueError(f"camera {args.camera!r} not found")
    body = bpy.data.objects.get("xiangjiaopi")
    if body is None or body.type != "MESH":
        raise ValueError("animated banana body is required for the follow camera")
    peel = bpy.data.objects.get("xiangjiaopi.001")
    if peel is None or peel.type != "MESH":
        raise ValueError("animated peel is required for physical thickness")
    result_manifest = json.loads((source.parent / "banana_result.json").read_text(encoding="utf-8"))
    thickness_m = float(result_manifest["provenance"]["params"]["peel_thickness_m"])
    if not 0 < thickness_m < .01:
        raise ValueError("rendered peel thickness must be in metres and below 10 mm")
    if args.vertex_thickness is not None:
        with np.load(args.vertex_thickness.resolve(), allow_pickle=False) as field:
            values = np.asarray(field["thickness_m"], dtype=np.float64)
        if (values.shape != (len(peel.data.vertices),) or not np.isfinite(values).all()
                or np.any(values <= 0) or np.any(values >= .01)):
            raise ValueError("render thickness requires positive source-order metres")
        minimum, maximum = float(values.min()), float(values.max())
        group = peel.vertex_groups.new(name="Physical peel thickness field")
        spread = maximum-minimum
        for vertex_id, value in enumerate(values):
            weight = 1. if spread <= 1e-12 else (float(value)-minimum)/spread
            group.add([vertex_id], weight, "REPLACE")
        thickness_m = maximum
    else:
        minimum = maximum = thickness_m
        group = None
    # The replay cache keeps source vertex IDs. Add local thickness only after
    # that cache, toward the banana interior, in this derived render scene.
    solidify = peel.modifiers.new("Physical peel thickness", "SOLIDIFY")
    world_scale = np.asarray(peel.matrix_world.to_scale(), dtype=np.float64)
    if (not np.isfinite(world_scale).all() or np.min(world_scale) <= 0
            or np.ptp(world_scale) > 1e-6 * np.max(world_scale)):
        raise ValueError("physical render thickness requires a positive uniform peel scale")
    solidify.thickness = thickness_m / float(world_scale[0])
    solidify.offset = -1.0
    if group is not None:
        solidify.vertex_group = group.name
        solidify.thickness_vertex_group = minimum/maximum
    # Even offset applies a large miter to narrow, moving corners and can
    # create metre-scale spikes from an otherwise millimetre-scale shell.
    solidify.use_even_offset = False
    scene.frame_set(-20)
    if camera.animation_data is None:
        initial_camera_world = camera.matrix_world.copy()
        camera.parent = body
        camera.matrix_parent_inverse = body.matrix_world.inverted()
        camera.matrix_world = initial_camera_world
    camera.data.lens /= args.field_of_view
    scene.camera = camera
    colors = {
        "xiangjiaopi": (0.93, 0.72, 0.24, 1.),
        "xiangjiaopi.001": (0.94, 0.34, 0.08, 1.),
        "Plane": (0.22, 0.55, 0.76, 1.),
        "Extruded.001": (0.36, 0.39, 0.44, 1.),
        "Extruded.002": (0.36, 0.39, 0.44, 1.),
        "Solid_11": (0.36, 0.39, 0.44, 1.),
        "Solid_12": (0.36, 0.39, 0.44, 1.),
        "Solid_13": (0.36, 0.39, 0.44, 1.),
    }
    for name, color in colors.items():
        obj = bpy.data.objects.get(name)
        if obj is not None:
            obj.color = color
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "OBJECT"
    shading.show_cavity = True
    shading.cavity_type = "BOTH"
    shading.show_shadows = True
    scene.render.resolution_x, scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.color_mode = "RGB"
    scene.render.fps = 24
    scene.render.fps_base = 1.0
    scene.frame_start, scene.frame_end = args.start_frame, args.end_frame
    # The replay cache is stored beside the source .blend. Resolve it before
    # saving this second derived scene in a different output directory.
    bpy.ops.file.make_paths_absolute()
    bpy.ops.wm.save_as_mainfile(filepath=str(render_scene), copy=True,
                                relative_remap=False, check_existing=False)
    preview_dir = output_dir / "previews"
    preview_dir.mkdir()
    preview_frames = args.preview_frames or (
        args.start_frame, min(max(230, args.start_frame), args.end_frame),
        args.end_frame)
    if any(frame < args.start_frame or frame > args.end_frame
           for frame in preview_frames):
        raise ValueError("preview frames must belong to the authored scene")
    for frame in preview_frames:
        scene.frame_set(frame)
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(preview_dir / f"frame_{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
        print("PREVIEW", frame, scene.render.filepath, flush=True)
    if not args.preview_only:
        frames_dir = output_dir / "frames"
        frames_dir.mkdir()
        frames = range(args.start_frame, args.end_frame+1)
        for index, frame in enumerate(frames):
            scene.frame_set(frame)
            scene.render.image_settings.file_format = "PNG"
            scene.render.filepath = str(frames_dir / f"frame_{index:04d}.png")
            bpy.ops.render.render(write_still=True)
            if index % 25 == 0 or index+1 == len(frames):
                print("RENDERED", index+1, "/", len(frames), flush=True)
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                   "-framerate", "24", "-i", str(frames_dir / "frame_%04d.png"),
                   "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(video)]
        subprocess.run(command, check=True)
        print("VIDEO", video, flush=True)
    (output_dir / "render_manifest.json").write_text(json.dumps({
        "source_replay": str(source), "render_scene": str(render_scene),
        "camera": args.camera, "field_of_view_multiplier": args.field_of_view,
        "resolution": args.resolution, "fps": 24,
        "frames": [args.start_frame, args.end_frame],
        "video": str(video) if not args.preview_only else None,
        "shading": "Blender Workbench object colors with cavity and shadows",
        "render_peel_thickness_m": thickness_m,
        "render_peel_uniform_world_scale": float(world_scale[0]),
        "render_peel_local_thickness": solidify.thickness,
        "render_peel_thickness_range_m": [minimum, maximum],
        "render_peel_thickness_field": (str(args.vertex_thickness.resolve())
                                         if args.vertex_thickness else None),
        "render_peel_modifier": solidify.name,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
