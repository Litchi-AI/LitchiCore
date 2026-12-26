"""Run with Blender: --background INPUT --python resimulate.py -- --output DIR.

All writes go to a new output directory. The release scene supplies initial
shapes, cuff targets and collider animation. No Newton/Warp dependency.
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy

from config import CACHE_OBJECTS
from cloth import run as cloth_run
from tea import run as tea_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new or empty directory")
    parser.add_argument("--stage", choices=["all", "pickup", "handoff", "pot", "press", "tea"], default="all")
    parser.add_argument("--frames", type=int, help="limit each stage to N frames (smoke only)")
    parser.add_argument("--preview", action="store_true", help="render one 640x360 clay preview")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.frames is not None and args.frames < 2:
        parser.error("--frames must be at least 2")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a new or empty output directory: " + str(output))
    scene = bpy.context.scene
    sources = {}
    for filename, (name, modifier, _) in CACHE_OBJECTS.items():
        obj = scene.objects.get(name)
        if obj is None or obj.modifiers.get(modifier) is None:
            raise ValueError("Expected the released tea scene, missing " + name + "/" + modifier)
        sources[filename] = Path(bpy.path.abspath(obj.modifiers[modifier].filepath))
        if not sources[filename].is_file():
            raise FileNotFoundError("Run litchisim demo assets tea --fetch to get the MDD caches for " + str(sources[filename]))
    output.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.recent_files = 0
    bpy.context.preferences.filepaths.use_auto_save_temporary_files = False
    for filename, source in sources.items():
        shutil.copyfile(source, output / filename)
    started = time.perf_counter()
    # Unrelated live cloth is suspended during capture; restore it before save.
    suspended = []
    muted = []
    for obj in scene.objects:
        paths = set()
        for mod in obj.modifiers:
            if mod.type == "CLOTH":
                suspended.append((mod, mod.show_viewport))
                mod.show_viewport = False
                paths.add(mod.path_from_id("show_viewport"))
        animation = obj.animation_data
        if animation and paths:
            actions = [animation.action] if animation.action else []
            actions += [strip.action for track in animation.nla_tracks for strip in track.strips if strip.action]
            curves = list(animation.drivers)
            for action in actions:
                for layer in action.layers:
                    for strip in layer.strips:
                        for bag in strip.channelbags:
                            curves.extend(bag.fcurves)
            for curve in curves:
                if curve.data_path in paths and not curve.mute:
                    muted.append(curve)
                    curve.mute = True
    stages = ["pickup", "handoff", "pot", "press", "tea"] if args.stage == "all" else [args.stage]
    for stage in stages:
        begin = time.perf_counter()
        end = tea_run(scene, output, args.frames) if stage == "tea" else cloth_run(scene, stage, output, args.frames)
        for filename, (name, modifier, _) in CACHE_OBJECTS.items():
            scene.objects[name].modifiers[modifier].filepath = str(output / filename)
        print("STAGE_DONE", stage, "last_frame", end, "seconds", round(time.perf_counter() - begin, 2), flush=True)
    for curve in muted:
        curve.mute = False
    for mod, visible in suspended:
        mod.show_viewport = visible
    bpy.context.window.scene = scene
    scene.frame_set(end)
    destination = output / "pour_tea_resimulated.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(destination), check_existing=False, relative_remap=True)
    if args.preview:
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.render.resolution_x, scene.render.resolution_y = 640, 360
        scene.render.resolution_percentage = 100
        scene.display.shading.light = "STUDIO"
        scene.display.shading.color_type = "SINGLE"
        scene.display.shading.single_color = (.65, .65, .65)
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(output / "preview.png")
        bpy.ops.render.render(write_still=True)
    print("TEA_SAVED", destination, "seconds", round(time.perf_counter() - started, 2), flush=True)


if __name__ == "__main__":
    main()
