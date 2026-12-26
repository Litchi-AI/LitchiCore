"""Blender worker: the average colour of every material as Cycles renders it in the trash-bag shot.

For materials whose colour is procedural: the USD export keeps only Principled defaults (tiles and counter
came out white), and export_replay.py replaces those with these measurements. Renders the shot's camera
at one frame with the Diffuse Color, Glossy Color and Material Index passes (each material gets its own pass
index) and averages each pass over each material's pixels.

    blender --background SHOT.blend --python tools/blend_material_albedo.py -- --output-dir DIR [--frame 120]
"""
import argparse
import glob
import json
from pathlib import Path
import sys

import bpy
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=120)
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    out = args.output_dir.resolve()
    scene = bpy.context.scene
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            break
        except TypeError:
            continue
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type != "CPU"
    scene.cycles.device = "GPU"
    scene.cycles.samples = args.samples
    scene.frame_set(args.frame)
    materials = [m for m in bpy.data.materials if m.users]
    for k, mat in enumerate(materials, start=1):
        mat.pass_index = k
    for layer in scene.view_layers:
        layer.use_pass_diffuse_color = True
        layer.use_pass_glossy_color = True
        layer.use_pass_material_index = True
    # Blender 5 writes render passes only through the compositor: one File Output node per pass (a single node
    # with several items wrote the first only), read back with the OpenImageIO module Blender bundles.
    tree = bpy.data.node_groups.new("trash_bag_passes", "CompositorNodeTree")
    scene.compositing_node_group = tree
    scene.render.use_compositing = True
    rl = tree.nodes.new("CompositorNodeRLayers")
    for name in ("Diffuse Color", "Glossy Color", "Material Index"):
        fo = tree.nodes.new("CompositorNodeOutputFile")
        fo.directory = f"{out}/{name.replace(' ', '_')}/"
        fo.file_name = "pass_"
        fo.format.media_type = "IMAGE"
        fo.format.file_format = "OPEN_EXR"
        fo.format.color_depth = "32"
        fo.file_output_items.new("FLOAT" if name == "Material Index" else "RGBA", name)
        tree.links.new(next(o for o in rl.outputs if o.name == name), fo.inputs[name])
    bpy.ops.render.render()
    import OpenImageIO as oiio

    def read(name, count):
        image = oiio.ImageInput.open(sorted(glob.glob(f"{out}/{name.replace(' ', '_')}/*.exr"))[-1])
        px = image.read_image(format="float")
        image.close()
        return px[..., :count]

    diff, gloss = read("Diffuse Color", 3), read("Glossy Color", 3)
    index = np.rint(read("Material Index", 1)[..., 0]).astype(int)
    result = {}
    for k, mat in enumerate(materials, start=1):
        sel = index == k
        if sel.sum() < 20:
            continue
        principled = next((n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None) \
            if mat.use_nodes else None
        base = principled.inputs["Base Color"] if principled else None
        result[mat.name] = dict(
            pixels=int(sel.sum()), diffuse=diff[sel].mean(0).round(4).tolist(), glossy=gloss[sel].mean(0).round(4).tolist(),
            base_linked=bool(base and base.is_linked),
            base_from=base.links[0].from_node.bl_idname if base is not None and base.is_linked else None,
            metallic=float(principled.inputs["Metallic"].default_value) if principled else None,
            roughness=float(principled.inputs["Roughness"].default_value) if principled else None)
    (out / "material_albedo.json").write_text(json.dumps(result, indent=1))
    print(f"{len(result)} materials seen -> {out / 'material_albedo.json'}", flush=True)


if __name__ == "__main__":
    main()
