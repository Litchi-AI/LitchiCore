"""Blender worker: export solved cloth and bake grain/grip poses into the set."""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    output = args.output_dir.resolve()
    for name in ('replay.abc', 'replay.blend'):
        if (output / name).exists():
            raise FileExistsError(output / name)
    with np.load(output / 'simulation.npz', allow_pickle=False) as data:
        cloth = data['cloth_positions']
        grains, quats = data['grain_positions'], data['grain_quaternions']
        active = data['active']
        faces, fps = data['triangles'], int(data['fps'])
        patches = [data['grip_left'], data['grip_right']]
        jaws = data['jaw_centres'] if 'jaw_centres' in data else None
    # q and -q represent the same rotation, but opposite quaternion keys
    # would interpolate through zero. Keep one continuous hemisphere.
    for frame in range(1, len(quats)):
        flip = np.sum(quats[frame-1]*quats[frame], axis=1) < 0
        quats[frame, flip] *= -1
    count = len(cloth)
    bpy.ops.wm.open_mainfile(filepath=str(args.scene.resolve()), load_ui=False, use_scripts=False)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end, scene.render.fps = 1, count, fps
    bag = bpy.data.objects['ClothBag']
    cache_mod = next(m for m in bag.modifiers if m.type == 'MESH_SEQUENCE_CACHE')
    # The authored file is a geometry/material template. Its old motion cache
    # is not an input to the new simulation or its export.
    cache_mod.show_viewport = cache_mod.show_render = False
    scene.frame_set(1)
    if len(bag.data.vertices) != cloth.shape[1]:
        raise ValueError('Release scene topology does not match the configured B3 bag')
    glyphs = [o for o in scene.objects if o.name.startswith('Grain_')]
    if not glyphs:
        raise ValueError('Release scene has no grain glyph prototypes')
    # Grow the replay population with shared mesh data; no new simulation
    # points are invented here. All glyphs are driven by recorded poses.
    templates = sorted(glyphs, key=lambda obj: obj.name)
    for i in range(len(glyphs), grains.shape[1]):
        obj = templates[i % len(templates)].copy()
        obj.animation_data_clear()
        obj.name = f'Grain_{i:04d}'
        scene.collection.objects.link(obj)
    metadata_path = output / 'metadata.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    if metadata.get('solver') != 'mpm-vbd' or metadata.get('grain_appearance') != 'soybean':
        raise ValueError('Export requires an MPM/VBD soybean simulation')
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from soybean import make_soybean_meshes
    soybean_meshes = make_soybean_meshes(output)
    # Short physics previews may use fewer points. Remove all remaining authored
    # glyph motion so the original release cannot leak into the new simulation.
    for i in range(grains.shape[1], len(glyphs)):
        obj = bpy.data.objects[f'Grain_{i:04d}']
        obj.animation_data_clear()
        obj.hide_render = obj.hide_viewport = True

    # A temporary mesh carries solved positions; the authored cloth keeps its
    # UVs, material slots and thickness modifier.
    mesh = bpy.data.meshes.new('resim_cloth_mesh')
    mesh.from_pydata(cloth[0].tolist(), [], faces.tolist())
    mesh.update()
    animated = bpy.data.objects.new('resim_cloth', mesh)
    scene.collection.objects.link(animated)
    basis = animated.shape_key_add(name='Basis')
    basis.interpolation = 'KEY_LINEAR'
    animated.data.shape_keys.use_relative = False
    for i, vertices in enumerate(cloth[1:], start=2):
        key = animated.shape_key_add(name=f'Frame_{i:04d}')
        key.data.foreach_set('co', vertices.ravel())
        key.interpolation = 'KEY_LINEAR'
    keys = animated.data.shape_keys
    for frame, value in [(1, 0.0), (count, (count - 1) * 10.0)]:
        keys.eval_time = value
        keys.keyframe_insert('eval_time', frame=frame)
    linear(keys)
    bpy.ops.object.select_all(action='DESELECT')
    animated.select_set(True)
    bpy.context.view_layer.objects.active = animated
    bpy.ops.wm.alembic_export(filepath=str(output / 'replay.abc'),
                             start=1, end=count, selected=True, flatten=True,
                             uvs=False, normals=False, face_sets=False,
                             xsamples=1, gsamples=1, sh_open=0.0, sh_close=0.0,
                             as_background_job=False, evaluation_mode='VIEWPORT',
                             use_instancing=False, global_scale=1.0)
    bpy.data.objects.remove(animated, do_unlink=True)
    bpy.data.meshes.remove(mesh)
    before = set(bpy.data.objects)
    bpy.ops.wm.alembic_import(filepath=str(output / 'replay.abc'),
                             relative_path=False, set_frame_range=False,
                             always_add_cache_reader=True, as_background_job=False)
    imported = list(set(bpy.data.objects) - before)
    reader = next(m for o in imported for m in o.modifiers if m.type == 'MESH_SEQUENCE_CACHE')
    cache_mod.cache_file = reader.cache_file
    cache_mod.object_path = reader.object_path
    cache_mod.read_data = {'VERT'}
    cache_mod.show_viewport = cache_mod.show_render = True
    for obj in imported:
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data and data.users == 0:
            bpy.data.meshes.remove(data)

    for i in range(grains.shape[1]):
        obj = bpy.data.objects[f'Grain_{i:04d}']
        obj.animation_data_clear()
        obj['litchisim_direct_pose_replay'] = True
        obj.data = soybean_meshes[i % len(soybean_meshes)]
        # Authored glyphs use OBJECT material overrides. Replacing mesh
        # data alone leaves the old gray shader bound in exported USD.
        for slot in obj.material_slots:
            slot.link = 'DATA'
        obj.modifiers.clear()
        obj.scale = (1., 1., 1.)
        obj.rotation_mode = 'QUATERNION'
        samples = {
            'location': grains[:, i],
            'rotation_quaternion': quats[:, i][:, [3, 0, 1, 2]],
            'hide_render': (~active[:, i])[:, None],
            'hide_viewport': (~active[:, i])[:, None],
        }
        bake_samples(obj, samples, count)
    for i, (name, ids) in enumerate(zip(('GripLeft', 'GripRight'), patches)):
        obj = bpy.data.objects[name]
        obj.animation_data_clear()
        for f in range(count):
            obj.location = jaws[f, i] if jaws is not None else cloth[f, ids].mean(axis=0)
            obj.keyframe_insert('location', frame=f + 1)
        linear(obj)
    scene.render.filepath = '//renders/frame_'
    scene.frame_set(1)
    cache_mod.cache_file.filepath = '//replay.abc'
    bpy.ops.wm.save_as_mainfile(filepath=str(output / 'replay.blend'), relative_remap=False)
    print(f'Exported {count} frames to replay.abc and replay.blend', flush=True)



def bake_samples(owner, samples, count):
    """Write complete replay curves without per-frame dependency-graph tagging."""
    for path, values in samples.items():
        setattr(owner, path, bool(values[0, 0]) if path.startswith('hide_') else values[0])
        owner.keyframe_insert(path, frame=1)
    action = owner.animation_data.action
    frames = np.arange(1, count + 1, dtype=np.float32)
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    values = samples[curve.data_path][:, curve.array_index]
                    curve.keyframe_points.add(count - 1)
                    curve.keyframe_points.foreach_set('co', np.column_stack((frames, values)).ravel())
                    interpolation = 'CONSTANT' if curve.data_path.startswith('hide_') else 'LINEAR'
                    code = curve.keyframe_points[0].bl_rna.properties['interpolation'].enum_items[interpolation].value
                    curve.keyframe_points.foreach_set('interpolation', np.full(count, code, dtype=np.int32))
                    curve.update()


def linear(owner):
    action = owner.animation_data.action
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    for key in curve.keyframe_points:
                        key.interpolation = 'CONSTANT' if curve.data_path in ('hide_render', 'hide_viewport') else 'LINEAR'


if __name__ == '__main__':
    main()
