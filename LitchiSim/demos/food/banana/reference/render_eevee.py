"""Render the selected repaired animation with its packed PBR maps in EEVEE."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import bpy
from mathutils import Vector
import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO), str(REPO / 'src')]
from demos.food.banana.reference.context import paths
globals().update(paths())
from demos.food.banana.render_surface import add_closed_seam_render_surface, validate_seam_pair_spacing
SOURCE = OUT / 'candidate_04/preview/colored_render_scene.blend'
FRAMES = (180, 245, 280, 315, 402)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signatures():
    records = {}
    scene = bpy.context.scene
    for frame in FRAMES:
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        objects = {}
        for name in ('xiangjiaopi', 'xiangjiaopi.001'):
            obj = bpy.data.objects[name]
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.to_mesh()
            co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
            mesh.vertices.foreach_get('co', co)
            uv = np.empty(2 * len(mesh.uv_layers.active.data), dtype=np.float32)
            mesh.uv_layers.active.data.foreach_get('uv', uv)
            matrix = np.asarray(evaluated.matrix_world, dtype=np.float64)
            objects[name] = {'vertices': len(mesh.vertices), 'co_sha256': hashlib.sha256(co.tobytes()).hexdigest(),
                'uv_sha256': hashlib.sha256(uv.tobytes()).hexdigest(),
                'matrix_sha256': hashlib.sha256(matrix.tobytes()).hexdigest()}
            evaluated.to_mesh_clear()
        camera_matrix = np.asarray(scene.camera.matrix_world, dtype=np.float64)
        objects['camera'] = hashlib.sha256(camera_matrix.tobytes()).hexdigest()
        for obj in scene.objects:
            if obj.type == 'ARMATURE':
                matrices = np.asarray([np.asarray(bone.matrix, dtype=np.float64)
                                       for bone in obj.pose.bones])
                objects[obj.name] = hashlib.sha256(matrices.tobytes()).hexdigest()
        records[str(frame)] = objects
    return records


def area_light(name, position, target, energy, size, color, parent):
    data = bpy.data.lights.new(name, 'AREA')
    data.energy, data.shape, data.size, data.color = energy, 'DISK', size, color
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = position
    obj.rotation_euler = (target - position).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.view_layer.update()
    world = obj.matrix_world.copy()
    obj.parent = parent
    obj.matrix_parent_inverse = parent.matrix_world.inverted()
    obj.matrix_world = world
    bpy.context.view_layer.update()
    assert (obj.matrix_world.translation - position).length < 1e-6
    direction = obj.matrix_world.to_quaternion() @ Vector((0, 0, -1))
    assert direction.dot((target - position).normalized()) > .99999
    return obj


parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=('prepare', 'animate'), required=True)
parser.add_argument('--variant', default='render_01')
parser.add_argument('--exposure', type=float, default=0.)
args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
folder = OUT / args.variant
assert folder.parent == OUT
scene_path = folder / 'eevee_textured_scene.blend'
manifest_path = folder / 'render_manifest.json'

if args.mode == 'prepare':
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir()
    bpy.ops.wm.open_mainfile(filepath=str(SOURCE))
    before = signatures()
    result_path = OUT / 'candidate_04/banana_result.npz'
    qa = json.loads((OUT / 'candidate_04/final_qa.json').read_text())
    assert len(qa['gates']) == 36 and all(qa['gates'].values())
    with np.load(OUT / 'seam_pairs.npz') as pairs:
        exact = pairs['rest_gaps'] < 1e-5
        skin_ids, strip_ids = pairs['skin_ids'][exact], pairs['strip_ids'][exact]
    with np.load(result_path) as result:
        frames = result['frames']
        body_points = result['body_world_m'][:, skin_ids].astype(np.float64)
        peel_points = result['peel_world_m'][:, strip_ids].astype(np.float64)
    threshold = .0001
    gaps = np.linalg.norm(peel_points - body_points, axis=2)
    opened = gaps > threshold
    opening_frames = np.where(opened.any(axis=0), frames[opened.argmax(axis=0)], np.inf)
    first_contact = qa['measurements']['first_pad_approach']['frame_near']
    precontact = frames < first_contact
    eligible = frames[:, None] < opening_frames[None]
    spacing = validate_seam_pair_spacing(body_points, peel_points, max_gap_m=threshold, eligible=eligible)
    seam_report = {'paired_exterior_vertices': len(skin_ids), 'threshold_world_m': threshold,
        'precontact_max_gap_m': float(gaps[precontact].max()),
        'opening_frames': [None if np.isinf(f) else int(f) for f in opening_frames],
        'spacing': spacing, 'source_result_sha256': digest(result_path),
        'pair_asset_sha256': digest(OUT / 'seam_pairs.npz'),
        'irreversible_opening': True, 'inner_surface_and_core_excluded': True}
    (folder / 'seam_visibility.json').write_text(json.dumps(seam_report, indent=2))
    assert seam_report['precontact_max_gap_m'] <= threshold, seam_report
    bpy.context.scene.frame_set(180)
    seam_modifier = add_closed_seam_render_surface(
        bpy.data.objects['xiangjiaopi'], bpy.data.objects['xiangjiaopi.001'],
        skin_ids.tolist(), strip_ids.tolist(), max_gap_m=threshold,
        opening_frames=opening_frames.tolist())
    seam_report['body_uniform_world_scale'] = seam_modifier['body_uniform_world_scale']
    seam_report['node_merge_distance_local'] = seam_modifier.node_group.nodes['Merge by Distance'].inputs['Distance'].default_value
    (folder / 'seam_visibility.json').write_text(json.dumps(seam_report, indent=2))
    scene = bpy.context.scene
    assert scene.camera.name == 'PhysicalPeelSideCamera'
    scene.frame_set(245)
    camera = scene.camera
    body = bpy.data.objects['xiangjiaopi']
    focus = sum((body.matrix_world @ Vector(corner) for corner in body.bound_box), Vector()) / 8
    rotation = camera.matrix_world.to_quaternion()
    lights = []
    for name, offset, power, size, color in (
        ('Texture review key', (.14, .18, .23), 25., .20, (1., .96, .88)),
        ('Texture review fill', (-.18, .03, .18), 10., .24, (.86, .92, 1.)),
        ('Texture review rim', (.05, .16, -.18), 18., .16, (1., 1., 1.)),
    ):
        light = area_light(name, focus + rotation @ Vector(offset), focus, power, size, color, camera)
        lights.append({'name': light.name, 'power_w': power, 'size_m': size, 'camera_relative_offset_m': offset})
    world = bpy.data.worlds.new('Texture review neutral world')
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (.055, .065, .085, 1.)
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = .35
    scene.world = world
    material = bpy.data.objects['xiangjiaopi.001'].active_material
    maps = []
    for node in material.node_tree.nodes:
        if node.type != 'TEX_IMAGE':
            continue
        image = node.image
        # Reading size initializes Blender's lazily loaded packed image pixels.
        assert image and image.packed_file and min(image.size) > 0 and image.has_data
        if 'Roughness' in image.name or 'NormalOpenGl' in image.name:
            image.colorspace_settings.name = 'Non-Color'
        maps.append({'name': image.name, 'size': list(image.size), 'packed_sha256': hashlib.sha256(image.packed_file.data).hexdigest(),
                     'color_space': image.colorspace_settings.name})
    assert len(maps) == 3
    scene.render.engine = 'BLENDER_EEVEE'
    scene.eevee.taa_render_samples = 128
    scene.eevee.use_raytracing = False
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.view_settings.exposure = args.exposure
    scene.render.resolution_x, scene.render.resolution_y = 1280, 720
    scene.render.resolution_percentage = 100
    scene.render.fps, scene.render.fps_base = 24, 1.
    scene.frame_start, scene.frame_end = 180, 402
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.compression = 35
    assert signatures() == before, 'Geometry, UVs, camera and hand poses must be preserved'
    bpy.ops.file.make_paths_absolute()
    for cache in bpy.data.cache_files:
        cache.filepath = bpy.path.relpath(cache.filepath, start=str(folder))
    bpy.ops.wm.save_as_mainfile(filepath=str(scene_path), copy=False, relative_remap=False, check_existing=False)
    manifest = {'source_scene': str(SOURCE), 'source_sha256': digest(SOURCE), 'script_sha256': digest(Path(__file__)),
        'scene': str(scene_path), 'scene_sha256': digest(scene_path), 'engine': scene.render.engine,
        'samples': scene.eevee.taa_render_samples, 'raytracing': scene.eevee.use_raytracing,
        'resolution': [1280, 720], 'fps': 24, 'frame_range': [180, 402], 'exposure': args.exposure,
        'texture_maps': maps, 'geometry_uv_motion_signatures': before,
        'seam_visibility': seam_report, 'render_surface_source_sha256': digest(REPO/'demos/food/banana/render_surface.py'),
        'lights': lights, 'world_policy': 'Neutral studio replaces unavailable original HDR; source PBR maps retained'}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    preview = folder / 'previews'
    preview.mkdir()
    for frame in (180, 245, 280, 315, 402):
        scene.frame_set(frame)
        scene.render.filepath = str(preview / f'frame_{frame:04d}.png')
        bpy.ops.render.render(write_still=True)
        print('PREVIEW', frame, flush=True)
else:
    manifest = json.loads(manifest_path.read_text())
    assert digest(SOURCE) == manifest['source_sha256']
    assert digest(scene_path) == manifest['scene_sha256']
    assert digest(Path(__file__)) == manifest['script_sha256']
    assert digest(REPO/'demos/food/banana/render_surface.py') == manifest['render_surface_source_sha256']
    assert digest(OUT/'candidate_04/banana_result.npz') == manifest['seam_visibility']['source_result_sha256']
    frames_dir = folder / 'frames'
    if frames_dir.exists():
        raise FileExistsError(frames_dir)
    bpy.ops.wm.open_mainfile(filepath=str(scene_path))
    scene = bpy.context.scene
    assert scene.render.engine == 'BLENDER_EEVEE'
    assert signatures() == manifest['geometry_uv_motion_signatures']
    frames_dir.mkdir()
    for index, frame in enumerate(range(180, 403)):
        scene.frame_set(frame)
        scene.render.filepath = str(frames_dir / f'frame_{index:04d}.png')
        bpy.ops.render.render(write_still=True)
        if index % 25 == 0 or frame == 402:
            print('RENDERED', index+1, '/ 223', flush=True)
    video = folder / 'banana_textured_eevee.mp4'
    subprocess.run([str(FFMPEG), '-hide_banner', '-loglevel', 'error', '-nostdin', '-n', '-framerate', '24',
        '-i', str(frames_dir / 'frame_%04d.png'), '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(video)], check=True)
    manifest['video'] = str(video)
    manifest['video_sha256'] = digest(video)
    manifest['rendered_frames'] = 223
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('VIDEO', video, flush=True)
