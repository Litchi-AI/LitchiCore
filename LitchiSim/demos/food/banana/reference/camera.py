"""Add a fruit-following review view derived from the saved physical trajectory."""
import argparse
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector


parser = argparse.ArgumentParser()
parser.add_argument("--replay", type=Path, required=True)
parser.add_argument("--result", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
if args.output.exists():
    raise FileExistsError(args.output)
bpy.ops.wm.open_mainfile(filepath=str(args.replay.resolve()))
scene = bpy.context.scene
body = bpy.data.objects["xiangjiaopi"]
with np.load(args.result) as result:
    frames = result["frames"]
    body_world = result["body_world_m"]
    peel_world = result["peel_world_m"]
    index = int(np.flatnonzero(frames == 354)[0])
    core = body_world[index, :3842]
    review_points = [core]
    reference_center = core.mean(axis=0)
    for row in range(len(frames)):
        frame = int(frames[row])
        if frame < 245 or (frame % 5 and frame != 354):
            continue
        moving = body_world[row, :3842]
        moving_center = moving.mean(axis=0)
        u, _, vt = np.linalg.svd((moving-moving_center).T @
                                 (core-reference_center))
        row_rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
        review_points.append((peel_world[row]-moving_center)
                             @ row_rotation + reference_center)
center = core.mean(axis=0)
_, basis = np.linalg.eigh(np.cov(core.T))
direction = -basis[:, 0]
camera_data = bpy.data.cameras.new("Physical peel side camera")
camera_data.type = "ORTHO"
camera = bpy.data.objects.new("PhysicalPeelSideCamera", camera_data)
bpy.context.collection.objects.link(camera)
scene.frame_set(354)
camera.location = Vector(center + direction * .30)
camera.rotation_euler = (Vector(center) - camera.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.view_layer.update()
right = np.asarray(camera.rotation_euler.to_quaternion() @ Vector((1., 0., 0.)))
up = np.asarray(camera.rotation_euler.to_quaternion() @ Vector((0., 1., 0.)))
points = np.vstack(review_points)-center
x = points @ right
y = points @ up
target = center + .5*(x.min()+x.max())*right + .5*(y.min()+y.max())*up
camera_data.ortho_scale = max(.245, 1.18*(x.max()-x.min()),
                              1.18*(y.max()-y.min())*16/9)
camera.location = Vector(target + direction * .30)
camera.rotation_euler = (Vector(target) - camera.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.view_layer.update()
# The replay animates mesh vertices while the Blender body object itself stays
# still. Key the camera against the solved fruit mesh, not the object transform.
reference_location = np.asarray(camera.location).copy()
reference_rotation = camera.rotation_euler.to_quaternion()
camera.rotation_mode = "QUATERNION"
for index, frame in enumerate(frames):
    moving = body_world[index, :3842]
    moving_center = moving.mean(axis=0)
    u, _, vt = np.linalg.svd((moving-moving_center).T @
                             (core-reference_center))
    row_rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    camera.location = Vector(moving_center +
                             row_rotation @ (reference_location-reference_center))
    camera.rotation_quaternion = Matrix(row_rotation.tolist()).to_quaternion() @ reference_rotation
    camera.keyframe_insert(data_path="location", frame=int(frame))
    camera.keyframe_insert(data_path="rotation_quaternion", frame=int(frame))
scene.frame_set(-20)
bpy.context.view_layer.update()
bpy.ops.file.make_paths_absolute()
bpy.ops.wm.save_as_mainfile(filepath=str(args.output.resolve()), copy=True,
                            relative_remap=False, check_existing=False)
print("REVIEW_CAMERA", args.output, camera_data.ortho_scale, flush=True)
