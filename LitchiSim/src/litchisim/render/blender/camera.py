"""Camera presets and a setup helper. CameraSpec lives in render/base.py."""
from __future__ import annotations

from ..base import CameraSpec


# Preset values are retained from the legacy per-demo renderers.
OVER_SHOULDER = CameraSpec(
    location=(0.30, -0.42, 0.22),
    look_at=(0.0, 0.0, 0.04),
    lens_mm=50.0,
)

SCREW_SIDE = CameraSpec(
    location=(0.18, -0.30, 0.04),
    look_at=(0.0, 0.0, 0.025),
    lens_mm=70.0,
)

SHAKER_FRONT = CameraSpec(
    location=(0.0, -1.05, 0.54),
    look_at=(0.0, 0.0, 0.42),
    lens_mm=50.0,
)

POUR_FRONT = CameraSpec(
    location=(0.1, -1.25, 0.5),
    look_at=(0.1, 0.0, 0.25),
    lens_mm=50.0,
)

DER_BIN = CameraSpec(
    location=(-1.2, -1.6, 1.1),
    look_at=(-0.5, 0.0, 0.35),
    lens_mm=40.0,
)


def setup(spec: CameraSpec):
    import bpy
    from mathutils import Vector
    cd = bpy.data.cameras.new("Camera")
    cd.lens = float(spec.lens_mm)
    cam = bpy.data.objects.new("Camera", cd)
    cam.location = spec.location
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    direction = Vector(spec.look_at) - Vector(spec.location)
    rot = direction.to_track_quat("-Z", "Y")
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = rot
    return cam
