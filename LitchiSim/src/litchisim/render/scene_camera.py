"""Perspective observation cameras driven by a rigid scene's solved poses."""

import numpy as np
from scipy.spatial.transform import Rotation


def look_rotation(eye, target, up):
    forward = np.asarray(target, float) - eye
    distance = np.linalg.norm(forward)
    if not np.isfinite(distance) or distance <= 1e-12:
        raise ValueError("camera position and target must differ")
    forward /= distance
    right = np.cross(forward, up)
    length = np.linalg.norm(right)
    if not np.isfinite(length) or length <= 1e-12:
        raise ValueError("camera up must not parallel the view direction")
    right /= length
    return Rotation.from_matrix(np.column_stack((right, np.cross(right, forward), -forward))).as_quat()


class PerspectiveCamera:
    def __init__(self, cfg):
        self.name = cfg.get("name", "evaluation_camera")
        self.eye = np.asarray(cfg["position"], dtype=float)
        self.target = np.asarray(cfg["look_target"], dtype=float)
        self.up = np.asarray(cfg.get("up", (0, 0, 1)), dtype=float)
        self.rotation = look_rotation(self.eye, self.target, self.up)
        self.width, self.height = cfg.get("width", 960), cfg.get("height", 540)
        self.fov = cfg.get("vertical_fov_deg", 45.0)
        if self.width <= 0 or self.height <= 0 or not 0 < self.fov < 180:
            raise ValueError(
                "camera resolution and field of view must be positive, with FOV below 180 degrees"
            )
        self.aperture = cfg.get("horizontal_aperture", 20.955)
        self.clipping = tuple(cfg.get("clipping_range_m", (0.005, 10.0)))

    def register(self, frontend):
        if not hasattr(frontend, "add_camera"):
            return
        w, h = self.width, self.height
        fy = 0.5 * h / np.tan(np.deg2rad(self.fov) * 0.5)
        frontend.add_camera(
            self.name,
            width=w,
            height=h,
            intrinsic_matrix=np.array([[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1]]),
            horizontal_aperture=self.aperture,
            vertical_aperture=self.aperture * h / w,
            focal_length=fy * self.aperture / w,
            clipping_range_m=self.clipping,
        )


def observe_with_camera(setup, cfg, framing):
    """Sample the observer after each native snapshot, with the same simulation time."""
    camera_cfg = cfg["render"].get("camera")
    if not camera_cfg:
        return setup
    camera = PerspectiveCamera(camera_cfg)
    register, snapshot = setup.register, setup.snapshot

    def register_scene(frontend):
        register(frontend)
        camera.register(frontend)

    def snapshot_scene(frontend, time):
        snapshot(frontend, time)
        if hasattr(frontend, "update_camera_pose"):
            eye, target = framing(camera, time)
            frontend.update_camera_pose(camera.name, eye, look_rotation(eye, target, camera.up))

    setup.register, setup.snapshot = register_scene, snapshot_scene
    return setup
