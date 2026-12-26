"""Scripted Panda grasp poses and the robot's authored visual geometry."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.panda import PandaURDF, transform_from_xyz_yaw


@dataclass
class VisualPart:
    name: str
    link: str
    local: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray


class PickupRobot:
    def __init__(self, cfg, initial_position, dt, duration):
        root = Path(__file__).resolve().parents[3]
        self.urdf_path = root / cfg["urdf"]
        self.model = PandaURDF(self.urdf_path)
        self.base = transform_from_xyz_yaw(cfg["base_position"], cfg.get("base_yaw", 0))
        self.finger_q = 0.0
        rest = np.asarray(cfg["rest_q"], dtype=float)
        desired_rotation = np.diag([1.0, -1.0, -1.0])
        desired = np.asarray(initial_position)
        waypoints = np.asarray(cfg["motion"], dtype=float)
        self.times = np.arange(round(duration / dt) + 1) * dt
        self.qs = []
        self.fingers = []
        self.max_ik_error = 0.0
        self.max_ik_rotation_error = 0.0
        q = rest.copy()
        for time_s in self.times:
            interval = np.clip(
                np.searchsorted(waypoints[:, 0], time_s, side="right") - 1,
                0,
                len(waypoints) - 2,
            )
            before, after = waypoints[interval : interval + 2]
            u = np.clip((time_s - before[0]) / (after[0] - before[0]), 0, 1)
            u = u * u * u * (10 - 15 * u + 6 * u * u)
            state = before[1:] + u * (after[1:] - before[1:])
            target = desired + state[:3]
            self.finger_q = state[-1]
            self.fingers.append(self.finger_q)

            def residual(values, target=target):
                pose = self.model.fk(values, self.finger_q, self.base)[
                    "panda_grasptarget"
                ]
                rotation_error = Rotation.from_matrix(
                    desired_rotation @ pose[:3, :3].T
                ).as_rotvec()
                return np.r_[
                    10 * (pose[:3, 3] - target),
                    0.6 * rotation_error,
                    0.002 * (values - rest),
                ]

            result = least_squares(
                residual,
                np.clip(q, self.model.lower, self.model.upper),
                bounds=(self.model.lower, self.model.upper),
                max_nfev=150,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-9,
            )
            q = result.x
            pose = self.model.fk(q, self.finger_q, self.base)["panda_grasptarget"]
            self.max_ik_error = max(
                self.max_ik_error, float(np.linalg.norm(pose[:3, 3] - target))
            )
            self.max_ik_rotation_error = max(
                self.max_ik_rotation_error,
                float(
                    Rotation.from_matrix(desired_rotation @ pose[:3, :3].T).magnitude()
                ),
            )
            self.qs.append(q.copy())
        if self.max_ik_error > 0.003 or self.max_ik_rotation_error > 0.04:
            raise RuntimeError(
                f"unreachable cable grasp path: {self.max_ik_error:.4f} m, "
                f"{self.max_ik_rotation_error:.4f} rad"
            )
        self.qs = np.asarray(self.qs)
        self.advance(0)
        self.parts = self._visual_parts()

    def advance(self, time_s):
        self.q = np.array(
            [np.interp(time_s, self.times, self.qs[:, j]) for j in range(7)]
        )
        self.finger_q = float(np.interp(time_s, self.times, self.fingers))
        self.transforms = self.model.fk(self.q, self.finger_q, self.base)

    def pad_path(self, substeps):
        """Sample FK at the VBD timestep before handing controls to CUDA."""
        from .pickup import PAD_HALF, PAD_INSET

        samples = np.linspace(0.0, self.times[-1], (len(self.times) - 1) * substeps + 1)
        path = np.zeros((len(samples), 2, 7), np.float32)
        for i, t in enumerate(samples):
            self.advance(t)
            fk = self.transforms["panda_grasptarget"]
            gap = self.finger_q - PAD_INSET + PAD_HALF[1]
            for j, sign in enumerate((1, -1)):
                path[i, j, :3] = fk[:3, 3] + sign * gap * fk[:3, 1]
                path[i, j, 3:] = Rotation.from_matrix(fk[:3, :3]).as_quat()
        self.advance(0.0)
        return path

    def _visual_parts(self):
        parts = []
        for link in ET.parse(self.urdf_path).getroot().findall("link"):
            for i, visual in enumerate(link.findall("visual")):
                node = visual.find("geometry/mesh")
                if node is None:
                    continue
                path = self.urdf_path.parent / node.get("filename").removeprefix(
                    "package://"
                )
                mesh = trimesh.load(path, force="mesh", process=False)
                local = np.eye(4)
                origin = visual.find("origin")
                if origin is not None:
                    local[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                    local[:3, :3] = Rotation.from_euler(
                        "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                    ).as_matrix()
                colors = (
                    np.asarray(
                        mesh.visual.to_color().vertex_colors
                        if mesh.visual.kind == "texture"
                        else mesh.visual.vertex_colors,
                        dtype=np.float32,
                    )[:, :3]
                    / 255
                )
                if np.min(colors) > 0.85:
                    colors[:] = (0.72, 0.75, 0.78)
                parts.append(
                    VisualPart(
                        f"robot/{link.get('name')}/{i}",
                        link.get("name"),
                        local,
                        np.asarray(mesh.vertices, dtype=np.float32),
                        np.asarray(mesh.faces, dtype=np.int32),
                        colors,
                    )
                )
        return parts

    def register(self, frontend):
        for part in self.parts:
            frontend.add_mesh(
                part.name,
                part.vertices,
                part.faces,
                solid=True,
                vertex_colors=part.colors,
            )
            frontend.set_source_metadata(
                part.name, {"role": "robot", "kinematic": True}
            )

    def snapshot(self, frontend):
        for part in self.parts:
            pose = self.transforms[part.link] @ part.local
            frontend.update_pose(
                part.name, pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat()
            )
