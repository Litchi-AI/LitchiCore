"""Joint-space control of the grippers and the spoon boundary."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from litchisim.engine.robot.panda import EE_LINK, PandaURDF, transform_from_xyz_yaw

ROOT = Path(__file__).resolve().parents[3]


def transform(rotation, position):
    T = np.eye(4)
    T[:3, :3] = rotation.as_matrix()
    T[:3, 3] = position
    return T


def tool_targets(config, times):
    keys = np.asarray(config["path"])
    rows = PchipInterpolator(keys[:, 0], keys[:, 1:], axis=0)(times)
    if "fr3" in config:
        return [transform(Rotation.from_euler("ZYX", row[[4, 3, 5]], degrees=True), row[:3]) for row in rows]
    heading = Rotation.from_euler("z", config["yaw"], degrees=True)
    return [transform(heading * Rotation.from_euler("yx", row[3:], degrees=True), row[:3]) for row in rows]


class ServingArms:
    """Opposing parallel grippers. The near arm carries the spoon, the far arm holds the cup."""

    def __init__(self, cfg, times, targets):
        self.urdf = PandaURDF(ROOT / "data/runtime/robots/franka_panda/panda.urdf")
        self.visuals = self._visuals()
        self.near_base = transform_from_xyz_yaw([0.86, -0.50, 0.025], np.deg2rad(143.0))
        self.far_base = transform_from_xyz_yaw([0.47, 0.68, 0.025], -np.pi / 2)
        self.rest = np.array([0.0, -0.30, 0.0, -2.24, 0.0, 1.97, 0.75])
        # The TCP is the physical grasp target between the finger pads. The handle
        # is gripped behind the bowl, with the wrist pointing in along the handle.
        tcp_in_spoon = np.eye(4)
        tcp_in_spoon[:3, :3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
        tcp_in_spoon[:3, 3] = [-0.101, 0.0, 0.013]
        self.spoon_in_tcp = np.linalg.inv(tcp_in_spoon)
        qs = []
        for target in targets:
            q = self.solve(target @ tcp_in_spoon, self.near_base, qs[-1] if qs else self.rest, 0.006)
            qs.append(q)
        self.q = CubicSpline(times, qs)
        cup = np.array(cfg["receiving_cup"]["position"])
        forward = np.array([0.0, -1.0, -0.27])
        forward /= np.linalg.norm(forward)
        lateral = np.array([1.0, 0.0, 0.0])
        rc = Rotation.from_matrix(np.column_stack((np.cross(lateral, forward), lateral, forward)))
        self.far = self.urdf.fk(
            self.solve(transform(rc, cup + [0.0, 0.005, 0.037]), self.far_base, self.rest, 0.034),
            0.034,
            self.far_base,
        )
        self.parts = [
            (side + "_" + name, v, f, color)
            for side in ("near", "far")
            for name, link, v, f, color in self.visuals
        ]

    def _visuals(self):
        path = self.urdf.urdf_path
        result = []
        for link in ET.parse(path).getroot().findall('link'):
            for i, visual in enumerate(link.findall('visual')):
                mesh = visual.find('geometry/mesh')
                if mesh is None:
                    continue
                source = path.parent/mesh.get('filename').removeprefix('package://')
                geom = trimesh.load(source, force='mesh', process=False)
                origin = visual.find('origin')
                T = np.eye(4)
                if origin is not None:
                    T[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                    T[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                color = [.82, .84, .86] if 'finger' not in link.get('name') else [.12, .13, .15]
                result.append((f"{link.get('name')}_{i}", link.get('name'),
                               np.asarray(geom.vertices) @ T[:3, :3].T+T[:3, 3], np.asarray(geom.faces), color))
        return result

    def solve(self, target, base, seed, gap):
        target_r = Rotation.from_matrix(target[:3, :3])

        def residual(q):
            fk = self.urdf.fk(q, gap, base)[EE_LINK]
            return np.r_[
                20 * (fk[:3, 3] - target[:3, 3]),
                (target_r * Rotation.from_matrix(fk[:3, :3]).inv()).as_rotvec(),
                0.0002 * (q - seed),
            ]

        fit = least_squares(
            residual, seed, bounds=(self.urdf.lower + 1e-5, self.urdf.upper - 1e-5), max_nfev=100
        )
        if np.linalg.norm(residual(fit.x)[:6]) > 0.013:
            raise RuntimeError(f"unreachable Panda TCP {target[:3, 3]}, residual {fit.cost}")
        return fit.x

    def pose(self, t):
        return self.urdf.fk(self.q(t), 0.006, self.near_base)[EE_LINK] @ self.spoon_in_tcp

    def visual_poses(self, t):
        near = self.urdf.fk(self.q(t), 0.006, self.near_base)
        return [rig[link] for rig in (near, self.far) for name, link, v, f, color in self.visuals]


class ToolMotion:
    """Sample actual FK densely, then interpolate that boundary at the native MPM substeps."""

    def __init__(self, cfg):
        self.duration = cfg["path"][-1][0]
        times = np.linspace(0.0, self.duration, round(self.duration * 15) + 1)
        targets = tool_targets(cfg, times)
        if "fr3" in cfg:
            from .fr3 import MountedArms

            self.robot = MountedArms(cfg, times, targets)
        else:
            self.robot = ServingArms(cfg, times, targets)
        table = np.linspace(0.0, self.duration, round(self.duration * 120) + 1)
        poses = np.asarray([self.robot.pose(t) for t in table])
        self.xyz = CubicSpline(table, poses[:, :3, 3])
        self.rot = Slerp(table, Rotation.from_matrix(poses[:, :3, :3]))
        errors = [np.linalg.norm(self.pose(t)[:3, 3] - target[:3, 3]) for t, target in zip(times, targets)]
        self.tracking_error = float(max(errors))
        if self.tracking_error > 0.001:
            raise RuntimeError(f"hand-to-tool trajectory error {self.tracking_error:.6f} metres")

    def pose(self, t):
        t = float(np.clip(t, 0.0, self.duration))
        return transform(self.rot(t), self.xyz(t))
