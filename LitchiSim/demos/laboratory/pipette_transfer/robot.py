"""Scripted FR3/Sharpa instrument carrier, with visible thumb/index closure.

The glass stem has a fixed kinematic hand attachment in this first version.
This module does not claim a frictional grasp or a solved elastomer contact.
"""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

from demos.food.wax_apple_cut.dual_sharpa import DualFr3SharpaKinematics


class PipetteRobot:
    def __init__(self, cfg, waypoints, bulb_height, bulb_width, compressed_width_fraction):
        cfg = dict(cfg)
        root = Path(__file__).resolve().parents[3]
        for name in ('carrier_mjcf', 'sharpa_mjcf', 'fr3_visual_mesh_dir'):
            path = Path(cfg[name])
            cfg[name] = str(path if path.is_absolute() else root / path)
        self.kin = kin = DualFr3SharpaKinematics(cfg)
        self.rest = kin.profile_q('SLICE_GRASP')
        kin.set_dual_hand_q(kin.profile_q('OPEN'), self.rest)
        kin.set_dual_arm_q(kin.default_left_q, kin.default_right_q)
        tcp = kin.right_tcp_pose()
        self.rotation = Rotation.from_quat(tcp[3:])
        source_rotation = self.rotation
        # Place the actual pad surfaces against opposite sides of the bulb.
        # Pad centroids are inside the finger meshes and cannot define contact.
        a, b = self.pinch_points()
        axis = (b - a) / np.linalg.norm(b - a)
        self.rest = self.solve_pinch(self.rest, axis * bulb_width, scalar=True)
        a, b = self.pinch_points()
        contact = (a + b) / 2
        direction = (b - a) / np.linalg.norm(b - a)
        horizontal = direction.copy()
        horizontal[2] = 0.
        horizontal /= np.linalg.norm(horizontal)
        alignment = Rotation.align_vectors(horizontal[None], direction[None])[0]
        self.rotation = alignment * source_rotation
        self.squeeze_angle = float(np.arctan2(horizontal[1], horizontal[0]))
        self.closed = self.solve_pinch(self.rest, direction * bulb_width * compressed_width_fraction, contact)
        self.kin.set_right_hand_q(self.rest)
        self.offset = source_rotation.inv().apply(contact - tcp[:3])
        self.bulb_height = bulb_height
        points = np.asarray(waypoints, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 4 or len(points) < 2
                or not np.isfinite(points).all() or points[0, 0] != 0
                or np.any(np.diff(points[:, 0]) <= 0)):
            raise ValueError('pipette path needs increasing finite [time, x, y, z] waypoints from zero')
        self.times = np.unique(np.r_[np.arange(0, points[-1, 0], .08), points[:, 0]])
        self.joints = []
        self.maximum_ik_error = 0.
        seed = kin.default_right_q.copy()
        for t in self.times:
            tip = self.interpolate(points, t)
            target = tip + [0., 0., bulb_height] - self.rotation.apply(self.offset)
            seed = kin.solve_right_tcp(np.r_[target, self.rotation.as_quat()], seed, max_iterations=1800)
            kin.set_dual_arm_q(kin.default_left_q, seed)
            error = float(np.linalg.norm(kin.right_tcp_pose()[:3] - target))
            self.maximum_ik_error = max(self.maximum_ik_error, error)
            if error > .0005:
                raise RuntimeError(f'dropper trajectory unreachable at {t}: {error}m')
            self.joints.append(seed.copy())
        self.joints = np.asarray(self.joints)
        self.parts = tuple(p for p in kin.all_visual_parts
                           if p.name.startswith(('robot/right_fr3/', 'robot/right_sharpa/')))
        self.update(0., 0.)

    def pinch_points(self):
        poses = self.kin.right_tactile_poses()
        points = []
        for name in ('thumb', 'index'):
            pos, quat = poses[name]
            vertices = self.kin.tactile_parts[name].vertices
            points.append(Rotation.from_quat(quat).apply(vertices) + pos)
        distances, ids = cKDTree(points[1]).query(points[0])
        i = int(np.argmin(distances))
        return points[0][i], points[1][int(ids[i])]

    def solve_pinch(self, reference, target_delta, target_center=None, scalar=False):
        import mujoco
        kin = self.kin
        names = ['left_thumb_CMC_FE', 'left_thumb_CMC_AA', 'left_thumb_MCP_FE',
                 'left_thumb_MCP_AA', 'left_thumb_IP', 'left_index_MCP_FE',
                 'left_index_MCP_AA', 'left_index_PIP', 'left_index_DIP']
        addresses = np.array([kin._right_hand_qadr[name] for name in names])
        joint_ids = [mujoco.mj_name2id(kin.right_hand, mujoco.mjtObj.mjOBJ_JOINT, name) for name in names]
        bounds = kin.right_hand.jnt_range[joint_ids]
        initial = reference[addresses].copy()
        def residual(values):
            q = reference.copy()
            q[addresses] = values
            kin.set_right_hand_q(q)
            a, b = self.pinch_points()
            distance = np.array([(np.linalg.norm(b - a) - np.linalg.norm(target_delta)) / .01])
            errors = [distance if scalar else (b - a - target_delta) / .01,
                      .012 * (values - initial)]
            if target_center is not None:
                errors.append(((a + b) / 2 - target_center) / .01)
            return np.concatenate(errors)
        result = least_squares(residual, initial, bounds=(bounds[:, 0] + 1.e-5, bounds[:, 1] - 1.e-5),
                               diff_step=1.e-3, max_nfev=250, ftol=1.e-9, xtol=1.e-9, gtol=1.e-8)
        q = reference.copy()
        q[addresses] = result.x
        kin.set_right_hand_q(q)
        a, b = self.pinch_points()
        error = abs(np.linalg.norm(b - a) - np.linalg.norm(target_delta)) if scalar else np.linalg.norm(b - a - target_delta)
        if error > .001:
            raise RuntimeError(f'could not align thumb/index pads to the dropper bulb: {error:.6f}m, delta={b-a}, target={target_delta}')
        return q

    @staticmethod
    def interpolate(points, t):
        i = min(max(np.searchsorted(points[:, 0], t, side='right') - 1, 0), len(points) - 2)
        a, b = points[i:i + 2]
        u = np.clip((t - a[0]) / (b[0] - a[0]), 0, 1)
        u = u**3 * (10 - 15 * u + 6 * u * u)
        return a[1:] + u * (b[1:] - a[1:])

    def update(self, time, compression):
        q = np.asarray([np.interp(time, self.times, column) for column in self.joints.T])
        self.kin.set_dual_arm_q(self.kin.default_left_q, q)
        self.kin.set_right_hand_q(self.rest + compression * (self.closed - self.rest))
        tcp = self.kin.right_tcp_pose()
        grip = tcp[:3] + Rotation.from_quat(tcp[3:]).apply(self.offset)
        self.tip = grip - [0., 0., self.bulb_height]
        return self.tip.copy()

    def register(self, frontend):
        for part in self.parts:
            frontend.add_mesh(part.name, part.vertices, part.faces, solid=True,
                              vertex_colors=part.vertex_colors)

    def snapshot(self, frontend):
        for part in self.parts:
            frontend.update_pose(part.name, *self.kin.visual_pose(part))
