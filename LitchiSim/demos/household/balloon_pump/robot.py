"""A prescribed Sharpa grasp whose FR3 forward kinematics drives the piston."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from demos.food.wax_apple_cut.dual_sharpa import DualFr3SharpaKinematics


class PumpRobot:
    def __init__(self, config: dict, raised_handle: np.ndarray, stroke: float):
        config = dict(config)
        root = Path(__file__).resolve().parents[3]
        for name in ('carrier_mjcf', 'sharpa_mjcf', 'fr3_visual_mesh_dir'):
            path = Path(config[name]).expanduser()
            config[name] = str(path if path.is_absolute() else root / path)
        self.kin = kin = DualFr3SharpaKinematics(config)
        kin.set_dual_hand_q(kin.profile_q('OPEN'), kin.profile_q('SLICE_GRASP'))
        kin.set_dual_arm_q(kin.default_left_q, kin.default_right_q)
        tcp = kin.right_tcp_pose()
        pads = kin.right_tactile_centers()
        offset = (pads['thumb'] + pads['index']) / 2 - tcp[:3]
        self.local_offset = Rotation.from_quat(tcp[3:]).inv().apply(offset)
        self.raised = np.asarray(raised_handle, dtype=float)
        self.stroke = float(stroke)
        self.fractions = np.linspace(0, 1, 65)
        seed = kin.default_right_q.copy()
        joints = []
        for fraction in self.fractions:
            target = self.raised - [0, 0, self.stroke * fraction] - offset
            seed = kin.solve_right_tcp(np.r_[target, tcp[3:]], seed)
            joints.append(seed.copy())
        self.joints = np.asarray(joints)
        # The source carrier has two arms. Only the working right arm and hand
        # are part of this single-arm demonstration.
        self.parts = tuple(p for p in kin.all_visual_parts
                           if p.name.startswith(('robot/right_fr3/', 'robot/right_sharpa/')))
        self.maximum_grasp_error_m = 0.0
        self.minimum_fraction = 1.0
        self.maximum_fraction = 0.0
        self.update(0.0)

    def update(self, requested_fraction: float) -> float:
        q = np.asarray([np.interp(requested_fraction, self.fractions, column)
                        for column in self.joints.T])
        self.kin.set_dual_arm_q(self.kin.default_left_q, q)
        tcp = self.kin.right_tcp_pose()
        grip = tcp[:3] + Rotation.from_quat(tcp[3:]).apply(self.local_offset)
        target = self.raised - [0, 0, self.stroke * requested_fraction]
        self.maximum_grasp_error_m = max(self.maximum_grasp_error_m,
                                         float(np.linalg.norm(grip - target)))
        fraction = float(np.clip((self.raised[2] - grip[2]) / self.stroke, 0, 1))
        self.minimum_fraction = min(self.minimum_fraction, fraction)
        self.maximum_fraction = max(self.maximum_fraction, fraction)
        return fraction

    def register(self, frontend):
        for part in self.parts:
            frontend.add_mesh(part.name, part.vertices, part.faces, solid=True,
                              vertex_colors=part.vertex_colors)

    def snapshot(self, frontend):
        for part in self.parts:
            frontend.update_pose(part.name, *self.kin.visual_pose(part))

    def verify(self):
        if self.maximum_grasp_error_m > 0.0005:
            raise AssertionError('FR3 hand lost its prescribed pump-handle grasp')
        return dict(model='FR3_with_Sharpa', active_arm='right',
                    control='prescribed_joint_motion_and_fixed_grasp',
                    piston_driver='forward_kinematics_of_hand',
                    maximum_grasp_error_m=self.maximum_grasp_error_m,
                    achieved_fraction_range=[self.minimum_fraction, self.maximum_fraction],
                    visual_parts=len(self.parts))
