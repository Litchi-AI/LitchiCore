"""Left arm: contact-only pinch pickup of board B, then bounded visual feedback while lowering and pressing.

The measured board pose changes robot references only. Board B has no attachment, pose projection or applied force
other than native contact, the MPM glue and the film.
"""
import numpy as np

from demos.household.courier_bag.choreography import pinch_geometry, pinch_rotation
from .cell import robot_kinematics


class PinchMotion:
    """Calibrate the initial grasp. Device feedback uses these frames and angles."""

    def __init__(self, cfg):
        g, b = cfg["grasp"], cfg["scene"]["board_b"]
        self.nominal = np.asarray(g["left_pinch_q"], float)
        delta = np.zeros(22)
        delta[:9] = [.515, 0, .33, 0, 0, .144, 0, .202, .067]
        self.closed = self.nominal + (g["left_closure"] - .78) * delta
        # Thumb-index pinch on the upper edge, from the shared collision-mesh calibration.
        kin = robot_kinematics(cfg)
        geometry = pinch_geometry(kin, kin.solids(), "left", self.nominal,
                                  kin.mirror_q(kin.profile_q("OPEN")), flat=True)
        angle = np.radians(g["edge_angle_deg"])
        self.rotation = pinch_rotation(geometry, [1, 0, 0], [0, np.sin(angle), np.cos(angle)])
        point = np.asarray(b["center"]) + [0, 0, b["size"][2] / 2 - g["grip_depth"]]
        self.start = point - self.rotation.apply(geometry["p0"])
