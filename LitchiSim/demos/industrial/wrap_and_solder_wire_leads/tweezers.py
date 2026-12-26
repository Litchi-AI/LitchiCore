"""Stainless precision tweezers (MJCF geometry): two leaf legs welded at the rear, closed by the fingers' squeeze.

Frame: origin at the closed tip point, z up the tweezers towards the weld, the jaws close along x. Each leg is a
rigid strip on a hinge at the weld whose spring is the leaf's bending stiffness referred to the hinge (rest: open)
with a stop where the tips meet. The fingers press each leg at the grip zone: a torque equal to the finger force
times its lever arm, limited to a human precision-pinch force (``dynamics.Joints`` in ``cell.Cell``). The tips
grip only through contact and friction.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from .fixture import AFFINITY, TOOL
from .wire import vec

SIDES = (("a", 1.0), ("b", -1.0))


class Tweezers:
    def __init__(self, cfg: dict):
        self.cfg = c = cfg
        self.length = L = float(c["length"])
        self.open_angle = np.arctan(0.5 * float(c["open_gap"]) / L)
        # spring torque at closure = closing force at the tips x length
        self.stiffness = float(c["closing_force"]) * L / self.open_angle
        self.lever = L - float(c["grip_from_tip"])
        self.segments = c["segments"]       # [z0, z1, half thickness (x), half width (y)] from the tip up

    def add_to(self, body: ET.Element, prefix: str):
        """The weld and the two legs under ``body`` (the tweezers frame)."""
        c, L = self.cfg, self.length
        ET.SubElement(body, "geom", name=f"{prefix}_weld", type="box", pos=vec([0, 0, L - 0.004]),
                      size=vec([0.0014, 0.005, 0.004]), contype=str(TOOL), conaffinity=str(AFFINITY["tool"]),
                      mass="0.002")
        for tag, s in SIDES:
            leg = ET.SubElement(body, "body", name=f"{prefix}_leg_{tag}", pos=vec([0, 0, L]))
            name = f"{prefix}_hinge_{tag}"
            ET.SubElement(leg, "joint", name=name, type="hinge", axis=vec([0, -s, 0]),
                          range=vec([0.0, 2.5 * self.open_angle]),   # the closed tips meet: a stop at 0
                          damping=str(c["hinge_damping"]))
            m = float(c["leg_mass"])
            ET.SubElement(leg, "inertial", pos=vec([0, 0, -L / 2]), mass=f"{m:.9g}",
                          diaginertia=vec([m * L * L / 12, m * L * L / 12, m * 1e-5]))
            for k, (z0, z1, hx, hy) in enumerate(self.segments):
                ET.SubElement(leg, "geom", name=f"{prefix}_{tag}_{k}", type="box",
                              pos=vec([s * hx, 0, -L + (z0 + z1) / 2]), size=vec([hx, hy, (z1 - z0) / 2]),
                              contype=str(TOOL), conaffinity=str(AFFINITY["tool"]), mass="0",
                              friction=vec([c["friction"], 0.005, 0.0001]))
