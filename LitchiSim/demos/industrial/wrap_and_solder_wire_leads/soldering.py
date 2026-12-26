"""The soldering tools (MJCF geometry): a pencil soldering iron held in the right hand and a stick of solder wire held
in the left hand's pinch. Both follow their hand (fixed to the palm, hand-tool contacts off) and touch the work
only through contact.

Iron frame: origin at the apex of the conical tip, z along the iron towards the handle. Solder stick frame: origin
at the pinch point, z along the stick towards its free end; the free length shortens as the end melts
(``SolderStick.set_free_length`` edits the Newton capsule in place, so the solid that is left is what collides).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from .fixture import AFFINITY, TOOL
from .wire import vec


class Iron:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.tip_radius = float(cfg["tip_radius"])
        self.grip_from_tip = float(cfg["grip_from_tip"])
        # [z0, z1, radius]: the tip cone as stepped capsules, then barrel, collar, grip and rear of the handle
        self.segments = [list(map(float, s)) for s in cfg["segments"]]

    def add_to(self, body: ET.Element, prefix: str):
        c = self.cfg
        ET.SubElement(body, "inertial", pos=vec([0, 0, float(c["com_z"])]), mass=str(c["mass"]),
                      diaginertia=vec([2e-5, 2e-5, 6e-7]))
        for k, (z0, z1, r) in enumerate(self.segments):
            shape = dict(type="capsule", fromto=vec([0, 0, z0 + r, 0, 0, z1 - r])) if z1 - z0 > 2 * r else \
                dict(type="sphere", pos=vec([0, 0, 0.5 * (z0 + z1)]))
            ET.SubElement(body, "geom", name=f"{prefix}_{k}", size=str(r), contype=str(TOOL),
                          conaffinity=str(AFFINITY["tool"]), mass="0", friction=vec([0.3, 0.005, 0.0001]), **shape)


class SolderStick:
    def __init__(self, cfg: dict):
        self.radius = float(cfg["radius"])
        self.free = float(cfg["free_length"])       # from the pinch to the end
        self.tail = float(cfg["tail"])               # behind the pinch, towards the reel
        self.density = float(cfg["density"])

    def add_to(self, body: ET.Element, prefix: str):
        r = self.radius
        mass = self.density * np.pi * r * r * (self.free + self.tail)
        ET.SubElement(body, "inertial", pos=vec([0, 0, 0]), mass=f"{mass:.9g}",
                      diaginertia=vec([1e-8, 1e-8, 1e-10]))
        ET.SubElement(body, "geom", name=f"{prefix}_free", type="capsule", pos=vec([0, 0, 0.5 * self.free]),
                      size=vec([r, 0.5 * self.free - r]), contype=str(TOOL), conaffinity=str(AFFINITY["tool"]),
                      mass="0", friction=vec([0.3, 0.005, 0.0001]))
        ET.SubElement(body, "geom", name=f"{prefix}_tail", type="capsule", pos=vec([0, 0, -0.5 * self.tail]),
                      size=vec([r, 0.5 * self.tail - r]), contype="0", conaffinity="0", mass="0")

    @staticmethod
    def set_free_length(model, shape: int, length: float, radius: float):
        """The solid stick that is left: from the pinch to ``length`` (Newton capsule: radius, half height)."""
        half = max(0.5 * length - radius, 1e-5)
        scale = model.shape_scale.numpy()
        scale[shape, 1] = half
        model.shape_scale.assign(scale)
        xf = model.shape_transform.numpy()
        xf[shape, 2] = 0.5 * length
        model.shape_transform.assign(xf)
