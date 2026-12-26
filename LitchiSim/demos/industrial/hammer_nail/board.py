"""Pre-started smooth nail resisted by MuJoCo's native dry-friction constraint."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from litchisim.engine.robot.panda_contact import text


def add_nail(world, cfg):
    """The head and shaft share a massive body. Its only DOF is axial travel."""
    task, board = cfg["task"], cfg["board"]
    thickness = board["size_m"][2]
    surface = board["center_m"][2] + thickness / 2
    start = task["nail_start_m"]
    length, mass = task["nail_length_m"], task["nail_mass_kg"]
    if not 0 < start < min(length, thickness) or not np.isclose(length, .055):
        raise ValueError("the 55 mm nail must start partially embedded in the plank")
    if board["entry_resistance_N"] <= 0 or board["gradient_N_m"] < 0:
        raise ValueError("wood resistance must be positive and nondecreasing")
    nail = ET.SubElement(world, "body", name="nail",
                         pos=text([*task["nail_xy_m"], surface - start]))
    ET.SubElement(nail, "joint", name="drive", type="slide", axis="0 0 -1",
                  frictionloss=str(board["entry_resistance_N"]),
                  solreffriction=".0002 1", solimpfriction=".9999 .9999 .0001",
                  range=text([-start, thickness - start]), solreflimit=".0002 1")
    for name, z, size, fraction in (("shaft", .0265, ".0024 .0265", 11 / 12),
                                    ("cap", .05425, ".00425 .00075", 1 / 12)):
        ET.SubElement(nail, "geom", name=name, pos=text([0, 0, z]), size=size,
                      type="cylinder", mass=str(mass * fraction), contype="8", conaffinity="3")
    return surface - start + length


def resistance(board, advance):
    """Depth-dependent force bound, with no prescribed displacement per strike."""
    return board["entry_resistance_N"] + board["gradient_N_m"] * max(advance, 0.)
