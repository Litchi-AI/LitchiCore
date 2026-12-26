"""Assemble a torque-driven Panda, profiled jaw inserts, bench and free hammer."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.panda_contact import assemble, text

from .board import add_nail


def assemble_world(cfg):
    task, robot, sim = cfg["task"], cfg["robot"], cfg["sim"]
    dt = sim["dt"] / sim["substeps"]
    root = ET.fromstring(f"""<mujoco>
      <compiler angle="radian" autolimits="true" balanceinertia="true"/>
      <option timestep="{dt}" cone="elliptic" iterations="35" tolerance="1e-11"
              integrator="implicitfast" impratio="30"/>
      <default><geom solref=".0005 1" solimp=".97 .995 .001" friction=".9 .001 .00001"/></default>
      <asset/><worldbody/>
    </mujoco>""")
    visuals = assemble(root, cfg)
    world = root.find("worldbody")
    for geom in world.iter("geom"):
        geom.set("conaffinity", "6")

    # Bits 1, 2, 4 and 8 denote robot, hammer, fixture and nail. Internal
    # robot collisions are skipped as in the shared Panda contact assembly.
    def box(parent, name, pos, size, kind, **attrs):
        ET.SubElement(parent, "geom", name=name, type="box", pos=text(pos),
                      size=text(.5 * np.asarray(size)), contype=str(kind),
                      conaffinity=str(7 ^ kind), **attrs)

    for side, sign in (("left", 1), ("right", -1)):
        jaw = world.find(f".//body[@name='panda_{side}finger']")
        jaw.remove(jaw.find(f"geom[@name='panda_{side}finger_pad']"))
        # Two rigid return lips carry impact torque by form closure. Both
        # inserts move with their respective driven fingers and can slip.
        for tag, size, z, inset in (
            ("pad", [.085, .006, .036], .0526, .003),
            ("upper", [.085, .009, .004], .03425, .0105),
            ("lower", [.085, .009, .004], .07095, .0105),
        ):
            box(jaw, side + tag, [0, -sign * inset, z], size, 1, mass=".012",
                friction=text([robot["contact_friction"], .0005, .00001]))
    ET.SubElement(ET.SubElement(root, "equality"), "joint",
                  joint1="panda_finger_joint1", joint2="panda_finger_joint2",
                  solref=".0005 1", solimp=".99 .999 .001")

    gx, gy, gz = task["hammer_grip_world_m"]
    local = task["hammer_grip_length_m"]
    fx, _, fz = task["hammer_face_local_m"]
    box(world, "bench", [.25, 0, -.05], [1.2, 1.06, .10], 4)
    box(world, "pine", cfg["board"]["center_m"], cfg["board"]["size_m"], 4)
    box(world, "heel_rest", [gx-local+.032, gy, (gz-.016)/2],
        [.043, .078, gz-.016], 4)
    box(world, "face_rest", [gx-local+fz, gy, (gz+fx)/2],
        [.065, .078, gz+fx], 4)

    # The scanned tool's +Z runs along the handle and -X is its striking face.
    frame = Rotation.from_matrix([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
    hammer = ET.SubElement(world, "body", name="hammer",
                           pos=text([gx-local, gy, gz+.0001]),
                           quat=text(frame.as_quat()[[3, 0, 1, 2]]))
    ET.SubElement(hammer, "freejoint", name="tool")
    scale = task["hammer_mass_kg"] / .550
    box(hammer, "handle", [0, 0, .14], [.0318, .0224, .28], 2, mass=str(.115*scale))
    box(hammer, "steel", [.018, 0, .31], [.117, .031, .038], 2, mass=str(.351*scale))
    ET.SubElement(hammer, "geom", name="face", pos=text([fx+.012, 0, fz]),
                  quat=".707106781 0 .707106781 0", size=".013 .012", type="cylinder",
                  mass=str(.084*scale), contype="2", conaffinity="13",
                  solref=".0002 1", priority="1")
    cap_height = add_nail(world, cfg)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model, visuals, cap_height
