"""Resolve the spring load, hand contact, ball flight and return."""

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from .motion import END, Arm
from .net import Mesh
from .scene import HZ, LEAF, compression, model, spring


def simulate(travel_mm=54, modulus_gpa=192, hover=False):
    net = Mesh()
    depth = travel_mm * 0.001
    young = modulus_gpa * 1e9
    duration = END
    m = model(net=net)
    d = mj.MjData(m)
    t = np.arange(round(HZ * duration) + 1) / HZ
    arm = Arm(m, t, depth, hover)
    d.qpos[:58] = arm.pos[0]
    K, _ = spring(young)
    hinge = m.joint("lever")
    dof = hinge.dofadr[0]
    ap = hinge.qposadr[0]
    if m.nu or m.neq or np.any(m.dof_armature[58:]):
        raise RuntimeError("The apparatus must be passive with no added armature")
    poses = np.empty((len(t), m.nq))
    motion = np.empty((len(t), 7))
    signal = np.zeros((len(t), 8))
    order = ["button", "bowl", "lip", "rim", "backboard", "floor", "return", "net"]
    unexpected = {}
    names = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    cf = np.zeros(6)
    speed = np.zeros(7)
    table = m.geom("table").id
    gap = 0
    for i in range(len(t)):
        poses[i] = d.qpos
        motion[i, 0] = d.qvel[dof]
        motion[i, 1:] = d.qvel[-6:]
        if i == len(t) - 1:
            break
        mjcf.kinematics(m, d)
        arm.apply(m, d, i)
        angle = d.qpos[ap]
        d.qfrc_applied[dof] = -K * compression(angle) * LEAF * np.cos(angle)
        net.forces(d)
        mjcf.advance(m, d)
        for ci in range(d.ncon):
            a, b = d.contact.geom[ci]
            if (a == table and names[b].startswith("foot")) or (
                b == table and names[a].startswith("foot")
            ):
                continue
            if a == -1 or b == -1:
                if names[max(a, b)] != "orange":
                    raise RuntimeError("Unexpected flex contact")
                ch = 7
            else:
                one, two = names[a], names[b]
                if two == "orange" or two.startswith("right_index"):
                    one, two = two, one
                if one == "orange" and two.startswith(
                    ("bowl", "lip", "rim", "backboard", "floor", "return")
                ):
                    ch = order.index(two.rstrip("0123456789"))
                elif one.startswith("right_index") and two == "button":
                    ch = 0
                else:
                    key = one + "/" + two
                    unexpected[key] = min(
                        unexpected.get(key, 0.0), float(d.contact.dist[ci])
                    )
                    continue
            mjcf.contact_force(m, d, ci, cf)
            signal[i, ch] += cf[0]
            gap = max(gap, -d.contact.dist[ci])
        speed = np.maximum(speed, abs(d.qvel[29:36]))
    if (
        not np.isfinite(poses).all()
        or abs(d.time - duration) > 1e-6
        or np.any(d.warning.number)
    ):
        raise RuntimeError("unstable integration")
    return {
        "travel_mm": travel_mm,
        "modulus_gpa": modulus_gpa,
        "hover": hover,
        "time": t,
        "poses": poses,
        "motion": motion,
        "signal": signal,
        "speed": speed,
        "gap": gap,
        "hinge": ap,
        "K": K,
    }, unexpected
