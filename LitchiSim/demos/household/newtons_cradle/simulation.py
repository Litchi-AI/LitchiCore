"""Offline reference with short substeps around steel impacts."""

from math import sqrt

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from .motion import END, Arm
from .scene import HZ, RAD, model

# Identical isotropic spheres, effective radius R/2 and combined compliance.
HERTZ = (4 / 3) * 200e9 / (2 * (1 - 0.29**2)) * sqrt(RAD / 2)
LOSS = 0.055
PAIRS = [(i, i + 1) for i in range(4)] + [
    (i, j) for i in range(5) for j in range(i + 2, 5)
]


def impacts(forces, positions, velocities):
    forces.fill(0.0)
    result = []
    for k, (i, j) in enumerate(PAIRS):
        dx = positions[j, 0] - positions[i, 0]
        if dx >= 2 * RAD:
            continue
        n = positions[j] - positions[i]
        r = sqrt(n @ n)
        delta = 2 * RAD - r
        if delta > 0:
            n /= r
            vn = n @ (velocities[j] - velocities[i])
            magnitude = HERTZ * delta * sqrt(delta) * max(0, 1 - LOSS * vn)
            force = magnitude * n
            forces[i, :3] -= force
            forces[j, :3] += force
            result.append((k, delta, magnitude))
    return result


def simulate(count, miss=False, duration=END, rate=64):
    if count not in (1, 2):
        raise ValueError(count)
    m = model()
    d = mj.MjData(m)
    t = np.arange(round(HZ * duration) + 1) / HZ
    arm = Arm(m, t, count, miss)
    d.qpos[:58] = arm.pos[0]
    stand = m.body("stand").id
    table = m.geom("table").id
    first = m.body("ball0").id
    forces = d.xfrc_applied[first : first + 5]
    xyz = d.qpos[-35:].reshape(5, 7)[:, :3]
    vel = d.qvel[-30:].reshape(5, 6)[:, :3]
    trace = np.empty((len(t), m.nq))
    velocity = np.empty((len(t), 5, 3))
    hand = np.zeros((len(t), 5))
    length = np.zeros((len(t), 5, 2))
    impulses = np.zeros((len(t), len(PAIRS)))
    overlap = 0.0
    penetration = 0.0
    foreign = {}
    maxspeed = np.zeros(7)
    contact = np.zeros(6)
    names = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    bodies = m.geom_bodyid
    substeps = 0
    for i in range(len(t)):
        trace[i] = d.qpos
        velocity[i] = vel
        if i == len(t) - 1:
            break
        # Bound the horizontal approach within a control tick, including
        # secondary collisions. No force is applied across an open gap.
        reach = np.max(np.abs(vel[:, 0])) * 2 / HZ + 0.000008
        near = np.min(np.diff(xyz[:, 0])) - 2 * RAD < reach
        n = rate if near else 1
        dt = 1 / (n * HZ)
        m.opt.timestep = dt
        substeps += n
        for sub in range(n):
            mjcf.kinematics(m, d)
            arm.apply(m, d, i)
            if near:
                for k, delta, f in impacts(forces, xyz, vel):
                    impulses[i, k] += f * dt
                    overlap = max(overlap, delta)
            else:
                forces.fill(0)
            mjcf.advance(m, d)
            if sub == 0:
                length[i] = d.ten_length.reshape(5, 2)
            for ci in range(d.ncon):
                a, b = d.contact.geom[ci]
                if (a == table and bodies[b] == stand) or (
                    b == table and bodies[a] == stand
                ):
                    continue
                if names[b].startswith("steel"):
                    a, b = b, a
                if names[a].startswith("steel") and "right_index" in names[b]:
                    mjcf.contact_force(m, d, ci, contact)
                    hand[i, bodies[a] - first] += contact[0] / n
                    penetration = max(penetration, -d.contact.dist[ci])
                    continue
                key = names[a] + " / " + names[b]
                foreign[key] = min(foreign.get(key, 0.0), float(d.contact.dist[ci]))
        maxspeed = np.maximum(maxspeed, abs(d.qvel[29:36]))
    if (
        not np.isfinite(trace).all()
        or abs(d.time - duration) > 1e-6
        or np.any(d.warning.number)
    ):
        raise RuntimeError("unstable integration")
    mjcf.kinematics(m, d)
    length[-1] = d.ten_length.reshape(5, 2)
    return {
        "qpos": trace,
        "velocity": velocity,
        "length": length,
        "normal": hand,
        "impulse": impulses,
        "time": t,
        "count": count,
        "miss": miss,
        "substeps": substeps,
        "overlap": overlap,
        "penetration": penetration,
        "maxspeed": maxspeed,
    }, foreign
