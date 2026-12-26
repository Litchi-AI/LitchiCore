"""Advance native dynamics. Capture angular displacement, hammer speed and hand forces."""

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from .fingers import DIGITS
from .motion import DURATION, Controller
from .scene import model


def simulate(hz=2000, depth=8.92, lift=0.0, shift=0.0, end=DURATION):
    m = model(hz, shift)
    d = mj.MjData(m)
    ts = np.arange(round(end * hz)) / hz
    c = Controller(m, ts, depth, lift)
    d.qpos[:58] = c.pos[0]
    hand = np.zeros(m.ngeom, np.int8)
    key = np.full(m.ngeom, -1, int)
    for j in range(m.ngeom):
        geom = m.geom(j).name
        name = m.body(m.geom_bodyid[j]).name
        if name.startswith(("left_", "right_")):
            s = int(name.startswith("right_"))
            hand[j] = next(
                (
                    1 + s * 5 + i
                    for i, k in enumerate(DIGITS)
                    if name.endswith("_" + k + "_DP")
                ),
                11,
            )
        elif geom.startswith("top"):
            key[j] = int(geom[3:].split("_")[0]) - 21
    pose = np.empty((len(ts), m.nq))
    speed = np.empty((len(ts), 88), np.float32)
    forces = np.zeros_like(speed)
    player = np.zeros_like(speed, dtype="i1")
    overlap = np.zeros(88)
    peak = np.zeros((10, 88))
    extra = {}
    temp = np.empty(6)
    for i in range(len(ts)):
        pose[i] = d.qpos
        speed[i] = d.qvel[-88:]
        mjcf.kinematics(m, d)
        c.apply(m, d, i)
        mjcf.advance(m, d)
        touch = np.nonzero(hand[d.contact.geom].any(axis=1))[0]
        for r in touch:
            a, b = d.contact.geom[r]
            if hand[b]:
                a, b = b, a
            k = key[b]
            mjcf.contact_force(m, d, r, temp)
            if temp[0] < 0.00001:
                continue
            if k < 0 or hand[a] == 11:
                item = extra.setdefault(
                    m.geom(a).name + "/" + m.geom(b).name, [i / hz, 0.0, 0.0]
                )
                item[1] = max(item[1], float(temp[0]))
                item[2] = max(item[2], float(-d.contact.dist[r] * 1000))
                continue
            peak[hand[a] - 1, k] = max(peak[hand[a] - 1, k], temp[0])
            if temp[0] > forces[i, k]:
                player[i, k] = hand[a]
            forces[i, k] += temp[0]
            overlap[k] = max(overlap[k], -d.contact.dist[r] * 1000)
    if d.warning.number.any() or not np.isfinite(pose).all():
        raise RuntimeError(str(d.warning.number))
    bound = np.minimum(
        pose[:, :58] - m.jnt_range[:58, 0], m.jnt_range[:58, 1] - pose[:, :58]
    ).min()
    return {
        "poses": pose,
        "hz": hz,
        "speed": speed,
        "force": forces,
        "player": player,
        "finger_peak": peak,
        "extra": extra,
        "overlap_mm": overlap,
        "limit_margin": bound,
    }
