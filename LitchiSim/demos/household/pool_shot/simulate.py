"""Native contact between two hands, cue, balls and all table components."""

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from .motion import END, Stroke
from .scene import PITCH, SPOTS, model


def simulate(angle=-0.006, speed=0.82, hz=8000, mode="shoot"):
    close = 0.315
    pitch = PITCH
    offset = 0.0
    seconds = END
    if mode == "miss":
        angle += 0.024
    m = model(hz, angle, pitch, offset)
    t = np.arange(round(seconds * hz)) / hz
    d = mj.MjData(m)
    arm = Stroke(m, t, angle, pitch, offset, speed, close, mode == "idle")
    d.qpos[:58] = arm.pos[0]
    names = [m.geom(i).name for i in range(m.ngeom)]
    kind = np.zeros((m.ngeom, m.ngeom), int)
    bodies = [m.body(i).id for i in ("cue", *SPOTS)]
    for u, name in enumerate(names):
        for v, other in enumerate(names):
            k = 0
            if name == "wrap" and other.startswith("right_"):
                k = 1 if "thumb" in other else 2
            if name == "wood" and other.startswith("left_"):
                k = 3 if "thumb" in other else 4
            if name.startswith("rail") and other.startswith("left_"):
                k = 5
            if name == "white" and other == "tip":
                k = 6
            if name == "white" and other == "ten":
                k = 7
            if name in SPOTS:
                if other.startswith(("bed", "end")):
                    k = -1
                if other.startswith(("rail", "nose", "head", "rim", "jaw")):
                    k = 8 if name == "white" else 9
                if other.startswith(("cup", "liner")):
                    k = 10
            if name.startswith("right_") and other.startswith("right_"):
                k = -2
            if k:
                kind[u, v] = kind[v, u] = k
    a = np.zeros((len(t), 42))
    a[:, 0] = t
    q = []
    closeups = []
    extra = set()
    scratch = np.zeros(6)
    rates = np.tile([2.175] * 4 + [2.61] * 3, 2)
    for i, s in enumerate(t):
        mjcf.kinematics(m, d)
        arm.apply(m, d, i)
        if i % (hz // 25) == 0:
            q.append(d.qpos.copy())
        if i % (hz // 50) == 0:
            closeups.append(d.qpos.copy())
        a[i, 11:20] = d.xpos[bodies[:3]].ravel() * 1000
        a[i, 20:29] = d.qvel[58:76].reshape(3, 6)[:, :3].ravel()
        a[i, 29] = np.max(np.abs(d.qvel[arm.arm]) / rates)
        mjcf.advance(m, d)
        if d.warning.number.any():
            raise ArithmeticError(f"step {s}")
        if d.ncon:
            c = d.contact
            uv = c.geom
            cats = kind[uv[:, 0], uv[:, 1]]
            a[i, 30] = max(0, -c.dist.min() * 1000)
            a[i, 31] = max(0, -c.dist[cats != 10].min(initial=0) * 1000)
            a[i, 32] = max(0, -c.dist[(cats == 6) | (cats == 7)].min(initial=0) * 1000)
            a[i, 33:36] = d.qvel[67:70]
            a[i, 36:39] = d.qvel[73:76]
            a[i, 39] = max(0, -c.dist[(cats >= 1) & (cats <= 5)].min(initial=0) * 1000)
            for j in np.flatnonzero(cats >= 0):
                k = cats[j]
                if not k:
                    u, v = uv[j]
                    extra.add((names[u], names[v]))
                    continue
                mjcf.contact_force(m, d, int(j), scratch)
                a[i, k] += scratch[0]
                if k == 6:
                    normal = c[j].frame.reshape(3, 3)
                    load = (scratch[:3] @ normal) * (
                        1.0 if names[u] == "white" else -1.0
                    )
                    a[i, 40:42] += load @ d.xmat[bodies[0]].reshape(3, 3)[:, 1:]
    return {
        "half": np.array(closeups),
        "trace": a,
        "poses": np.array(q),
        "extra": np.array(sorted(extra), str),
        "hz": hz,
        "angle": angle,
        "pitch": pitch,
        "offset": offset,
    }
