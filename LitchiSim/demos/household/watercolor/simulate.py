"""Coupled rigid bodies and flexible contact, followed by passive colour transport."""

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from .garden import study
from .motion import Servo, targets
from .scene import make
from .tufts import COUNT, Contact


def rigid(hz, film_hz, young_pa, control, pattern="swatch"):
    rows = study(control) if pattern == "garden" else np.asarray(targets(control))
    stop = rows[-1, 0]
    m = make(1 / hz, pattern)
    d = mj.MjData(m)
    times = np.arange(round(stop * hz)) / hz
    servo = Servo(m, times, control, rows)
    d.qpos[:58] = servo.pos[0]
    contact = Contact(m, young_pa)
    qpos = np.empty((round(stop * 100), m.nq))
    bend = np.zeros((len(qpos), COUNT, 3), np.float32)
    n = round(stop * film_hz)
    pos = np.zeros((n, COUNT, 2))
    loads = np.zeros((n, COUNT))
    slip = np.zeros((n, 2))
    surface = np.full(n, -2, int)
    forces = np.zeros((len(qpos), 4))
    measure = np.zeros(6)
    drift = np.zeros((len(qpos), 3))
    worst = 0.0
    pair = np.zeros((m.ngeom, m.ngeom), int)
    for i in range(m.ngeom):
        name = m.geom(i).name
        if name.startswith("left_"):
            pair[i, :] = pair[:, i] = 4
            pair[i, m.geom("stock").id] = pair[m.geom("stock").id, i] = 3
        if name.startswith("right_"):
            pair[i, :] = pair[:, i] = 4
            idx = 1 if name.startswith("right_thumb") else 2
            pair[i, m.geom("grip").id] = pair[m.geom("grip").id, i] = idx
    for i in range(len(times)):
        mjcf.kinematics(m, d)
        if pattern == "garden" and i >= hz // 4 and i % (hz // 100) == 0:
            drift[i // (hz // 100)] = servo.track_grip(m, d, i, hz // 100)
        servo.apply(m, d, i)
        hit = contact.step(d)
        if i % (hz // film_hz) == 0 and hit is not None:
            j = i // (hz // film_hz)
            surface[j], pos[j], loads[j], _delta, slip[j] = hit
        capture = i % (hz // 100) == 0
        if capture:
            k = i // (hz // 100)
            qpos[k] = d.qpos
            if hit is not None:
                bend[k] = hit[3]
        mjcf.advance(m, d)
        if capture:
            for k0, c in enumerate(d.contact):
                worst = max(worst, -c.dist)
                label = pair[c.geom1, c.geom2]
                if label:
                    mjcf.contact_force(m, d, k0, measure)
                    forces[k, label - 1] += measure[0]
    return {
        "qpos": qpos,
        "drift": drift,
        "bend": bend,
        "forces": forces,
        "depth": worst,
        "control": control,
        "pattern": pattern,
        "hz": hz,
        "young_pa": young_pa,
        "film_hz": film_hz,
        "surface": surface,
        "pos": pos,
        "loads": loads,
        "slip": slip,
    }
