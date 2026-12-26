"""An offline episode, including the load that deposits graphite on stock."""

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from .blade import axis, centerline, elastic, response
from .motion import STOP, Hand
from .scene import FREE, L, frame, model

FPS = 25


def simulate(hz=2000, goal=200.0, offset=0.0, mode="mark", spring=1.0, rigidity=0.042):
    m = model(hz=hz, spring=spring, offset=offset)
    d = mj.MjData(m)
    t = np.arange(round(hz * STOP)) / hz
    drive = Hand(m, t, mode=mode, lift=29.0 if mode == "high" else 3.5)
    d.qpos[:58] = drive.pos[0]
    table = response(rigidity)
    stock, case, blade, _pencil = [
        m.body(n).id for n in ("stock", "case", "blade", "pencil")
    ]
    trace = np.zeros((len(t), 16))
    measured = []
    st = []
    marks = []
    handle = m.geom("shaft").id
    grip = m.geom("housing").id
    seating = m.geom("lip").id
    tip = m.geom("lead").id
    top = m.geom("wood").id
    bench = m.geom("table").id
    codes = np.zeros((m.ngeom, m.ngeom), int)
    for i in range(m.ngeom):
        a = m.geom(i).name
        if a.startswith("left_"):
            codes[i, grip] = codes[grip, i] = 1 if "thumb" in a else 2
        if a.startswith("right_"):
            codes[i, handle] = codes[handle, i] = 3 if "thumb" in a else 4
    codes[seating, top] = codes[top, seating] = 5
    codes[tip, top] = codes[top, tip] = 6
    codes[bench, grip] = codes[grip, bench] = 7
    codes[bench, top] = codes[top, bench] = 8
    codes[grip, top] = codes[top, grip] = 9
    codes[bench, seating] = codes[seating, bench] = 7
    tmp = np.zeros(6)
    other = set()
    peak = 0.0
    tick = None
    for i, s in enumerate(t):
        mjcf.kinematics(m, d)
        if i == round(3.4 * hz) and mode not in ("idle", "open"):
            # The pencil arm sights the requested mark only on a taut, seated tape.
            span = d.qpos[74] + FREE
            seated = trace[i - hz // 10 : i, 5].mean() > 0.08
            if span > goal * 0.001 + 0.012 and seated:
                tick = centerline(
                    axis(d, case, blade), table, 1.0 - goal * 0.001 / span
                )
            drive.sight(m, d, tick)
        drive.apply(m, d, i)
        elastic(d, table)
        key = i % (hz // FPS) == 0
        if key:
            measured.append(d.qpos.copy())
            st.append(np.array(axis(d, case, blade)))
        z = trace[i]
        z[0] = s
        z[10:] = (
            d.qpos[74],
            d.qvel[72],
            d.qpos[73],
            np.max(abs(d.qfrc_applied[drive.arm])),
            d.xpos[case, 2],
            d.xpos[stock, 0],
        )
        mjcf.advance(m, d)
        for j, c in enumerate(d.contact):
            a, b = c.geom
            h = codes[a, b]
            if h == 0:
                other.add((m.geom(a).name, m.geom(b).name))
                continue
            peak = max(peak, -c.dist)
            mjcf.contact_force(m, d, j, tmp)
            z[h] += tmp[0]
            if h == 6 and tmp[0] > 0.02:
                p, Q = frame(d, stock)
                x, y, _ = Q.T @ (c.pos - p)
                marks.append((s, x, y, tmp[0]))
    assert np.isfinite(trace).all() and d.time > STOP - 0.001
    return {
        "poses": np.array(measured),
        "ribbon": np.array(st),
        "trace": trace,
        "marks": np.array(marks).reshape(-1, 4),
        "tick": np.array([] if tick is None else tick),
        "overlap": peak,
        "others": np.asarray(sorted(other), dtype=str),
        "goal": float(goal),
        "hz": hz,
        "spring": spring,
        "rigidity": rigidity,
    }


def evaluate(data):
    a = data["trace"]
    t = a[:, 0]
    span = a[:, 10] + FREE
    quiet = (t >= 3.48) & (t <= 5.75)
    grip = (t >= 1.36) & (t < 7.68)
    late = t >= 8.46
    marks = data["marks"]
    seated = np.mean(a[quiet, 5] > 0.025)
    length = 0.0
    load = 0.0
    mark = None
    if len(marks):
        length = float(np.ptp(marks[:, 2]) * 1000)
        mark = L * 0.5 - float(np.median(marks[:, 1]) * 1000.0)
        load = float(np.median(marks[:, 3]))
    active = np.flatnonzero((t > 5.78) & (a[:, 5] > 0.025))
    release = float(t[active[-1]]) if len(active) else None
    pos = data["poses"]
    drift = float(np.max(np.linalg.norm(pos[:, 58:60] - pos[0, 58:60], axis=1)) * 1e3)
    finger = np.mean((a[grip, 1:3] > 0.02).all(axis=1))
    held = np.mean((a[t > 0.2, 3:5] > 0.02).all(axis=1))
    down = bool(
        np.all(a[late, 7] > 0.05)
        and not a[late, 1:3].any()
        and np.max(abs(a[late, 11])) < 0.05
    )
    success = bool(
        length > 15
        and abs(mark - float(data["goal"])) < 1.5
        and seated > 0.985
        and drift < 2
        and finger > 0.98
        and held > 0.99
        and down
        and release
        and a[-1, 10] < 0.001
        and not len(data["others"])
    )
    return {
        "success": success,
        "mark_mm": mark,
        "mark_length_mm": length,
        "writing_load_N": load,
        "read_tick_mm": (data["tick"] * 1000).tolist(),
        "deployed_mm": float(span[quiet].mean() * 1000),
        "caught_fraction": float(seated),
        "hook_load_N": float(np.median(a[quiet, 5])),
        "release_s": release,
        "final_extension_mm": max(0.0, float(a[-1, 10]) * 1e3),
        "top_retraction_m_s": float(-a[:, 11].min()),
        "peak_energy_J": float(
            data["spring"] * 1.15 * (0.56 * a[:, 10].max() + 0.5 * a[:, 10].max() ** 2)
        ),
        "largest_stock_drift_mm": drift,
        "case_grasp": float(finger),
        "pencil_grasp": float(held),
        "case_released": down,
        "peak_overlap_mm": 1e3 * float(data["overlap"]),
        "peak_arm_Nm": float(a[:, 13].max()),
        "other_contacts": data["others"].tolist(),
    }
