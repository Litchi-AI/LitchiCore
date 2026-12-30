"""Independent tap and claw tasks on the same workpiece, with state handoff."""

import numpy as np
from scipy.spatial.transform import Rotation

from demos.industrial.insole_trimming import geometry as g
from demos.industrial.pull_nail.batch import FPS, ClawBatch
from demos.industrial.pull_nail.scene import HEIGHT, M, T, model, quat
from demos.industrial.pull_nail.simulate import evaluate as pull_score
from litchisim.engine.backend.cuda_mj import ImplicitData

from .motion import BLOWS, END, TURN, Arm, trajectory


def rig(hz=4000, depth=9.0):
    m = model(hz, 0.0, depth)
    b = m.body("right_fr3v2_link0")
    b.pos[:2] = [0.09, 0.556]
    b.quat[:] = quat(g.rot("z", np.arctan2(-0.556, -0.09)))
    return m


def make_batch(hz=4000, depth=9.0, strength=1.0, mode="drive", resume=None,
               *, device="cuda:0", num_envs=1, record=False):
    if resume is not None:
        hz = int(resume["hz"])
        depth = float(resume["initial_depth"])
        strength = float(resume["strength"])
    if hz not in (2000, 4000, 6000) or not 7.5 <= depth <= 11 or not np.all(
        (np.asarray(strength) >= .5) & (np.asarray(strength) <= 1.5)
    ):
        raise ValueError("Invalid rate, depth or wood resistance")
    modes, selection = np.unique(np.broadcast_to(mode, (num_envs,)), return_inverse=True)
    if resume is not None:
        allowed = {"pull", "miss"}
    elif "both" in modes:
        allowed = {"both"}
    else:
        allowed = {"drive", "hover"}
    if not set(modes).issubset(allowed):
        raise ValueError("all worlds must share a valid control interval")
    m = rig(hz, depth)
    d = ImplicitData(m)
    times = np.arange(round(END * hz)) / hz
    keys = [trajectory(depth, name) for name in modes]
    plans = [Arm(m, times, points) for points in keys]
    cut = round(TURN * hz)
    if resume is None:
        d.qpos[72:75] = keys[0][0, 1:4] * M
        d.qpos[75:79] = quat(g.rot("y", keys[0][0, 4]))
        if "both" not in modes:
            times = times[:cut]
    else:
        times = times[cut:]
    return ClawBatch(m, d, times, plans, selection, hz, depth, 0., strength, compression=1.65,
                     resume=resume, device=device, record=record)


def simulate(hz=4000, depth=9.0, strength=1.0, mode="drive", resume=None,
             *, device="cuda:0", num_envs=1):
    batch = make_batch(hz, depth, strength, mode, resume, device=device, num_envs=num_envs, record=True)
    batch.step(batch.length)
    results = batch.results()
    if resume is not None:
        depth, strength = float(resume["initial_depth"]), float(resume["strength"])
    for data, wood in zip(results, np.broadcast_to(strength, (num_envs,)), strict=True):
        data.update(initial_depth=depth, strength=float(wood))
    return results[0] if num_envs == 1 else results


def tap_score(data):
    """Measure individual impacts at native rate before slicing the replay."""
    hz = int(data["hz"])
    a = data["trace"][: round(TURN * hz)]
    grip = (a[:, 1:3] > 0.05).all(axis=1)
    contact = np.flatnonzero(a[:, 25] > 1.0)
    groups = (
        np.split(contact, np.flatnonzero(np.diff(contact) > hz * 0.06) + 1)
        if len(contact)
        else []
    )
    events = []
    for group in groups:
        i = group[0]
        j = max(0, i - round(0.002 * hz))
        end = min(i + round(0.020 * hz), len(a) - 1)
        settled = min(group[-1] + round(0.05 * hz), len(a) - 1)
        events.append(
            {
                "t_s": float(a[i, 0]),
                "speed_m_s": float((a[j, 28] - a[i, 28]) * hz * M / max(1, i - j)),
                "offset_mm": float(np.linalg.norm(a[i, 26:28])),
                "peak_normal_N": float(a[group, 25].max()),
                "normal_impulse_Ns": float(a[group, 25].sum() / hz),
                "grip_at_hit": bool(grip[i]),
                "advance_20ms_mm": float(a[end, 14] - a[i, 14]),
                "settled_depth_mm": float(a[settled, 14]),
            }
        )
    advance = a[-1, 14] - a[0, 14]
    early = sum(e["advance_20ms_mm"] for e in events)
    success = bool(
        len(events) == BLOWS
        and grip[a[:, 0] > 0.2].mean() > 0.98
        and advance > 14.0
        and 24.0 < a[-1, 14] < 27.0
        and early > 0.85 * advance
        and abs(a[contact[0], 14] - a[0, 14]) < 0.10
        and all(
            e["grip_at_hit"]
            and e["offset_mm"] < 5.0
            and e["speed_m_s"] > 0.15
            and e["advance_20ms_mm"] > 0.35
            for e in events
        )
        and a[-1, 28] > 20.0
        and a[:, 29].max() < 1.0
        and a[:, 24].max() < 0.65
        and a[:, 23].max() < 2.0
    )
    # Distance along the moving board normal at the final drive frame.
    q = data["poses"][round(TURN * FPS) - 1]
    normal, axis = Rotation.from_quat(
        np.roll([q[61:65], q[68:72]], -1, axis=1)
    ).as_matrix()[:, :, 2]
    gap = normal @ ((q[65:68] - q[58:61]) / M + HEIGHT * axis) - T / 2
    return {
        "success": success,
        "impacts": events,
        "net_advance_mm": float(advance),
        "end_depth_mm": float(a[-1, 14]),
        "under_head_gap_mm": float(gap),
    }


def evaluate(data):
    a = data["trace"]
    report = {}
    if a[0, 0] < TURN:
        report["drive"] = tap_score(data)
    if a[-1, 0] >= TURN:
        start = np.searchsorted(a[:, 0], TURN)
        report["pull"] = pull_score({**data, "trace": a[start:]})
    ratio = float(a[:, 29].max())
    success = (
        all(part["success"] for part in report.values())
        and ratio < 1
        and not len(data["unknown"])
    )
    return {
        "success": success,
        **report,
        "max_speed_fraction": ratio,
        "other_contacts": data["unknown"].tolist(),
    }
