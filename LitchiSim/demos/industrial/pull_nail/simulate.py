"""A free smooth nail with a depth-dependent wood friction limit."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from demos.industrial.hammer_nail.board import resistance

from .motion import END, Hand
from .scene import BORE, DEPTH, HEIGHT, NAIL, M, T, model

FPS = 25


def simulate(hz=4000, depth=DEPTH, offset=0.0, strength=1.0, mode="pull"):
    """Advance the free bodies alongside the torque-controlled hand."""
    m = model(hz, offset, depth)
    t = np.arange(round(END * hz)) / hz
    d = mj.MjData(m)
    drive = Hand(m, t, mode=mode)
    d.qpos[:58] = drive.pos[0]
    return integrate(m, d, t, drive, hz, depth, offset, strength)


STATE = mj.mjtState.mjSTATE_INTEGRATION


def integrate(
    m, d, t, drive, hz, depth, offset, strength, *, compression=1.0, resume=None
):
    """Integrate one interval with native contact, axial slip and reaction."""
    board, nail, hammer = [m.body(k).id for k in ("stock", "nail", "hammer")]
    names = [m.geom(i).name for i in range(m.ngeom)]
    torque = np.zeros(3)
    kind = np.zeros((m.ngeom, m.ngeom), int)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            h = 0
            if b == "handle" and m.body(m.geom_bodyid[i]).name.startswith("right_"):
                h = 1 if "thumb" in a else 2
            if (a.startswith("rock") or a == "face") and b.startswith("wood"):
                h = 3
            if a.startswith("tine") and b == "head":
                h = 4 if a.endswith("_0") else 5
            if a.startswith("tine") and b == "shank":
                h = 6
            if a.startswith("tine") and b.startswith("wood"):
                h = 7
            if a in ("shank", "head") and b.startswith("wood"):
                h = 8
            if a.startswith("wood") and b == "table":
                h = 9
            if a == "face" and b == "head":
                h = 25
            if h:
                kind[i, j] = kind[j, i] = h
    cfg = {"entry_resistance_N": 0.0, "gradient_N_m": 840.0 * strength}
    q = np.empty(6)
    poses = []
    # Columns are time, 9 normal loads, tool XYZ and pitch, signed depth,
    # axial friction, cap in tool space, tip in bore space, friction bound,
    # stock drift and deepest contact. Distances in the trace are mm.
    tr = np.zeros((len(t), 31))
    slip = 0.0
    prev = depth * M
    if resume is not None:
        mj.mj_setState(m, d, resume["integration"], STATE)
        slip, prev = resume["bore"]
        if not np.isclose(d.time, t[0], atol=1e-8, rtol=0):
            raise ValueError("State and controller times differ")
    center = np.array([NAIL, 0, T * 0.5]) * M
    unknown = set()
    start = round(t[0] * hz)
    # FR3 joint speed limits in radians per second.
    rates = np.array([2.175] * 4 + [2.61] * 3)
    face = np.array([0.048, 0, 0.0295])
    for i, s in enumerate(t):
        mjcf.kinematics(m, d)
        drive.apply(m, d, start + i)
        A = d.xmat[board].reshape(3, 3)
        tip = d.xpos[nail]
        z = A[:, 2]
        local = A.T @ (tip - d.xpos[board]) - center
        inside = -local[2]
        active = inside > 0 and abs(local[0]) < BORE * M and abs(local[1]) < BORE * M
        # A short elastic pre-slip range regularizes the axial dry friction.
        # The bore walls carry lateral loads through native contact.
        limit = force = 0.0
        d.qfrc_applied[58:] = 0
        if active:
            limit = resistance(cfg, inside)
            delta = inside - prev
            slip += delta
            force = np.clip(30e3 * slip + 6.0 * hz * delta, -limit, limit * compression)
            slip = np.clip(slip, -limit / 30e3, limit * compression / 30e3)
            pt = tip + z * (0.5 * inside)
            F = force * z
            mj.mj_applyFT(m, d, F, torque, pt, nail, d.qfrc_applied)
            mj.mj_applyFT(m, d, -F, torque, pt, board, d.qfrc_applied)
        else:
            slip = 0.0
        prev = inside
        if i % (hz // FPS) == 0:
            poses.append(d.qpos.copy())
        h = d.xmat[hammer].reshape(3, 3)
        p = d.xpos[hammer]
        N = d.xmat[nail].reshape(3, 3)
        c = h.T @ (tip + N[:, 2] * (HEIGHT * M) - p)
        row = tr[i]
        row[0] = s
        row[10:13] = (p - [0, 0, T * M]) * 1000
        row[13:16] = (np.arctan2(h[0, 2], h[2, 2]), inside * 1000, force)
        row[16:19] = c * 1e3
        row[19:22] = local * 1e3
        row[22:24] = [limit, np.linalg.norm(d.xpos[board][:2] - [0, offset * M]) * 1e3]
        # 25 is face contact. 26:29 locate its centre relative to the cap.
        row[26:29] = (p + h @ face - tip - N[:, 2] * 0.0337) * 1e3
        row[29] = np.max(abs(d.qvel[29:36]) / rates)
        row[30] = limit * compression
        mjcf.advance(m, d)
        for j, c in enumerate(d.contact):
            u, v = c.geom
            k = kind[u, v]
            if not k:
                unknown.add((names[u], names[v]))
            else:
                mjcf.contact_force(m, d, j, q)
                row[k] += q[0]
            row[24] = max(row[24], -c.dist * 1e3)
    assert np.isfinite(tr).all()
    state = np.empty(mj.mj_stateSize(m, STATE))
    mj.mj_getState(m, d, state, STATE)
    return {
        "integration": state,
        "bore": np.array([slip, prev]),
        "poses": np.array(poses),
        "trace": tr,
        "unknown": np.array(sorted(unknown), dtype=str),
        "hz": hz,
    }


def evaluate(data):
    """Check both load paths, then separation, landing and sustained rest."""
    a = data["trace"]
    t = a[:, 0]
    hz = int(data["hz"])
    hand = (a[t > 0.2, 1:3] > 0.05).all(axis=1).mean()
    pry = (a[:, 3] > 0.5) & (a[:, 4] > 0.02) & (a[:, 5] > 0.02) & (a[:, 22] > 0)
    loaded = pry.sum() / hz
    claw = a[:, 4:7].sum(axis=1) > 0.004
    clear = np.flatnonzero(a[:, 21] > 0.0)
    last = np.flatnonzero(claw)
    release = int(last[-1]) if len(last) else -1
    carried = bool(len(clear) and release > clear[0] and np.max(a[claw, 21]) > 25.0)
    landed = (
        np.flatnonzero(
            (np.arange(len(t)) > release) & (a[:, 8] > 0.01) & (a[:, 21] > 0.0)
        )
        if carried
        else []
    )
    tail = t >= t[-1] - 0.20
    # Track both ends of the nail so rotation cannot pass for rest.
    final = data["poses"][-6:]
    axis = Rotation.from_quat(np.roll(final[:, 68:72], -1, axis=1)).as_matrix()[:, :, 2]
    tip = final[:, 65:68] / M
    ends = np.c_[tip, tip + axis * HEIGHT]
    motion = float(np.max(np.linalg.norm((ends - ends[-1]).reshape(-1, 3), axis=1)))
    quiet = bool(
        (a[tail, 8] > 0.01).all()
        and not claw[tail].any()
        and (a[tail, 21] > 0).all()
        and np.max(np.abs(axis[:, 2])) < 0.2
        and motion < 0.20
    )
    overlap = a[:, 24].max()
    drift = a[:, 23].max()
    success = bool(
        hand > 0.98
        and loaded > 0.10
        and carried
        and len(landed)
        and quiet
        and drift < 2
        and overlap < 0.65
        and not len(data["unknown"])
    )
    return {
        "success": success,
        "grip_fraction": float(hand),
        "both_claws_loaded_s": float(loaded),
        "depth_mm": float(a[0, 14]),
        "peak_withdrawal_resistance_N": float(max(0.0, -a[:, 15].min())),
        "peak_claw_load_N": float(a[:, 4:6].sum(axis=1).max()),
        "peak_pivot_load_N": float(a[:, 3].max()),
        "tip_clearance_mm": float(a[:, 21].max()),
        "exit_s": float(t[clear[0]]) if len(clear) else None,
        "last_claw_contact_s": float(t[release]) if carried else None,
        "landing_s": float(t[landed[0]]) if len(landed) else None,
        "settled_on_board": quiet,
        "final_motion_mm": motion,
        "board_drift_mm": float(drift),
        "peak_overlap_mm": float(overlap),
        "other_contacts": data["unknown"].tolist(),
    }
