"""A free smooth nail with a depth-dependent wood friction limit."""

import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.cuda_mj import ImplicitData

from .batch import FPS, ClawBatch
from .motion import END, Hand
from .scene import DEPTH, HEIGHT, M, model


def make_batch(hz=4000, depth=DEPTH, offset=0.0, strength=1.0, mode="pull",
               *, device="cuda:0", num_envs=1, record=False):
    m = model(hz, offset, depth)
    t = np.arange(round(END * hz)) / hz
    modes, selection = np.unique(np.broadcast_to(mode, (num_envs,)), return_inverse=True)
    if not set(modes).issubset({"pull", "miss", "open", "stop"}):
        raise ValueError("unknown pull control")
    plans = [Hand(m, t, mode=name) for name in modes]
    return ClawBatch(m, ImplicitData(m), t, plans, selection, hz, depth, offset, strength,
                     device=device, record=record)


def simulate(hz=4000, depth=DEPTH, offset=0.0, strength=1.0, mode="pull",
             *, device="cuda:0", num_envs=1):
    """Advance the free bodies alongside the torque-controlled hand."""
    batch = make_batch(hz, depth, offset, strength, mode, device=device, num_envs=num_envs, record=True)
    batch.step(batch.length)
    results = batch.results()
    return results[0] if num_envs == 1 else results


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
