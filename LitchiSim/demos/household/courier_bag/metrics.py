"""Acceptance metrics for courier bag simulation traces."""

import numpy as np


def judge(trace, broke_step, columns, layers, *, preroll_frames):
    """Judge raw observations independently of controller targets or animation."""
    steps = np.asarray(broke_step)
    cols, layers = np.asarray(columns), np.asarray(layers)
    if steps.ndim != 1 or not len(steps) or steps.shape != cols.shape or steps.shape != layers.shape:
        raise ValueError("Expected one timestamp, column and layer per seam tie")
    pre = [r for r in trace if r["preroll"]]
    shot = [r for r in trace if not r["preroll"]]
    broken = steps >= 0
    inversions = 0
    for layer in np.unique(layers):
        idx = np.flatnonzero((layers == layer) & broken)
        inversions += int(np.count_nonzero(np.diff(steps[idx[np.argsort(cols[idx])]]) < 0))
    peak = max((r["ratio"] for r in pre), default=float("inf"))
    unloaded = len(pre) == preroll_frames and all(
        r["left_force"] == 0.0 and r["right_force"] == 0.0 for r in pre
    )
    n_pre = max((r["broken"] for r in pre), default=0)
    valid = bool(trace and all(r["finite"] and np.isfinite(r["ratio"]) for r in trace))
    timestamps = np.array([r["step"] for r in trace])
    history_ok = bool(
        len(timestamps)
        and np.all(np.diff(timestamps) > 0)
        and all(r["broken"] == np.count_nonzero(broken & (steps < r["step"])) for r in trace)
        and [r["preroll"] for r in trace] == [True] * len(pre) + [False] * len(shot)
    )
    loaded = False
    if broken.any():
        first = int(steps[broken].min())
        for k, row in enumerate(shot):
            if row["step"] > first:
                loaded = row["left_force"] > 1.0 and any(
                    r["first_pinch_step"] is not None and r["first_pinch_step"] <= first
                    for r in shot[max(0, k - 1) : k + 1]
                )
                break
    passed = valid and bool(
        pre
        and shot
        and history_ok
        and loaded
        and broken.all()
        and unloaded
        and n_pre == 0
        and peak < 0.5
        and inversions == 0
    )
    return dict(
        passed=passed,
        finite=valid,
        preroll_broken=n_pre,
        unloaded_preroll=unloaded,
        preroll_max_ratio=peak,
        broken=int(broken.sum()),
        ties=len(steps),
        inversions=inversions,
        loaded=loaded,
        history_consistent=history_ok,
    )


def check_unloaded(rows, frames, substeps):
    if len(rows) != frames or any(
        not r["preroll"]
        or not r["finite"]
        or r["broken"]
        or r["tick"] != i
        or r["step"] != (i + 1) * substeps
        or not 0 <= r["ratio"] < 0.5
        or r["left_force"] != 0
        or r["right_force"] != 0
        or r["first_pinch_step"] is not None
        or any(r["strip_pad_peak"])
        for i, r in enumerate(rows)
    ):
        raise ValueError("Expected a full pristine unloaded preroll")
