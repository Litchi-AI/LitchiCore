"""Read independent action sensors before comparing to the requested two voices."""

import numpy as np

from .motion import SCORE
from .scene import PIVOT


def events(d):
    hz = int(d["hz"])
    poses = d["poses"]
    h = poses[:, 153:]
    key = poses[:, 65:153]
    F = d["force"]
    V = d["speed"]
    P = d["player"]
    hits = []
    for k in range(88):
        a = h[:, k]
        on = np.flatnonzero((a[1:] >= 0.055) & (a[:-1] < 0.055)) + 1
        off = np.flatnonzero((a[1:] <= 0.018) & (a[:-1] > 0.018)) + 1
        ready = 0
        for j in on:
            if j < ready:
                continue
            releases = off[off > j]
            stop = int(releases[0]) if len(releases) else len(a)
            ready = stop
            t0 = max(0, j - round(0.075 * hz))
            f = F[t0:stop, k]
            idx = int(np.argmax(f))
            hits.append(
                {
                    "note": int(k + 21),
                    "time_s": float(j / hz),
                    "off_s": float(stop / hz),
                    "speed_mps": float(V[j - 1, k] * 0.109),
                    "dip_mm": float(np.sin(key[j:stop, k].max()) * PIVOT * 1000),
                    "finger": int(P[t0 + idx, k]),
                    "force_N": float(f[idx]),
                }
            )
    return sorted(hits, key=lambda e: e["time_s"])


def evaluate(d):
    e = events(d)
    pos = d["poses"]
    errors = []
    correct = []
    pitches = True
    for n in range(21, 109):
        expected = [(t, 5 * s + i + 1) for t, s, i, k, duration in SCORE if k == n]
        hits = [v for v in e if v["note"] == n]
        if len(expected) != len(hits):
            pitches = False
            continue
        for (t, player), event in zip(expected, hits, strict=True):
            errors.append(float(abs(t - event["time_s"])))
            correct.append(player == event["finger"])
    move = float(np.linalg.norm(pos[:, 58:61] - pos[0, 58:61], axis=1).max() * 1000)
    margin = float(d["limit_margin"])
    overlap = float(d["overlap_mm"].max())
    clear = np.abs(pos[-1, 65:]).max() < 0.0003 and d["force"][-1].max() == 0
    allowed = {(5 * s + i, note - 21) for _, s, i, note, _ in SCORE}
    off_key = [
        {
            "finger": int(i + 1),
            "note": int(j + 21),
            "peak_N": float(d["finger_peak"][i, j]),
        }
        for i, j in np.argwhere(d["finger_peak"] > 0)
        if (i, j) not in allowed
    ]
    checks = {
        "no_adjacent_contact": not off_key,
        "sequence": pitches and len(e) == len(SCORE),
        "timing": bool(errors) and max(errors) < 0.05,
        "fingers": bool(correct) and all(correct),
        "load": bool(e)
        and all(
            0.035 < a["speed_mps"] < 0.5
            and 8.2 < a["dip_mm"] < 10.3
            and a["force_N"] > 0.04
            for a in e
        ),
        "clear": bool(clear),
        "joint_limits": margin >= 0,
        "contact": not d["extra"] and overlap < 1.0,
        "drift": move < 0.4,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "off_key": off_key,
        "expected": len(SCORE),
        "played": len(e),
        "extra": d["extra"],
        "max_timing_error_ms": 1000 * max(errors) if errors else None,
        "drift_mm": move,
        "limit_margin_rad": margin,
        "peak_overlap_mm": overlap,
        "events": e,
    }
