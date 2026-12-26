"""Reconstruct fingertip support, tool travel and the exported volume offline."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import map_coordinates

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.custom.granular_bed import UNIT

from .model import FPS, TEETH, TOOL, TOP, build
from .station import DX, SIZE, tray


def verify(path, expect="success"):
    state = np.load(path / "states.npz")
    h = state["height"]
    initial = tray()
    mask = initial >= 0.0
    base = np.where(mask, np.rint(initial / UNIT), -1).astype(np.int32)
    assert np.all(h[:, ~mask] == -1) and np.all(h[:, mask] >= 0)
    error = np.sum(h - base, axis=(1, 2), dtype=np.int64)
    assert not np.any(error), "sand balance"
    out = json.loads((path / "episode.json").read_text())
    assert out["max_volume_error_quanta"] == 0
    m, _, _ = build()
    d = mj.MjData(m)
    body = m.body("rake").id
    shaft = m.geom("shaft").id
    thumb = m.geom("skin_r_thumb_distal").id
    head = []
    hold = []
    for q in state["q"]:
        d.qpos[:] = q
        mjcf.kinematics(m, d)
        tips = (
            d.xpos[body]
            + (np.c_[TEETH * 0, TEETH, TEETH * 0] - TOOL) @ d.xmat[body].reshape(3, 3).T
        )
        head.append(tips)
        pads = [
            i if j == shaft else j
            for i, j in (c.geom for c in d.contact)
            if i == shaft or j == shaft
        ]
        hold.append(thumb in pads and len(set(pads)) >= 3)
    head = np.asarray(head)
    force = state["wrench"][:, :3]
    dx = np.diff(head[:, 2, :2], axis=0)
    work = -np.sum(force[1:, :2] * dx)
    delta = (h[-1] - base) * UNIT
    scores = []
    for sign in (1, -1):
        # Sample the bed at the actual moved tine locations, away from both ends.
        track = (
            (head[:, 2, 1] * sign > 0)
            & (head[:, 2, 2] < TOP - 0.001)
            & (force[:, 2] > 0.004)
        )
        x = head[track]
        if len(x) > 4:
            x = x[2:-2]
            coords = x[:, :, [1, 0]] / DX + (SIZE - 1) * 0.5
            scores.append(
                np.median(
                    map_coordinates(delta, coords.transpose(2, 0, 1), order=1), axis=0
                )
            )
        else:
            scores.append(np.zeros(5))
    if expect == "success":
        assert all(out["success"]) and all(out["legal"])
        assert all(hold) and head[-1, :, 2].min() > TOP + 0.012
        assert (force[:, 2] > 0.004).sum() >= 43 and work > 0.001
        assert (np.asarray(scores) < -0.00045).sum(axis=1).min() >= 4, (
            "four distinct furrows per pass required"
        )
    else:
        assert not any(out["success"])
        if expect == "air":
            assert np.all(h == base) and not np.any(force)
        if expect == "drop":
            assert not hold[-1]
    return dict(
        expected=expect,
        frames=len(head),
        supported=sum(hold) / FPS,
        stroke_depth_mm=np.round(-np.asarray(scores) * 1e3, 3).tolist(),
        peak_reaction=float(force[:, 2].max()),
        resisted_work_j=float(work),
        volume_error=int(np.max(abs(error))),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("--expect", choices=["success", "air", "drop"], default="success")
    args = ap.parse_args()
    print(json.dumps(verify(args.path, args.expect), indent=2))


if __name__ == "__main__":
    main()
