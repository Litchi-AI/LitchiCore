"""Independent kinematic, contact and pigment checks for a recorded lane."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from litchisim.engine.robot.panda_grasp import coupled_pose

from .model import CELL, COLS, LEAF, PAGE, REST, ROWS, UV, build
from .motion import FPS


def check(ok, message):
    if not ok:
        raise ValueError(message)


def audit(folder, expect="full"):
    with np.load(folder / "states.npz") as states:
        r = dict(states)
    report = json.loads((folder / "episode.json").read_text())
    m = build()[0]
    d = mj.MjData(m)
    n = len(r["q"])
    check(
        n == report["frames"]
        and n >= 5
        and all(np.isfinite(v).all() for v in r.values()),
        "Missing or non-finite frames",
    )
    has_pad = np.zeros(7, bool)
    has_paper = np.zeros(7, bool)
    lift = 0.0
    opposed = 0
    drift = []
    for i, q in enumerate(r["q"]):
        coupled_pose(m, d, q, r["v"][i])
        grip = set()
        for c in d.contact:
            if c.dist >= 0.0:
                continue
            names = {m.geom(k).name for k in c.geom}
            if "woodblock" in names:
                grip.update(names)
            for name in names:
                if not name.startswith("relief_"):
                    continue
                j = int(name.split("_")[-1])
                has_pad[j] |= "red_pad" in names
                has_paper[j] |= "paper" in names
        if "skin_r_thumb_distal" in grip and grip.intersection(
            {"skin_r_middle_finger_distal", "skin_r_index_finger_distal"}
        ):
            stamp = d.body("stamp").xpos
            lift = max(lift, float(stamp[2] - REST[2]))
            if stamp[2] > REST[2] + 0.045:
                opposed += 1
                drift.append((stamp - d.body("palm1").xpos).copy())
    min_height = r["q"][:, 29].min()
    gap = np.linalg.norm(d.body("stamp").xpos - d.body("palm1").xpos)
    location = np.linalg.norm(r["q"][-1, 27:30] - REST)
    balance = np.max(np.abs(r["acquired"] - r["ink"] - r["dose"]))
    image = r["image"]
    printed = image.sum((1, 2))
    losses = r["dose"].sum(1) - printed
    check(balance < 5.0e-5 and losses.min() > -5.0e-5, "Pigment was created")
    check(
        (image >= 0.0).all() and (np.diff(image, axis=0) >= -1.0e-7).all(),
        "Paper lost deposited pigment",
    )
    check(
        (r["ink"] >= -1.0e-6).all() and (r["ink"] <= 1.00001).all(),
        "Impossible relief saturation",
    )
    inked = np.flatnonzero(r["acquired"].sum(1) > 1.0e-4)
    deposited = np.flatnonzero(printed > 1.0e-4)
    offset = None
    if len(deposited):
        check(len(inked) > 0 and inked[0] < deposited[0], "Printed before inking")
        y, x = np.indices((ROWS, COLS))
        offset = (
            CELL
            * np.array(
                [
                    ((x - (COLS - 1) / 2) * image[-1]).sum(),
                    ((y - (ROWS - 1) / 2) * image[-1]).sum(),
                ]
            )
            / printed[-1]
        )
        offset = UV @ offset + LEAF[:2] - PAGE[:2]
    if expect == "drop":
        check(
            lift > 0.045
            and not report["success"][0]
            and gap > 0.08
            and not len(deposited),
            "Missing free release",
        )
    else:
        check(
            opposed >= FPS
            and lift > 0.055
            and gap > 0.12
            and location < 0.008
            and min_height > 0.0,
            "Missing grip, release or return",
        )
        check(
            np.max(abs(losses)) < 5.0e-5 and report["legal"][0],
            "Off-sheet ink or illegal motion",
        )
        check(has_paper.all(), "A relief missed the paper")
        if expect == "skip":
            check(not has_pad.any(), "Unexpected pad contact")
        else:
            check(has_pad.any(), "Expected pad contact")
        if expect in ("dry", "skip"):
            check(
                not len(inked) and not len(deposited) and not report["success"][0],
                "Unexpected ink",
            )
        else:
            check(offset is not None, "Did not print")
            shift = report["params"]["shift"]
            check(
                np.linalg.norm(offset - [shift, 0.0]) < 0.006,
                "Mark and press position disagree",
            )
            if expect == "full":
                check(
                    report["success"][0]
                    and r["dose"][-1].min() > 0.25
                    and has_pad.all(),
                    "Incomplete impression",
                )
            elif expect == "shift":
                check(
                    not report["success"][0] and abs(offset[0]) > 0.02,
                    "Intended displaced mark",
                )
            elif expect == "light":
                check(
                    r["dose"][-1].min() < 0.25 and not report["success"][0],
                    "Expected a faint relief",
                )
    return {
        "frames": n,
        "opposed_frames": opposed,
        "lift_m": lift,
        "gripped_excursion_m": np.ptp(np.array(drift), axis=0).tolist()
        if drift
        else None,
        "handle_clearance_m": gap,
        "return_error_m": location,
        "pad": has_pad.tolist(),
        "paper": has_paper.tolist(),
        "pigment_error": balance,
        "raster_error": np.max(abs(losses)),
        "print_offset_mm": (offset * 1000).tolist() if offset is not None else None,
        "ink_frame": int(inked[0]) if len(inked) else None,
        "print_frame": int(deposited[0]) if len(deposited) else None,
        "dose": r["dose"][-1].tolist(),
        "success": report["success"][0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--expect",
        choices=["full", "dry", "skip", "drop", "shift", "light"],
        default="full",
    )
    a = parser.parse_args()
    print(json.dumps(audit(a.path, a.expect), indent=2, default=float, allow_nan=False))


if __name__ == "__main__":
    main()
