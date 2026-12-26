"""Fold the sleeves and hem, carry the packet and straighten the hem."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp

from . import handling
from .physics import Direct

FPS = 25
FOLD_END = 375
CARRY_END = 599
EARLY_RELEASE = 555
ALIGNED_RELEASE = 580
SLEEVES_END = 270
TURN_END = 388
LAST_FRAME = 738
PARAMETERS = {
    "finish": False,
    "hz": 500,
    "substeps": 4,
    "worlds": 1,
    "iter": 8,
    "mu": 1.25,
    "reach": 0.0165,
    "spring": 3550000.0,
    "damping": 1030.0,
    "height": 0.01145,
    "tuck": 0.057,
    "hem": -0.219,
    "hy": 0.133,
    "end": 0.21,
    "carry": 0.012,
    "cy": 0.139,
    "cuff": 0.375,
    "pad_margin": 0.0015,
    "shaft_margin": 0.0024,
    "sleeve_release": 0.04,
    "hem_release": 0.057,
    "hem_height": 0.0111,
    "roll": 0.0,
    "pullaway": 0.0,
    "narrow": -0.006,
    "cuff_x": -0.202,
    "carry_x": 0.161,
    "fold_x": -0.192,
    "phase": 0.96,
    "offset": 0.0,
    "bend": 5.8e-05,
    "hem_offset": 0.005,
    "elbow_y": 0.227,
    "elbow_x": 0.083,
    "elbow_z": 0.0155,
    "elbow_end": 0.063,
    "lift": 0.315,
    "drop": -0.365,
    "preload": 0.00045,
    "release": 0.028,
}


def regrasp(row, *, straighten, grasp=(0.144, 0.155)):
    sx, sy, sz = row["tips"][0]
    sy = -sy - 0.018
    # Each row gives seconds, wrist target x, lateral distance, height and grip.
    if not straighten:
        x, y = grasp
        h, c, pressure = 0.0097, 1.22, 0.00025
        path = np.array(
            [
                [0.0, sx, sy, sz, 0.0],
                [0.8, x, y, h, 0.0],
                [1.09, x, y, h - pressure, c],
                [2.07, x, y, 0.315, c],
                [2.70, x - 0.048, y, 0.315, c],
                [4.66, -0.432, y, 0.315, c],
                [5.23, -0.432, y, 0.165, c],
                [6.08, -0.324, y, 0.030, c],
                [6.44, -0.324, y, 0.030, 0.0],
                [7.24, -0.324, y, 0.161, 0.0],
                [8.24, -0.340, 0.316, 0.180, 0.0],
                [9.08, -0.340, 0.316, 0.180, 0.0],
            ]
        )
        return [path, path]

    def side(x, y, h, xe, ye, he):
        return np.array(
            [
                [0.0, sx, sy, sz, 0.0],
                [1.12, x, y, 0.138, 0.0],
                [1.78, x, y, h, 0.0],
                [2.04, x, y, h - 0.001, 1.14],
                [2.52, x + 0.032, y + 0.013, h + 0.046, 1.14],
                [3.24, xe, ye, he, 1.14],
                [3.52, xe, ye, he, 0.0],
                [4.14, xe + 0.022, ye, 0.139, 0.0],
                [5.24, -0.315, 0.311, 0.178, 0.0],
                [5.65, -0.315, 0.311, 0.178, 0.0],
            ]
        )

    # Draw the hem past the far edge of the insert, then let the cloth
    # settle before lifting the pads. Pinch forces and timing stay unchanged.
    return [
        side(-0.425, 0.124, 0.048, -0.267, 0.143, 0.030),
        side(-0.425, 0.100, 0.05, -0.267, 0.142, 0.029),
    ]


def folded_prefix(path, last=375):
    """Read the released fold or transfer pose, including its measured history."""
    from ..pattern import pattern

    initial, _, _, _ = pattern(long_sleeve=True)
    with np.load(path, allow_pickle=False) as archive:
        meta = {k: archive[k] for k in ("faces", "panel", "uv", "shirt", "dt")}
        samples = {k: archive[k][: last + 1] for k in archive.files if k not in meta}
    if (
        int(meta["shirt"]) != len(initial)
        or float(meta["dt"]) != 1.0 / PARAMETERS["hz"]
    ):
        raise ValueError("Expected the long-sleeve geometry at the native servo rate")
    if any(
        len(a) != last + 1 or not np.isfinite(a).all() for a in samples.values()
    ) or np.any(samples["invalid"]):
        raise ValueError(f"Need valid frames 0 through {last}")
    return [{k: v[i] for k, v in samples.items()} for i in range(last + 1)], meta


def insert_coverage(data, g):
    """Minimum fraction of the insert enclosed over the last ten observations."""
    from ..env import between

    xyz = wp.array(data["x"][-10:], dtype=wp.vec3)
    faces = wp.array(g.faces[g.faces.max(axis=1) < g.shirt], dtype=int)
    enclosed = wp.zeros((xyz.shape[0], g.n - g.shirt), dtype=int)
    wp.launch(between, dim=enclosed.shape, inputs=[xyz, faces, g.shirt, enclosed])
    return float(enclosed.numpy().mean(axis=1).min())


def record(
    folder,
    open_transfer=False,
    resume_fold=None,
    *,
    resume_carry=None,
    early_smooth=False,
    grasp=None,
    technique=None,
):
    if technique not in (None, "aligned", "staggered"):
        raise ValueError(f"Unknown handling technique {technique}")
    if technique and (
        resume_carry or early_smooth or open_transfer or grasp is not None
    ):
        raise ValueError("A technique supplies its own contact and timing settings")
    fold_only = technique == "staggered"
    if fold_only and resume_fold:
        raise ValueError("Staggered sleeves start from the unfolded garment")
    if grasp is None:
        grasp = (0.144, 0.155)
    if early_smooth and open_transfer:
        raise ValueError("The open-hand control has no smoothing phase")
    if resume_carry and (open_transfer or resume_fold):
        raise ValueError(
            "Resuming after transfer requires a single closed-hand recording"
        )
    folder.mkdir(parents=True, exist_ok=False)
    wp.init()
    wp.set_device("cuda:0")
    start = 2 if resume_carry else 1 if resume_fold else 0
    source = resume_carry or resume_fold
    handoff = EARLY_RELEASE if early_smooth else CARRY_END
    paths = None
    if fold_only:
        sleeves = handling.sleeves()
        paths = (sleeves, handling.turn_hem(sleeves, SLEEVES_END / FPS))
    elif technique == "aligned":
        handoff = ALIGNED_RELEASE
        paths = (None, handling.transfer_and_smooth((handoff - FOLD_END) / FPS))
    rows, meta = (
        folded_prefix(source, handoff if resume_carry else FOLD_END)
        if source
        else ([], None)
    )
    if fold_only:
        lengths = (SLEEVES_END, TURN_END - SLEEVES_END)
    elif technique == "aligned":
        lengths = (FOLD_END, LAST_FRAME - FOLD_END)
    else:
        lengths = (FOLD_END, handoff - FOLD_END, LAST_FRAME - handoff)
    for stage, frames in enumerate(lengths):
        if stage < start:
            continue
        previous = rows[-1] if rows else None
        if paths is not None:
            sides = paths[stage]
        else:
            sides = (
                regrasp(previous, straighten=stage == 2, grasp=grasp) if stage else None
            )
        # Keep the carry spline fixed through release. The early stroke
        # starts as soon as both hands have lifted clear of the parcel.
        if stage == 2 and early_smooth:
            for side in sides:
                side[1:8, 0] -= 0.27
                side[-1, 0] = frames / FPS + 0.09
        seconds = frames / FPS
        if stage == 0 and not fold_only:
            seconds = 23.08
        elif stage == 1 and paths is None:
            seconds = (CARRY_END - FOLD_END) / FPS
        params = SimpleNamespace(
            **PARAMETERS,
            seconds=seconds,
            open=open_transfer and stage == 1,
        )
        if fold_only:
            params.bend = 6e-6
        sim = Direct(params, previous, sides, soft_jersey=fold_only)
        if (
            meta is not None
            and stage == start
            and (
                not np.allclose(meta["uv"], sim.g.uv, rtol=0, atol=1e-12)
                or not all(
                    np.array_equal(meta[key], getattr(sim.g, key))
                    for key in ("faces", "panel")
                )
            )
        ):
            raise ValueError("Recording and simulated cloth topology differ")
        if not rows:
            rows.append(sim.record())
        for i in range(frames):
            for _ in range(params.hz // FPS):
                sim.arm.step(sim.enqueue)
            row = sim.record()
            if np.any(row["invalid"]) or not np.all(np.isfinite(row["x"])):
                raise RuntimeError(f"Invalid step at frame {len(rows)}")
            rows.append(row)
            if i % 25 == 24:
                print("Recorded frame", len(rows) - 1, flush=True)
        sim.arm.validate()
        g = sim.g
        # The open-hand control ends before straightening.
        if stage == 1 and open_transfer:
            break
    data = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    np.savez(
        folder / "states.npz",
        **data,
        uv=g.uv,
        panel=g.panel,
        faces=g.faces,
        shirt=g.shirt,
        dt=1.0 / params.hz,
    )
    info = {
        "frames": len(rows),
        "fps": FPS,
        "technique": technique,
        "fold_only": fold_only,
        "insert_coverage_last_10_min": insert_coverage(data, g),
        "final_extents_m": np.ptp(data["x"][-1, : g.shirt], axis=0).tolist(),
    }
    if not fold_only:
        lift = slice(FOLD_END, handoff + 1)
        z = data["x"][lift, :, 2].min(axis=1)
        delta = data["x"][-1, :, 0] - data["x"][FOLD_END, :, 0]
        info.update(
            open_transfer=open_transfer,
            resumed_from_fold=bool(resume_fold),
            resumed_from_carry=bool(resume_carry),
            smoothing_handoff_frame=None if open_transfer else handoff,
            insert_translation_x_m=float(delta[g.shirt :].mean()),
            shirt_translation_x_m=float(delta[: g.shirt].mean()),
            carry_grasp_m=None if resume_carry or paths else list(grasp),
            airborne_bimanual_frames=int(
                np.sum((z > 0.035) & (data["e"][lift] > 0).all(axis=1))
            ),
            airborne_frames_above_35mm=int(np.sum(z > 0.035)),
            peak_minimum_height_m=float(z.max()),
        )
        if paths:
            info["carry_grasps_m"] = [side[1, 1:3].tolist() for side in paths[1]]
    (folder / "episode.json").write_text(json.dumps(info, indent=2))
    print(info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True, type=Path)
    parser.add_argument(
        "--open-transfer",
        action="store_true",
        help="Keep fingers open during the carry attempt",
    )
    parser.add_argument(
        "--resume-fold",
        type=Path,
        help="Use frames 0 to 375 of a compatible states.npz",
    )
    parser.add_argument(
        "--resume-carry",
        type=Path,
        help="Continue from a released packet at frame 599 (555 with --early-smooth)",
    )
    parser.add_argument(
        "--early-smooth",
        action="store_true",
        help="Begin the E222 hem stroke on the first withdrawal after transfer",
    )
    parser.add_argument(
        "--carry-grasp",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="Transfer pinch x and lateral distance in metres (default 0.144 0.155)",
    )
    parser.add_argument(
        "--technique",
        choices=("aligned", "staggered"),
        help="Offset the two transfer grips (aligned) or inspect a staggered sleeve fold only",
    )
    args = parser.parse_args()
    if args.technique and (
        args.resume_carry
        or args.open_transfer
        or args.early_smooth
        or args.carry_grasp
        or (args.technique == "staggered" and args.resume_fold)
    ):
        parser.error(
            "Only --technique aligned may combine with --resume-fold. Use other overrides separately."
        )
    if args.resume_carry and (
        args.resume_fold or args.open_transfer or args.carry_grasp
    ):
        parser.error("--resume-carry cannot change a recorded transfer")
    record(
        args.record,
        args.open_transfer,
        args.resume_fold,
        resume_carry=args.resume_carry,
        early_smooth=args.early_smooth,
        grasp=args.carry_grasp,
        technique=args.technique,
    )


if __name__ == "__main__":
    main()
