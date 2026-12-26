"""Run or photograph an uninterrupted garment-folding episode on CUDA."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

from .env import Env


def record(env, save):
    """Observation takes place at 25 Hz. Keep samples on CUDA until the episode finishes."""
    data = []
    readings = []
    device = env.device
    s = env.station
    torch.cuda.synchronize(device)
    start = time.monotonic()
    for _ in range(env.horizon):
        obs, _, _, _, info = env.step()
        if save:
            data.append({k: v[0].clone() for k, v in obs.items() if k != "xd"})
        readings.append({k: v.clone() for k, v in info.items()})
    torch.cuda.synchronize(device)
    elapsed = time.monotonic() - start
    s.arm.validate()
    values = {k: torch.stack([r[k] for r in readings]).cpu().numpy() for k in info}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise FloatingPointError("Non-finite garment state")
    peak = s.peak.numpy()
    report = {
        "worlds": s.worlds,
        "hz": 25,
        "ticks_per_action": env.ticks,
        "frames": env.horizon,
        "arm_hz": round(1.0 / s.dt),
        "fabric_hz": round(s.substeps / s.dt),
        "vertices": s.g.n,
        "triangles": len(s.g.faces),
        "shirt_vertices": s.g.shirt,
        "card_vertices": s.g.n - s.g.shirt,
        "mass_kg": float(s.g.model.particle_mass[: s.g.n].numpy().sum()),
        "elapsed_including_graph_s": elapsed,
        "device": torch.cuda.get_device_name(device),
        "peak_speed_fraction": peak[:, 0].tolist(),
        "peak_effort_fraction": peak[:, 1].tolist(),
        "joint_limit_excess_rad": peak[:, 2].tolist(),
        "peak_batch_contacts": int(peak[:, 3].max()),
        "contact_buffer_fraction": float(peak[:, 4].max()),
        "cloth_tile_worlds": s.g.width,
        "cloth_overflow": s.g.invalid.numpy().tolist(),
        "breaks": s.slip.numpy().reshape(-1, 2).tolist(),
        "max_clearance": values["clearance"].max(0).tolist(),
        "final": {k: v[-1].tolist() for k, v in values.items()},
    }
    states = {}
    if save:
        g = s.g
        states = dict(
            t=np.arange(1, env.horizon + 1) / 25.0,
            faces=g.faces,
            panel=g.panel,
            uv=g.uv,
            rest=g.rest,
            **{k: torch.stack([r[k] for r in data]).cpu().numpy() for k in data[0]},
        )
    return states, values, report


def main(argv=None, prog=None):
    ap = argparse.ArgumentParser(prog=prog, description=__doc__)
    output = ap.add_mutually_exclusive_group()
    output.add_argument(
        "--record", type=Path, help="New directory for states and checks"
    )
    output.add_argument("--out", type=Path, help="Also render a video")
    ap.add_argument(
        "--fold-only",
        action="store_true",
        help="Run the original folding task without an insert",
    )
    ap.add_argument(
        "--wrist", action="store_true", help="Compare the rigid wrist-mounted tools"
    )
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument(
        "--disable-grip",
        action="store_true",
        help="Retract the needles throughout the same motion",
    )
    ap.add_argument("--lift", type=float, help="Transfer height in metres")
    ap.add_argument(
        "--pickup",
        type=float,
        help="Sole height when regripping the folded shirt in metres",
    )
    ap.add_argument(
        "--fine",
        action="store_true",
        help="Refine the shirt and shorten the VBD substeps",
    )
    ap.add_argument(
        "--view", choices=["wide", "detail", "profile", "hands"], default="hands"
    )
    ap.add_argument("--width", type=int, default=1152)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--ovrtx-python", type=Path, default=os.environ.get("OVRTX_PYTHON"))
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Check recorded lane zero for overlap and self-intersection (requires libigl with CGAL). Requires --record or --out.",
    )
    args = ap.parse_args(argv)
    path = args.out or args.record
    if args.verify and not path:
        ap.error("--verify requires --record or --out")
    if path:
        path.mkdir(parents=True, exist_ok=False)
    wp.config.log_level = wp.LOG_WARNING
    overrides = {
        name: value
        for name, value in (("pickup", args.pickup), ("lift", args.lift))
        if value is not None
    }
    env = Env(
        args.num_envs,
        args.device,
        dex=not args.wrist,
        fine=args.fine,
        insert=not args.fold_only,
        **overrides,
    )
    if args.disable_grip:
        with wp.ScopedStream(env.stream):
            env.station.capacity.zero_()
    states, values, report = record(env, bool(path))
    report.update(
        configuration=env.params,
        verdict_scope="Online geometry and motion only. Run the offline verifier on the recording to check self-intersection.",
        grip_enabled=not args.disable_grip,
        fine=args.fine,
    )
    result = json.dumps(report, allow_nan=False, indent=2)
    print(result, flush=True)
    if path:
        (path / "episode.json").write_text(result + "\n")
        np.savez_compressed(path / "states.npz", **states)
        np.savez_compressed(path / "metrics.npz", **values)
    if args.out:
        from .visual import shoot

        shoot(
            states,
            args.out,
            view=args.view,
            width=args.width,
            height=args.height,
            spp=args.samples,
            python=args.ovrtx_python,
            device=args.device,
        )
    if (args.verify or not args.disable_grip) and not all(report["final"]["success"]):
        raise SystemExit("Garment folding failed in one or more worlds")
    if args.verify:
        from .verify import audit

        checks = audit(path)
        (path / "verification.json").write_text(
            json.dumps(checks, indent=2, allow_nan=False) + "\n"
        )
        if not checks["recorded_checks_pass"]:
            raise SystemExit("Garment recording failed verification")


if __name__ == "__main__":
    main()
