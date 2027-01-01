"""Capture the checked G1/Wuji episode and render its native USD with OVRTX."""

import argparse
import json
from pathlib import Path
import shutil

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "put_wall.yaml"


def capture(cfg, out):
    from .scene import PutWall
    from .trajectory import Trajectory
    from .usd import Replay

    cell = PutWall(cfg)
    for _ in range(int(float(cfg["sim"]["warmup"]) / cell.dt)):
        cell.warmup()
    path = out / "put-wall.usdc"
    stage = Replay(path, cell, cfg, 1 / cell.dt)
    trajectory = Trajectory(cell.robot, cell.dt)
    frame = 1
    stage.snapshot(cell, frame)
    trajectory.snapshot(cell)
    for i in range(round(float(cfg["sim"]["duration"]) / cell.dt)):
        cell.step(i * cell.dt, {})
        frame += 1
        stage.snapshot(cell, frame)
        trajectory.snapshot(cell)
        if cell.done():
            break
    cell.verify()
    trajectory.save(out / "trajectory.npz", cell)
    for _ in range(round(1. / cell.dt)):
        frame += 1
        stage.snapshot(cell, frame)
    stage.save(frame)
    description = {
        "physics": "Newton SolverMuJoCo rigid cartons and articulated films with mobile folded-textile loads",
        "package_forms": {p.product: p.form for p in cell.packages},
        "garment_shift_m": {
            cell.packages[i].product: float(cell.parcels.max_garment_shift[i])
            for i in cell.parcels.garments
        },
        "film_flap_fold_rad": {
            cell.packages[i].product: float(cell.parcels.max_flap_fold[i])
            for i in cell.parcels.garments
        },
        "max_held_film_deflection_m": {
            p.product: float(bend) for p, bend in
            zip(cell.packages, cell.parcels.max_held_bend, strict=True) if not p.is_carton
        },
        "robot": str(cell.robot.path),
        "hand": "Official Wuji Hand 2 Beta2, 20 scalar joints per hand",
        "g1_max_tcp_tracking_error_m": cell.robot.max_error,
        "g1_max_foot_tracking_error_m": cell.robot.max_foot_error,
        "seal_tip_gap_m": cell.parcels.max_tip_gap,
        "contact_max_penetration_m": {
            "right_hand_to_pouch": cell.parcels.max_hand_penetration,
            "pouch_to_fixture": cell.parcels.max_fixture_penetration,
        },
        "arm_fixture_min_clearance_m": cell.clearance.minimum_m,
        "closest_arm_fixture_pair": cell.clearance.closest,
        "fps": 1 / cell.dt,
        "frames": frame,
        "trajectory": "trajectory.npz",
        "episode_duration_s": cell.frame * cell.dt,
        "review_cuts": stage.review_cuts,
        "sorted": [
            {"time_s": t, "barcode": cmd.barcode, "slot": cmd.slot_id, "product": p.product}
            for (t, cmd), p in zip(cell.events, cell.packages, strict=True)
        ],
    }
    (out / "simulation.json").write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
    return description


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--render-out", type=Path)
    parser.add_argument("--robot", type=Path, help="local G1 MJCF with hand meshes")
    parser.add_argument("--device", default="cuda:0", help="OVRTX renderer device")
    parser.add_argument("--python", type=Path, help="OVRTX worker interpreter")
    parser.add_argument("--view", choices=("Review", "Overview", "Infeed", "Grip", "Reader", "Rack", "SortedBins"),
                        default="Review")
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--frames", metavar="START:END", help="inclusive source range to render")
    parser.add_argument("--png", action="store_true", help="also retain renderer RGB frames")
    args = parser.parse_args(argv)
    if args.capture_only and args.render_only:
        parser.error("choose capture-only or render-only")
    if args.width <= 0 or args.width % 2 or args.samples < 1:
        parser.error("width must be positive and even, samples positive")
    out = args.out.expanduser().resolve()
    if args.render_only:
        manifest = json.loads((out / "simulation.json").read_text(encoding="utf-8"))
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"capture directory is not empty: {out}")
        out.mkdir(parents=True, exist_ok=True)
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
        if args.robot is not None:
            cfg["assets"]["robot"] = str(args.robot.expanduser().resolve())
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        manifest = capture(cfg, out)
    if args.capture_only:
        return

    from litchisim.render.ovrtx.stage import render_usd
    from .station import environment

    begin, end = (1, manifest["frames"]) if args.frames is None else map(int, args.frames.split(":"))
    render_dir = args.render_out or out / args.view.lower()
    path = render_usd(
        out / "put-wall.usdc", render_dir,
        start=begin, end=end, fps=manifest["fps"], resolution=(args.width, 2 * round(args.width * 9 / 32)),
        samples=args.samples, denoise=True, path_tracing_caches=False, max_bounces=5,
        camera_name=args.view, device=args.device, python=args.python, write_png=args.png,
        environment=environment(out, manifest), studio_lights=False, texture_streaming=False,
    )
    video = path.with_name("put-wall.mp4")
    shutil.copy2(path, video)
    print(video)


if __name__ == "__main__":
    main()
