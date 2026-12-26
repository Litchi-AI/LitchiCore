"""The robot solders the wrapped joints (solder_run.SolderRun) with a low-resolution Newton viewer preview; the
solder surfaces are drawn as points. The leads start as a robot_wrap run left them.

    python -m demos.industrial.wrap_and_solder_wire_leads.tools.robot_solder \
        --state outputs/wrap_and_solder_wire_leads/robot_wrap/wrap_state.npz --out outputs/wrap_and_solder_wire_leads/robot_solder
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import yaml

from ..solder_run import SolderRun
from .quick_view import QuickView, sheet, write

ROOT = Path(__file__).resolve().parents[4]
FPS = 30.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, help="wrap_state.npz of a robot_wrap run (default: leads as built)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--joints", type=int, default=3)
    ap.add_argument("--rate", type=float, default=200.0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/wrap_and_solder_wire_leads.yaml").read_text())
    cfg["stage_solder"]["order"] = cfg["stage_solder"]["order"][:args.joints]
    run = SolderRun(cfg, args.state, fps=FPS, rate=args.rate, log=lambda s: print(s, flush=True))
    cell, plan = run.cell, run.plan
    view = QuickView(cell.model, 640, 400)
    frames, stills = [], []
    clock = time.time()
    while not run.done:
        run.step_frame()
        t = run.t
        k_active = next((plan.order[n] for n, (a, b) in enumerate(plan.windows) if t < b), plan.order[-1])
        post = run.geos[k_active][0]
        pts = [v[:: max(1, len(v) // 400)] for v, _ in run.surfaces.values()]
        spheres = (np.vstack(pts), 0.00012, (0.8, 0.8, 0.85)) if pts else None
        close = view.look(post + [-0.02, 0.025, 0.02], post).frame(cell.dyn.state, spheres)
        wide = view.look([0.12, -0.25, 0.42], [0.47, 0.0, 0.13]).frame(cell.dyn.state, spheres)
        img = np.concatenate([close, wide], 1)
        frames.append(img)
        if len(frames) % 15 == 1:
            stills.append(img)
        if len(frames) % 30 == 0:
            print(f"t {t:.1f}  wall {time.time() - clock:.0f} s  max pen {1000 * cell.max_pen:.2f} mm  "
                  f"melted {1000 * run.joints.consumed:.2f} mm", flush=True)
    log = run.report()
    (args.out / "robot_solder.json").write_text(json.dumps(log, indent=2))
    write(args.out / "robot_solder.mp4", frames, fps=FPS)
    sheet(args.out / "robot_solder_sheet.jpg", stills, cols=2)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
