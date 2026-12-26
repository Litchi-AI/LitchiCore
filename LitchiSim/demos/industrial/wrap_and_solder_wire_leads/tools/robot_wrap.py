"""The robot wraps leads round their posts (wrap_run.WrapRun) with a low-resolution Newton viewer preview: a close
view of the active post and a wide view. Writes the preview, the measurements and the leads' end state.

    python -m demos.industrial.wrap_and_solder_wire_leads.tools.robot_wrap --out outputs/wrap_and_solder_wire_leads/robot_wrap --wires 1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np
import yaml

from ..wrap_run import WrapRun
from .quick_view import QuickView, sheet, write

ROOT = Path(__file__).resolve().parents[4]
FPS = 30.0


def lead_probe(cell, w, post) -> dict:
    """The lead's centreline from 3 cm behind the post (mm from the post) and every contact on it in the last step
    (shapes, gap mm, normal force N)."""
    c = 1000 * (w.centerline(cell.body_q) - post)
    return {"nodes": np.round(c[c[:, 0] < 30.0], 2).tolist(),
            "contacts": [[a, b, round(1000 * gap, 3), round(f, 4)] for a, b, gap, f in cell.contacts_of(w.geoms)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--wires", type=int, default=1)
    ap.add_argument("--rate", type=float, default=200.0, help="IK reference rate, Hz")
    ap.add_argument("--until", type=float, help="stop the simulation at this time (diagnostics)")
    ap.add_argument("--probe", type=float, nargs="*", default=[], help="times of close-up stills of the active post")
    ap.add_argument("--set", dest="overrides", action="append", default=[], help="config override key=value")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/wrap_and_solder_wire_leads.yaml").read_text())
    for item in args.overrides:
        key, value = item.split("=", 1)
        node = cfg
        for part in key.split(".")[:-1]:
            node = node[int(part)] if isinstance(node, list) else node[part]
        node[key.split(".")[-1]] = yaml.safe_load(value)
    run = WrapRun(cfg, cfg["stage"]["order"][:args.wires], fps=FPS, rate=args.rate,
                  log=lambda s: print(s, flush=True))
    cell = run.cell
    view = QuickView(cell.model, 640, 400)
    frames, stills = [], []
    clock = time.time()
    while not run.done and (args.until is None or run.t < args.until):
        run.step_frame()
        t = run.t
        post = cell.fixture.posts[run.order[run.active()]]
        if any(abs(t - tp) < 0.5 / FPS for tp in args.probe):
            views = []
            for eye in ([-0.012, 0.0, 0.002], [-0.004, -0.010, 0.004], [-0.002, 0.0, 0.012]):   # along, side, top
                view.look(post + [-0.004, -0.001, 0.0] + eye, post + [-0.004, -0.001, 0.0])
                views.append(view.frame(cell.dyn.state))
            imageio.imwrite(str(args.out / f"probe_{t:.3f}.jpg"), np.concatenate(views, 1))
            w = cell.fixture.wires[run.order[run.active()]]
            (args.out / f"probe_{t:.3f}.json").write_text(json.dumps(lead_probe(cell, w, post), indent=1))
        close = view.look(post + [0.0, 0.06, 0.05], post).frame(cell.dyn.state)   # from the far (+y) side
        wide = view.look([0.12, -0.25, 0.42], [0.47, 0.0, 0.13]).frame(cell.dyn.state)
        img = np.concatenate([close, wide], 1)
        frames.append(img)
        if len(frames) % 15 == 1:
            stills.append(img)
        if len(frames) % 30 == 0:
            print(f"t {t:.1f} s  wall {time.time() - clock:.0f} s  max pen {1000 * cell.max_pen:.2f} mm  "
                  f"ms/step {1e3 * (time.time() - clock) / max(run.k, 1):.1f}", flush=True)
    log = run.report()
    (args.out / "robot_wrap.json").write_text(json.dumps(log, indent=2))
    cell.save_wire_state(args.out / "wrap_state.npz")
    write(args.out / "robot_wrap.mp4", frames, fps=FPS)
    sheet(args.out / "robot_wrap_sheet.jpg", stills, cols=2)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
