"""Simulate the plastic bag, check the load and render the solved meshes with OVRTX."""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp
import yaml

from .pattern import FPS
from .scene import ROOT, build, summary


def simulate(cfg, output):
    setup = build(cfg)
    bag = setup.runtime_backend
    for _ in range(int(setup.warmup_seconds / setup.dt)):
        setup.warmup_step()
    films, loads = [], []

    def keep():
        f, g = bag.points()
        films.append(f.copy())
        loads.append(g.copy())

    keep()
    for n in range(int(setup.duration / setup.dt)):
        setup.step(n * setup.dt, {})
        keep()
    report = dict(summary=summary(bag), config=cfg, per_frame=bag.rows)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    setup.verify()
    record = output / "bag.npz"
    np.savez_compressed(
        record,
        film=np.asarray(films),
        fruit=np.asarray(loads),
        tris=bag.grid["tris"],
        chart=bag.grid["chart"],
        fruit_faces=bag.fruit_faces,
        grips=bag.grid["grips"],
        jaw_centres=bag.targets[:len(films)].mean(axis=2),
    )
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/plastic_bag.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--python", type=Path, help="OVRTX worker Python")
    parser.add_argument("--record", type=Path, help="reuse an existing solved bag.npz")
    parser.add_argument("--frames", type=int, help="shorter simulation in 24 fps frames")
    parser.add_argument(
        "--no-render", action="store_true", help="simulation and native contact checks only"
    )
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--samples", type=int, default=64)
    opts = parser.parse_args(argv)
    if opts.record and (opts.no_render or opts.frames is not None):
        parser.error("--record requires a render without --frames")
    if opts.width < 32 or opts.width % 32:
        parser.error("width must be a positive multiple of 32 for 16:9 video")
    output = opts.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load(opts.config.read_text())
    cfg["sim"]["device"] = opts.device
    if opts.frames is not None:
        cfg["sim"]["duration"] = opts.frames / FPS
    wp.init()
    with wp.ScopedDevice(opts.device):
        record = opts.record or simulate(cfg, output)
        if opts.no_render:
            return 0
        from litchisim.render.ovrtx.stage import render_usd

        from .replay import export

        with np.load(record) as solved:
            stage, lights, frames = export(dict(solved), output, opts.device)
    video = render_usd(
        stage,
        output / "render",
        start=0,
        end=frames - 1,
        fps=FPS,
        resolution=(opts.width, opts.width * 9 // 16),
        samples=opts.samples,
        denoise=True,
        max_bounces=10,
        path_tracing_caches=False,
        device=opts.device,
        python=opts.python,
        environment=lights,
        studio_lights=False,
    )
    print(video, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
