"""Make lemon tea from a whole fruit in a single GPU episode."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

from .env import Env
from .motion import FILM_FPS, FPS, HZ


class Film:
    """Native solver states of lane zero at the camera rate, without interpolation."""

    KEYS = (
        "q tool sample liquid tick mass pos rot center strain phi owner "
        "fill_position fill_amount pour_position pour_amount"
    ).split()

    def __init__(self, duration):
        count = int(duration * FILM_FPS)
        self.ticks = np.rint(np.arange(1, count + 1) * HZ / FILM_FPS).astype(int)
        self.frames = []

    def expose(self, views):
        self.frames.append(lane(views, self.KEYS))

    def states(self, env):
        g = env.station.g.geo
        return dict(origin=g.origin, pitch=g.pitch, time=env.station.reference[self.ticks, -1], **stacked(self.frames))


def lane(views, keys):
    """A copy of the first environment's state."""
    return {k: (views[k][0].to(torch.int8) if k == "owner" else views[k][0].clone()) for k in keys}


def stacked(frames):
    return {k: torch.stack([f[k] for f in frames]).cpu().numpy() for k in frames[0]}


def record(env, save):
    frames = []
    hist = []
    s = env.station
    torch.cuda.synchronize(env.device)
    start = time.monotonic()
    film = Film(env.horizon / FPS) if save else None
    for _ in range(env.horizon):
        obs, reward, _, _, info = env.step(film=film)
        if save:
            frames.append(lane(obs | env.film, obs | env.film))
        hist.append(
            {
                k: v.clone()
                for k, v in dict(
                    info,
                    reward=reward,
                    pressure=obs["sample"][:, 13],
                    drink=obs["liquid"][:, 5:14],
                    blade_N=(obs["probe"][:, :2, :3].sum(1)).norm(dim=1),
                    held=obs["held"],
                ).items()
            }
        )
    torch.cuda.synchronize(env.device)
    elapsed = time.monotonic() - start
    metrics = stacked(hist)
    drink = metrics["drink"] * 1e6
    report = dict(
        worlds=env.num_envs,
        device=torch.cuda.get_device_name(env.device),
        frames=env.horizon,
        hz=FPS,
        solver_hz=HZ,
        material_hz=HZ * s.substeps,
        elapsed_s=elapsed,
        control_steps_per_second=env.num_envs * env.horizon / elapsed,
        parameters=env.params,
        completion=metrics["success"][-1].tolist(),
        stages=metrics["stages"][-1].tolist(),
        pieces=metrics["pieces"][-1].tolist(),
        inside=metrics["inside"][-1].tolist(),
        in_paper=metrics["in_paper"][-1].tolist(),
        outside=metrics["outside"][-1].tolist(),
        presses=metrics["presses"][-1].tolist(),
        peak_pressure_N=metrics["pressure"].max(0).tolist(),
        peak_blade_N=metrics["blade_N"].max(0).tolist(),
        fracture_J=s.g.v.work.numpy()[::2, 0].tolist(),
        juice_ml=drink[-1, :, 3].tolist(),
        tea_ml=drink[-1, :, 4].tolist(),
        served_ml=drink[-1, :, 1].tolist(),
        spilled_ml=drink[-1, :, 2].tolist(),
        liquid_balance_error_ml=np.abs(
            drink[:, :, 3:5].sum(-1) - drink[:, :, :3].sum(-1) - drink[:, :, 5]
        )
        .max(0)
        .tolist(),
    )
    if (
        not all(np.isfinite(v).all() for v in metrics.values())
        or s.diag.numpy()[:, 7].any()
    ):
        raise FloatingPointError("Non-finite simulation")
    states = None
    if save:
        g = s.g.geo
        states = dict(
            dt=1 / HZ,
            origin=g.origin,
            pitch=g.pitch,
            time=s.reference[env.ticks :: env.ticks, -1],
            **stacked(frames),
        )
        if not all(np.isfinite(v).all() for v in states.values()):
            raise FloatingPointError("Non-finite recording")
        film = film.states(env)
    return states, film, metrics, report


def main(argv=None, prog=None):
    ap = argparse.ArgumentParser(prog=prog, description=__doc__)
    paths = ap.add_mutually_exclusive_group()
    paths.add_argument("--out", type=Path, help="Record and render into a new folder")
    paths.add_argument("--record", type=Path, help="Record without rendering")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--disable-cut", action="store_true")
    ap.add_argument("--no-feed", action="store_true")
    for k in (
        "depth",
        "shift",
        "yaw",
        "tilt",
        "lift",
        "dump",
        "push",
        "pour",
        "spread",
        "nozzle",
        "toughness",
        "pitch",
    ):
        ap.add_argument("--" + k, type=float)
    ap.add_argument("--view", choices=["hands", "ego", "wide"], default="hands")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--ovrtx-python", type=Path, default=os.environ.get("OVRTX_PYTHON"))
    args = ap.parse_args(argv)
    wp.config.log_level = wp.LOG_WARNING
    path = args.out or args.record
    if path:
        path.mkdir(parents=True, exist_ok=False)
    params = {k: v for k, v in vars(args).items() if type(v) is float}
    env = Env(
        args.num_envs,
        args.device,
        disable_cut=args.disable_cut,
        feed=not args.no_feed,
        **params,
    )
    states, film, metrics, report = record(env, bool(path))
    result = json.dumps(report, indent=2, allow_nan=False)
    print(result, flush=True)
    if path:
        (path / "episode.json").write_text(result + "\n")
        np.savez_compressed(path / "states.npz", **states)
        np.savez_compressed(path / "film.npz", **film)
        np.savez_compressed(path / "metrics.npz", **metrics)
    if args.out:
        from .visual import shoot

        shoot(
            film,
            path,
            python=args.ovrtx_python,
            view=args.view,
            width=args.width,
            height=args.height,
            spp=args.samples,
            device=args.device,
        )


if __name__ == "__main__":
    main()
