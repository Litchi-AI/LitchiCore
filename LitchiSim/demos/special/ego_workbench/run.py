"""Run independent tool-control episodes, optionally recording lane zero."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .runtime import Env, TASKS


def task_args(parser, *, required=True):
    spec = parser.add_mutually_exclusive_group(required=required)
    spec.add_argument("--task", choices=TASKS)
    spec.add_argument("--recipe", type=Path, help="Bound reference written by from_video")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--spread", type=float, help="Fraction of calibrated variation in [0,1]")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-graph", action="store_true")


def resolve(args):
    data = json.loads(args.recipe.read_text()) if args.recipe else {}
    if args.recipe:
        if data.get("schema") != 1 or data.get("task") not in TASKS:
            raise ValueError("Unknown recipe version or task")
        args.task = data["task"]
    if args.spread is None:
        args.spread = data.get("spread", 1.)
    if args.seed is None:
        args.seed = data.get("seed", 17)
    args.params = data.get("params", {})
    return data


@torch.no_grad()
def episode(env, action_fn=None, *, record=False):
    """Score the first terminal event in each independent lane, at most one horizon."""
    n = env.num_envs
    active = torch.ones(n, device=env.device, dtype=torch.bool)
    wins = torch.zeros_like(active)
    failures = torch.zeros_like(active)
    ticks = torch.zeros_like(active, dtype=torch.int32)
    returns = torch.zeros(n, device=env.device)
    obs = env.runtime.obs
    trace = [env.runtime.render("state")] if record else []
    for _ in range(env.horizon):
        action = env.expert() if action_fn is None else action_fn(obs)
        obs, r, done, timeout, info = env.step(action)
        ticks += active
        returns += torch.where(active, r, 0.)
        wins |= active & info["success"]
        failures |= active & info["failure"]
        active &= ~(done | timeout)
        if record:
            trace.append(env.runtime.render("state"))
    lengths = ticks.cpu().numpy()
    stats = dict(task=env.runtime.task, worlds=n, successes=int(wins.sum()),
                 failures=int(failures.sum()), timeouts=int((~(wins|failures)).sum()),
                 mean_return=float(returns.mean()), min_return=float(returns.min()),
                 min_steps=int(lengths.min()), max_steps=int(lengths.max()),
                 lane0_steps=int(lengths[0]), lane0_success=bool(wins[0]),
                 observation_dim=env.obs_dim, action_dim=env.action_dim, horizon=env.horizon)
    states = {k: torch.stack([s[k] for s in trace[:lengths[0]+1]]).cpu().numpy()
              for k in (trace[0] if trace else {})}
    return stats, states


def main(argv=None, prog=None):
    # E144 has a single native controller and a 25 Hz recording format.
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--task")
    selected, remaining = selector.parse_known_args(argv)
    if selected.task == "E144":
        from demos.industrial.carton_knot.run import main as run_knot

        return run_knot(remaining, prog="litchisim run carton-knot")

    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    task_args(p, required=False)
    p.add_argument("--num-envs", type=int, default=1)
    paths = p.add_mutually_exclusive_group()
    paths.add_argument("--record", type=Path, help="New folder for the episode NPZ and metrics")
    paths.add_argument("--out", type=Path, help="Record and render into a new output folder")
    p.add_argument("--policy", type=Path, help="Policy checkpoint from train.py (default feedback)")
    p.add_argument("--render", action="store_true", help="Also render a video in --record/ovrtx")
    p.add_argument("--ovrtx-python", type=Path, default=os.environ.get("OVRTX_PYTHON"))
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--fps", type=int, default=30, help="Playback only. Simulation is always 30 Hz")
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--height", type=int, default=512)
    args = p.parse_args(argv)
    if args.out:
        args.record, args.render = args.out, True
        if not args.recipe and not args.task:
            args.task = "E222"
    if not args.task and not args.recipe:
        p.error("select a --task or --recipe")
    data = resolve(args)
    if args.render and not args.record:
        p.error("--render requires --record")
    if args.record:
        args.record.mkdir(parents=True, exist_ok=False)
    env = Env(args.task, args.num_envs, args.device, args.seed, spread=args.spread,
              graph=not args.no_graph, auto_reset=False, params=args.params)
    policy = None
    if args.policy:
        from .train import load_policy
        policy = load_policy(args.policy, env)
    stats, states = episode(env, policy, record=bool(args.record))
    stats.update(seed=args.seed, spread=args.spread, params=args.params, graph=not args.no_graph,
                 policy=args.policy.name if args.policy else "feedback", hz=30,
                 reference_sha256=data.get("sha256"))
    result = json.dumps(stats, indent=2, allow_nan=False)
    print(result, flush=True)
    if args.record:
        (args.record / "episode.json").write_text(result + "\n")
        np.savez_compressed(args.record / "states.npz", **states)
    if args.render:
        from .visual import render
        frames = ({k: v[t] for k, v in states.items()} for t in range(stats["lane0_steps"]+1))
        print(render(env.runtime.module, args.task, frames, args.record / "ovrtx",
                     python=args.ovrtx_python, samples=args.samples, device=str(env.device),
                     width=args.width, height=args.height, fps=args.fps))


if __name__ == "__main__":
    main()
