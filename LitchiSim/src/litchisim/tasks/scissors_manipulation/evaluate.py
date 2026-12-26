"""Success-rate evaluation for the scissors manipulation task.

Play protocol (deployment-realistic, mirroring regrind's Play config): every env starts
at the demo beginning (no RSI, no trajectory augmentation), full gravity, and rolls the
deterministic policy to the demo end. An env is *successful* if its object-keypoint
tracking error never exceeds the training deviation threshold (0.15 m) — i.e. the
policy carries the object through the whole demonstration.

Usage:
    uv run python -m litchisim.tasks.scissors_manipulation.evaluate \
        --checkpoint outputs/scissors_manipulation/training/<run>/model_XXXX.pt \
        --num-envs 32 --device cuda:0
"""

from __future__ import annotations

import argparse

import torch

from litchisim.rl import RLEnvironment, RslRlVecEnvWrapper
from litchisim.rl.rsl_rl import LitchiSimOnPolicyRunner

from .env_cfg import make_scissors_manipulation_env_cfg
from .rl_cfg import make_scissors_manipulation_ppo_cfg


def evaluate(
    checkpoint: str,
    *,
    num_envs: int = 32,
    device: str = "cuda:0",
    threshold: float = 0.15,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    cfg = make_scissors_manipulation_env_cfg(device=device, num_envs=num_envs, training=False)
    env = RLEnvironment(cfg, device=device)
    wrapped = RslRlVecEnvWrapper(env)
    runner = LitchiSimOnPolicyRunner(wrapped, make_scissors_manipulation_ppo_cfg().to_dict(), None, device)
    runner.load(checkpoint, map_location=device)
    policy = runner.get_inference_policy(device=device)

    try:
        obs, _ = wrapped.reset()
    except Exception:
        env.close()
        raise
    max_err = torch.zeros(num_envs, device=device)
    done_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
    reached_end = torch.zeros(num_envs, dtype=torch.bool, device=device)
    horizon = env.runtime.motion.length + 5
    for _ in range(horizon):
        with torch.inference_mode():
            action = policy(obs)
        obs, _, dones, extras = wrapped.step(action)
        # NOTE: on the step an env finishes, the harness has already reset it before
        # signals are read, so per-step signals reflect the fresh episode; max_err
        # freezes at done. Demo completion is read from the demo_end termination term
        # directly (it is a plain termination, not a truncation).
        err = torch.norm(
            env.runtime.signal("current_object_keypoints")
            - env.runtime.signal("target_object_keypoints"),
            dim=-1,
        ).mean(-1)
        max_err = torch.where(done_mask, max_err, torch.maximum(max_err, err))
        completed = env.termination_manager.term_dones["demo_end"]
        reached_end |= completed & ~done_mask
        done_mask |= dones.bool()
        if done_mask.all():
            break

    success = reached_end & (max_err < threshold)
    result = {
        "num_envs": num_envs,
        "success_rate": float(success.float().mean().item()),
        "reached_demo_end_rate": float(reached_end.float().mean().item()),
        "mean_max_keypoint_err": float(max_err.mean().item()),
        "median_max_keypoint_err": float(max_err.median().item()),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threshold", type=float, default=0.15)
    args = parser.parse_args()
    result = evaluate(
        args.checkpoint, num_envs=args.num_envs, device=args.device, threshold=args.threshold
    )
    for k, v in result.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
