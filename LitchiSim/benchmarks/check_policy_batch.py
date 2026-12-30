"""Exercise registered CUDA policies, including selective recovery and first outcomes.

Run from the LitchiSim source tree with the RL dependencies installed, for example
python -m benchmarks.check_policy_batch GranularBag --num-envs 64 --steps 0
"""

import argparse
import json
import time

import torch
import warp as wp

from litchisim.rl import (RLEnvironment, RLTaskContext, RslRlVecEnvWrapper,
                          load_env_cfg, load_rl_cfg, load_runner_cls)
from litchisim.tasks import physical_batches  # noqa: F401


@torch.no_grad()
def check(name, n, device, steps, perturb, checkpoint=None, residual_scale=0.):
    options = {"residual_scale": residual_scale}
    cfg = load_env_cfg(f"LitchiSim-{name}-v0", context=RLTaskContext(
        device=device, num_envs=n, seed=123, options=options,
    ))
    env = RLEnvironment(cfg, device=device)
    runtime = env.runtime

    def controls():
        if runtime.reference_scale:
            return torch.zeros_like(runtime.action)
        with runtime._physics_stream():
            return runtime.backend.nominal_actions().clone()

    try:
        initial = env.reset()[0]["actor"].clone()
        u = controls()
        assert u.shape == runtime.action.shape and torch.isfinite(u).all() and u.abs().max() <= 1.00001
        u[0, 0] = float("nan")
        state, r, done, limit, info = env.step(u)
        assert info["outcomes"]["failure"][0] and done[0] and not limit[0]
        assert torch.isfinite(r).all() and torch.isfinite(state["actor"]).all()
        assert runtime.ticks[0] == 0 and (runtime.ticks[1:] == 1).all()
        assert not env.action_manager.action[0].any()
        torch.testing.assert_close(state["actor"][0], initial[0], rtol=2.e-5, atol=2.e-6)
        before = state["actor"].clone()
        if n > 1:
            reset = env.reset(env_ids=torch.tensor([1], device=device))[0]["actor"]
            torch.testing.assert_close(before[2:], reset[2:], rtol=0., atol=0.)
            assert runtime.ticks[1] == 0 and (runtime.ticks[2:] == 1).all()
        state = env.state_dict()
        env.load_state_dict(state)
        assert not env.episode_length_buf.any() and not runtime.ticks.any()
        policy = None
        if checkpoint:
            task = f"LitchiSim-{name}-v0"
            context = RLTaskContext(device=device, num_envs=n, seed=123, training=False, options=options)
            training = load_rl_cfg(task, context=context)
            wrapped = RslRlVecEnvWrapper(env, clip_actions=training.clip_actions)
            runner = load_runner_cls(task)(wrapped, training.to_dict(), log_dir=None, device=device)
            runner.load(checkpoint, map_location=device)
            policy = runner.get_inference_policy(device=device)
        env.reset()
        horizon = runtime.horizon
        count = min(steps, horizon) if steps else horizon
        active = torch.ones(n, device=device, dtype=torch.bool)
        invalid = torch.zeros_like(active)
        results = torch.zeros((3, n), device=device, dtype=torch.bool)
        returns = torch.zeros(n, device=device)
        terms = ("success", "failure", "horizon")
        durations = torch.zeros(n, device=device, dtype=torch.long)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(count):
            u = controls() if policy is None else policy(wrapped.get_observations()).clamp(-1., 1.)
            if perturb:
                u[1::2, -1] = -1.
            obs, r, dones, limits, extras = env.step(u)
            invalid |= ~torch.isfinite(obs["actor"]).all(1) | ~torch.isfinite(r)
            returns += r * active
            durations += active
            for j, key in enumerate(terms):
                results[j] |= active & extras["outcomes"][key]
            active &= ~(dones | limits)
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        assert not invalid.any()
        assert (results.sum(0) + active.long() == 1).all()
        if count == horizon:
            assert not active.any(), "missing horizon or terminal outcome"
        report = dict(task=name, controller="nominal" if policy is None else "checkpoint",
                      residual_scale=residual_scale, worlds=n, steps=count, horizon=horizon, dt=runtime.physics_dt,
                      seconds=seconds, batch_ms=1000*seconds/count,
                      peak_warp_bytes=wp.get_mempool_used_mem_high(device),
                      peak_torch_bytes=torch.cuda.max_memory_allocated(device),
                      policy_steps_per_second=n * count / seconds,
                      first_episode_steps=int(durations.sum()), reset_checked=True,
                      mean_return=float(returns.mean()), active=int(active.sum()),
                      **{k: int(row.sum()) for k, row in zip(terms[:2], results)})
        report["timeouts"] = int(results[2].sum())
        if perturb:
            report.update(nominal_success=int(results[0, ::2].sum()),
                          alternate_success=int(results[0, 1::2].sum()))
        print(json.dumps(report, allow_nan=False), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=8, help="0 runs one full horizon")
    parser.add_argument("--perturb", action="store_true", help="set last command to -1 in odd worlds")
    parser.add_argument("--checkpoint", help="load a compatible RSL-RL policy for the timed rollout")
    parser.add_argument("--residual-scale", type=float, default=0.)
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 0:
        parser.error("expected positive world count and nonnegative step count")
    check(args.name, args.num_envs, args.device, args.steps, args.perturb, args.checkpoint, args.residual_scale)
