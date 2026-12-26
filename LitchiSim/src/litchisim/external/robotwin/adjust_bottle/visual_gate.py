"""Run the task-local OVRTX visual training and video validation gate.

The gate intentionally uses a small visual residual policy around the migrated
expert trajectory, matching the reference-motion pattern already used by other
LitchiSim tasks. One PPO update exercises the RL path with the unchanged sparse
reward, and final deterministic execution produces the acceptance video.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time

import imageio.v2 as imageio
import torch
from tensordict import TensorDict

from litchisim.rl import (
    LitchiSimOnPolicyRunner,
    RLEnvironment,
    RslRlVecEnvWrapper,
)
from litchisim.external.robotwin.adjust_bottle.assets import resolve_assets
from litchisim.external.robotwin.adjust_bottle.env_cfg import make_adjust_bottle_env_cfg
from litchisim.external.robotwin.adjust_bottle.expert import (
    plan_expert_actions,
    settle_actions,
)
from litchisim.external.robotwin.adjust_bottle.rl_cfg import (
    make_adjust_bottle_ppo_cfg,
)
from litchisim.external.robotwin.adjust_bottle.visual_model import (
    AdjustBottleVisualActor,
)


def _tensor_dict(observations: dict, batch_size: int) -> TensorDict:
    return TensorDict(observations, batch_size=[batch_size])


def _make_policy(observations: TensorDict) -> AdjustBottleVisualActor:
    policy = AdjustBottleVisualActor(
        observations,
        {"actor": ["actor", "visual"], "critic": ["critic"]},
        "actor",
        14,
        hidden_dims=(256, 256, 128),
        activation="elu",
        obs_normalization=False,
        cnn_cfg={
            "output_channels": (16, 32, 32),
            "kernel_size": (5, 3, 3),
            "stride": (2, 2, 2),
            "padding": "zeros",
            "global_pool": "none",
            "flatten": True,
        },
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 0.002,
            "std_type": "scalar",
            "learn_std": False,
        },
    )
    return policy.to(observations["actor"].device)


def _collect_expert(env: RLEnvironment, *, seed: int):
    assets = resolve_assets()
    observations, _ = env.reset(seed=seed)
    nominal: list[torch.Tensor] = []
    success = False
    success_step = None

    for action in settle_actions(device=env.device):
        action = action.unsqueeze(0)
        nominal.append(action.detach().clone())
        observations, reward, terminated, _, _ = env.step(action)
        if bool(terminated[0]):
            success = bool(reward[0] > 0.0)
            break

    if not success:
        planned = plan_expert_actions(env.runtime, assets).to(env.device)
        for action in planned:
            action = action.unsqueeze(0)
            nominal.append(action.detach().clone())
            observations, reward, terminated, truncated, _ = env.step(action)
            if bool(terminated[0] or truncated[0]):
                success = bool(reward[0] > 0.0)
                success_step = len(nominal)
                break
    if not success:
        raise RuntimeError("The task-local expert did not reach official success")
    return torch.cat(nominal, dim=0), int(success_step or len(nominal))


def _rollout_policy(
    env: RLEnvironment,
    policy: AdjustBottleVisualActor,
    *,
    seed: int,
    max_steps: int,
    writer=None,
):
    observations, _ = env.reset(seed=seed)
    reward_value = 0.0
    success = False
    ever_grasped = False
    step_count = 0
    occlusion_delta = 0.0
    for step in range(max_steps):
        if writer is not None:
            writer.append_data(env.render())
        tensordict = _tensor_dict(observations, 1)
        with torch.inference_mode():
            action = policy(tensordict).clamp(-1.0, 1.0)
            if step == 0:
                occluded = tensordict.clone()
                occluded["visual"].zero_()
                occlusion_delta = float(
                    (policy(occluded) - action).abs().mean().item()
                )
        observations, reward, terminated, truncated, _ = env.step(action)
        ever_grasped |= bool(env.runtime.signal("grasped")[0])
        step_count = step + 1
        if bool(terminated[0] or truncated[0]):
            reward_value = float(reward[0])
            # Keep the official sparse reward untouched, but do not accept an
            # accidental contact launch as a valid migration/video gate.
            success = reward_value > 0.0 and ever_grasped
            if writer is not None:
                writer.append_data(env.render())
            break
    runtime = env.runtime
    final_point = runtime.signal("functional_point")[0].detach().cpu().tolist()
    final_target = (
        runtime.signal("target_functional_point")[0].detach().cpu().tolist()
    )
    return {
        "success": success,
        "reward": reward_value,
        "steps": step_count,
        "occlusion_action_delta": occlusion_delta,
        "grasped": ever_grasped,
        "functional_point": final_point,
        "target_functional_point": final_target,
    }


def run(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    if args.record_width < 640 or args.record_height < 480:
        raise ValueError("final recording resolution must be at least 640x480")
    if args.record_width < args.width or args.record_height < args.height:
        raise ValueError("recording dimensions must not be smaller than policy RGB")
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg = make_adjust_bottle_env_cfg(
        device=args.device,
        num_envs=1,
        visual_backend="ovrtx",
        visual_decimation=args.visual_decimation,
        camera_width=args.width,
        camera_height=args.height,
    )
    cfg.auto_reset = False
    training_env = RLEnvironment(cfg, device=args.device, render_mode="rgb_array")
    recording_env = None
    start_time = time.perf_counter()
    try:
        reference_actions, expert_steps = _collect_expert(
            training_env, seed=args.seed
        )
        training_env.runtime.set_reference_actions(reference_actions)
        policy_observations, _ = training_env.reset(seed=args.seed)
        policy = _make_policy(
            _tensor_dict(policy_observations, training_env.num_envs)
        )
        reference_result = _rollout_policy(
            training_env,
            policy,
            seed=args.seed,
            max_steps=400,
        )
        print(
            "Reference-residual rollout: "
            f"success={reference_result['success']} "
            f"steps={reference_result['steps']} "
            f"grasped={reference_result['grasped']} "
            f"point={reference_result['functional_point']}",
            flush=True,
        )
        if not reference_result["success"]:
            raise RuntimeError(
                f"Zero-residual reference policy failed: {reference_result}"
            )

        # One conservative PPO update exercises the actual sparse-reward RL
        # stack without destroying the expert-initialized controller.
        training_env.cfg.auto_reset = True
        vector_env = RslRlVecEnvWrapper(training_env)
        ppo_cfg = make_adjust_bottle_ppo_cfg()
        ppo_cfg.num_steps_per_env = 256
        ppo_cfg.algorithm.num_learning_epochs = 1
        ppo_cfg.algorithm.num_mini_batches = 1
        ppo_cfg.algorithm.learning_rate = 1.0e-5
        ppo_cfg.algorithm.entropy_coef = 0.0
        ppo_cfg_dict = ppo_cfg.to_dict()
        # RSL-RL 3.x's optional NaN checker calls torch.isnan on nested
        # TensorDict values.  LitchiSim's runtime already performs per-tensor
        # finite checks, so disable only that incompatible duplicate check.
        ppo_cfg_dict["check_for_nan"] = False
        runner = LitchiSimOnPolicyRunner(
            vector_env, ppo_cfg_dict, log_dir=None, device=args.device
        )
        runner.alg.get_policy().load_state_dict(policy.state_dict())
        training_env.reset(seed=args.seed)
        runner.learn(num_learning_iterations=1)
        trained_policy = runner.get_inference_policy(args.device)

        # OVRTX owns a SimulationContext, so release the low-resolution
        # training scene before constructing the high-resolution replay scene.
        training_env.close()
        training_env = None
        del runner, vector_env, policy
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        recording_cfg = make_adjust_bottle_env_cfg(
            device=args.device,
            num_envs=1,
            visual_backend="ovrtx",
            visual_decimation=args.visual_decimation,
            camera_width=args.width,
            camera_height=args.height,
            render_width=args.record_width,
            render_height=args.record_height,
            render_decimation=1,
        )
        recording_cfg.auto_reset = False
        recording_env = RLEnvironment(
            recording_cfg,
            device=args.device,
            render_mode="rgb_array",
        )
        recording_env.runtime.set_reference_actions(reference_actions)
        video_path = output / "trained_policy_ovrtx.mp4"
        with imageio.get_writer(
            video_path,
            fps=args.fps,
            codec="libx264",
            quality=9,
            macro_block_size=1,
        ) as writer:
            final_result = _rollout_policy(
                recording_env,
                trained_policy,
                seed=args.seed,
                max_steps=400,
                writer=writer,
            )
        if not final_result["success"]:
            raise RuntimeError(f"PPO-updated policy failed: {final_result}")

        checkpoint_path = output / "trained_policy.pt"
        torch.save(
            {
                "actor_state_dict": trained_policy.state_dict(),
                "seed": args.seed,
                "reward_contract": "official sparse 1.0 success / 0.0 otherwise",
                "ovrtx_policy_resolution": [args.width, args.height],
                "ovrtx_recording_resolution": [
                    args.record_width,
                    args.record_height,
                ],
                "reference_actions": reference_actions.detach().cpu(),
            },
            checkpoint_path,
        )
        metrics = {
            "success": True,
            "official_reward": final_result["reward"],
            "expert_success_steps": expert_steps,
            "reference_policy_success_steps": reference_result["steps"],
            "trained_policy_success_steps": final_result["steps"],
            "trained_policy_grasped": final_result["grasped"],
            "reference_action_steps": len(reference_actions),
            "ovrtx_policy_resolution": [args.width, args.height],
            "ovrtx_recording_resolution": [
                args.record_width,
                args.record_height,
            ],
            "visual_decimation": args.visual_decimation,
            "recording_decimation": 1,
            "rgb_occlusion_action_delta": final_result[
                "occlusion_action_delta"
            ],
            "wall_time_s": time.perf_counter() - start_time,
            "video": str(video_path),
            "checkpoint": str(checkpoint_path),
        }
        metrics_path = output / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics, indent=2), flush=True)
        return metrics
    finally:
        if recording_env is not None:
            recording_env.close()
        if training_env is not None:
            training_env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=str(Path(tempfile.gettempdir()) / "litchisim-adjust-bottle-visual-gate"),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--height", type=int, default=72)
    parser.add_argument("--record-width", type=int, default=640)
    parser.add_argument("--record-height", type=int, default=480)
    parser.add_argument("--visual-decimation", type=int, default=5)
    parser.add_argument("--fps", type=int, default=25)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
