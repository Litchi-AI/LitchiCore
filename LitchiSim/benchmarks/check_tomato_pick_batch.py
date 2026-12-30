"""Native press-and-pick regression through the registered ten-action RL task.

Run from the checkout with the official FR3/Wuji2 and split tomato assets.
A benchmark step is one policy action, including all eight physics updates,
pressure, observations, rewards and termination checks. No policy training.
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import newton
import numpy as np
import torch
import warp as wp

from demos.food.cherry_tomato_pick.rl import TASK_ID
from litchisim.rl import RecorderTermCfg, RLEnvironment, RLTaskContext, load_env_cfg


def action_trace(cfg, n, device, controls):
    """Approach both fruits from pregrasp, close, settle and pull by velocity."""
    dt = cfg["sim"]["dt"] * cfg["rl"]["decimation"]
    t = np.arange(round(cfg["rl"]["episode_length_s"] / dt) + 1) * dt
    goals = np.zeros((len(t), 10), dtype=np.float64)

    def ramp(start, end, rounded=0.1):
        u = np.clip((t - start) / (end - start), 0.0, 1.0)
        # Trapezoidal velocity with a short acceleration and braking interval.
        a = np.minimum(u, 1 - u)
        p = np.where(a < rounded, 0.5 * a**2 / rounded, a - rounded / 2)
        return np.where(u < 0.5, p / (1 - rounded), 1 - p / (1 - rounded))

    def close(start, end):
        u = np.clip((t - start) / (end - start), 0.0, 1.0)
        return u * u * (3 - 2 * u)

    robot = cfg["robot"]
    goals[:, 5:8] = -ramp(0.1, 1.2)[:, None] * robot["right_pregrasp_offset_m"]
    goals[:, 9] = close(0.1, 1.2)
    goals[:, :3] = -ramp(1.2, 2.52)[:, None] * robot["left_pregrasp_offset_m"]
    goals[:, 4] = close(2.52, 4.62)
    goals[:, 2] += 0.018 * ramp(4.88, 5.68, 0.35)
    scale = [0.10, 0.10, 0.10, 1.5, 2.0] * 2
    trace = np.diff(goals, axis=0) / (dt * np.asarray(scale))
    if np.abs(trace).max() > 1.00001:
        raise ValueError("Action plan violates the policy speed limit")
    actions = torch.as_tensor(trace, dtype=torch.float32, device=device)[:, None].repeat(1, n, 1)
    # Move each empty left hand a different distance and bring it back.
    actions[1:6, :, 0] = torch.linspace(0, 0.15, n, device=device)
    actions[6:11, :, 0] = -actions[1:6, :, 0]
    if controls:
        actions[:, 1, :5] = 0  # Miss.
        actions[:, 2, 5:] = 0  # No right support. Open after measured release.
        actions[244:, 3, 2] = 0  # Maintain compression but never pull.
    return actions


def check_contact_gates(device):
    """Isolate the previous-step pinch gate, before running real policy controls."""
    from demos.food.cherry_tomato_pick.cluster import _pinches

    # Four fixtures with two fruits apiece. Each fixture has one support
    # and two thumb transforms, plus twenty force rows for pads and links.
    poses = wp.zeros(12, dtype=wp.transform, device=device)
    contact = wp.zeros((80, 2), dtype=wp.vec3, device=device)
    q = wp.to_torch(poses).view(4, 3, 7)
    q[:, :, 6] = 1.0
    forces = wp.to_torch(contact).view(4, 20, 2, 3)
    forces[:, 0, 0, 0] = 2.0
    forces[0, 6, 0, 0] = -2.0  # Same fruit, index distal link.
    forces[1, 1, 1, 0] = -2.0  # Index on another fruit.
    forces[2, 11, 0, 0] = -2.0  # Index of the other hand.
    forces[3, 2, 0, 0] = -2.0  # Valid pinch with no thumb motion.
    rows = wp.array(np.arange(20), dtype=int, device=device)
    columns = wp.array([0, 1], dtype=int, device=device)
    thumbs = wp.array([1, 2], dtype=int, device=device)
    reference = wp.zeros(16, dtype=wp.transform, device=device)
    steps = wp.zeros(16, dtype=int, device=device)
    armed = wp.zeros(8, dtype=int, device=device)

    def advance():
        wp.launch(
            _pinches, dim=8, device=device,
            inputs=(poses, contact, rows, columns, thumbs, 0, 3, 1.0, 3, 0.005, 0.08),
            outputs=(reference, steps, armed),
        )
        return wp.to_torch(armed).tolist()

    if any(advance()):
        raise AssertionError("Premature arming before motion")
    q[:3, 1, 0] = 0.01
    if any(advance()) or advance() != [1, 0, 0, 0, 0, 0, 0, 0]:
        raise AssertionError("Pinch motion, dwell, fruit or hand isolation failed")
    forces[0, 0, 0, 0] = 0
    if any(advance()) or wp.to_torch(steps)[0] != 0:
        raise AssertionError("Contact loss did not clear the hold")


def check_reset(env):
    """Move both arms independently and reset just the last world."""
    n, device = env.num_envs, env.device
    backend = env.runtime.backend
    scene = backend.primary_scene
    if scene.solver.model.world_count != n or len(backend.scenes) != 1:
        raise AssertionError("The registered task did not build one replicated model")
    initial = env.runtime.signal("left_tcp_pose").clone()
    initial_strength = env.runtime.signal("break_force_N").clone()
    bunch_x = env.runtime.signal("tomato_pos")[:, 0].clone()
    masses = wp.to_torch(scene.solver.model.body_mass).view(n, -1)
    initial_mass = masses.clone()
    command = torch.zeros((n, 10), device=device)
    command[:, 0] = torch.linspace(-1, 1, n, device=device)
    command[:, 4] = torch.linspace(1.0, 0.1, n, device=device)
    command[:, 8] = 0.1
    command[:, 9] = 0.5
    ids = torch.arange(n - 1, n, device=device)
    obs, reward, *_ = env.step(command)
    if not torch.isfinite(reward).all() or not torch.isfinite(obs["actor"]).all():
        raise AssertionError("Nonfinite initial observation or reward")
    torch.testing.assert_close(
        env.runtime.signal("hand_closure"), command[:, [4, 9]] * (2.0 * env.step_dt)
    )
    before = {k: v.clone() for k, v in env.runtime.signals().items()}
    relative_x = before["left_tcp_pose"][:, 0] - bunch_x
    if n > 1 and not relative_x[-1] - relative_x[0] > 0.003:
        raise AssertionError("Opposite TCP actions did not create independent motion")
    # Look beyond snapshots. Recomputing FK for every world on a
    # selected reset could change its neighbour's post-damping velocity.
    states = (scene.solver.state_0, scene.solver.state_1)
    buffers = [
        wp.to_torch(getattr(state, field)).view(n, -1)[:-1]
        for state in states for field in ("body_q", "body_qd", "joint_q", "joint_qd")
    ]
    saved = [v.clone() for v in buffers]
    # Exercise the per-world capacity latch outside the scored rollout.
    # Synthetic flags must never conceal a real capacity failure.
    from demos.food.cherry_tomato_pick import mdp

    if env.runtime.signal("solver_overflow").count_nonzero():
        raise AssertionError("Unexpected solver overflow before reset")
    backend.batch.capacity[-1, 0] = 1
    env.runtime.refresh()
    torch.testing.assert_close(mdp.workspace_violation(env), torch.arange(n, device=device) == n - 1)
    env.reset(env_ids=ids)
    if env.runtime.signal("solver_overflow").count_nonzero() or mdp.workspace_violation(env).any():
        raise AssertionError("Selected reset retained an invalid state")
    for current, old in zip(buffers, saved, strict=True):
        torch.testing.assert_close(current, old, atol=0, rtol=0)
    for k in ("hand_closure", "attachment_load", "fruit_detached", "tactile_pressure_Pa"):
        if env.runtime.signal(k)[-1].count_nonzero():
            raise AssertionError(f"Stale {k} after reset")
    torch.testing.assert_close(env.runtime.signal("left_tcp_pose")[-1], initial[-1])
    torch.testing.assert_close(masses[:-1], initial_mass[:-1], atol=0, rtol=0)
    varied = bool(scene.cfg["rl"]["randomization"])
    if varied and (torch.equal(masses[-1], initial_mass[-1]) or torch.equal(
        initial_strength[-1], env.runtime.signal("break_force_N")[-1]
    )):
        raise AssertionError("A training reset must resample fruit mass and break strength")
    for k in ("left_tcp_pose", "hand_closure", "tomato_pos", "fruit_attachment_load",
              "break_force_N", "tactile_pressure_Pa", "dual_arm_command"):
        torch.testing.assert_close(env.runtime.signal(k)[:-1], before[k][:-1], rtol=0, atol=0)
    env.step(command)
    if not varied:
        torch.testing.assert_close(env.runtime.signal("left_tcp_pose")[-1], before["left_tcp_pose"][-1])
        torch.testing.assert_close(env.runtime.signal("tomato_pos")[-1], before["tomato_pos"][-1])
    env.reset()


def run(args, result):
    device, n = args.device, args.num_envs
    wp.init()
    torch.cuda.set_device(device)
    if args.controls:
        check_contact_gates(device)
        result["pinch_gates"] = "passed"
    torch.cuda.reset_peak_memory_stats(device)
    startup = time.perf_counter()
    context = RLTaskContext(num_envs=n, device=device, training=True, seed=42)
    task = load_env_cfg(TASK_ID, context=context)
    cfg = task.runtime.kwargs["backend_factory"].args[0]
    cfg["assets"]["cache_dir"] = str(args.output.parent / "tomato-cache")
    # Match identical material and geometry across versions. Action inputs
    # still differ by world. Test randomized resets separately.
    if not args.randomized:
        cfg["rl"]["randomization"] = {}
    done = torch.zeros(n, device=device, dtype=torch.bool)
    fields = ("success", "dropped", "detached", "grasped", "support_ready", "harvest_distance")
    terminal = torch.zeros((n, len(fields) + 1), device=device)
    flags = torch.zeros(n, dtype=torch.bool, device=device)
    max_rows = torch.zeros(n, dtype=torch.int32, device=device)
    events = []

    def record(env, *, event, env_ids):
        if event == "pre_reset":
            ids = env_ids
            values = torch.cat([env.runtime.signal(k) for k in fields] + [
                env.runtime.signal("fruit_detached").sum(1, keepdim=True)
            ], dim=1)
            terminal[ids] = torch.where(done[ids, None], terminal[ids], values[ids])
            done[ids] = True
            events.append((env.common_step_counter, ids.clone()))
            if not args.reference:
                flags[ids] |= env.runtime.signal("solver_overflow")[ids, 0] != 0
                rows = env.runtime.backend.batch.capacity[:, 1]
                max_rows[ids] = torch.maximum(max_rows[ids], rows[ids])

    task.recorders = {"terminal": RecorderTermCfg(func=record)}
    env = RLEnvironment(task, device=device)
    try:
        observations, _ = env.reset()
        if observations["actor"].shape != (n, 221) or observations["critic"].shape != (n, 236):
            raise AssertionError("Unexpected actor or critic dimensions")
        backend = env.runtime.backend
        scene = backend.primary_scene
        if not args.reference:
            check_reset(env)
        torch.cuda.synchronize(device)
        result.update(setup_check_s=time.perf_counter() - startup, policy_dt_s=env.step_dt,
                      dt_s=env.physics_dt, device=wp.get_device(device).name,
                      newton=newton.__version__, warp=wp.__version__, torch=torch.__version__,
                      contact_limit=cfg["solver"]["rigid_contact_max"],
                      solver_iterations=cfg["solver"]["mujoco_iterations"])
        print(f"Ready: {n} worlds, setup and reset checks {result['setup_check_s']:.2f} s", flush=True)
        actions = action_trace(cfg, n, device, args.controls)
        peak = torch.zeros((n, 4), device=device)
        snapshots = []
        windows = []
        finite = torch.ones(n, dtype=torch.bool, device=device)
        warmup, steps, repeats = 145, 20, 5
        if args.probe_steps:
            warmup, steps = 5, args.probe_steps
            actions = actions[:warmup + steps * repeats]
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for tick, action in enumerate(actions.unbind()):
            # Continue lifting only after measured release. Never write a
            # pose, contact force, bond state or outcome to the simulator.
            released = env.runtime.signal("detached")[:, 0] > 0
            action[:, 2] = torch.where(released, 0.75, action[:, 2])
            if args.controls:
                action[2, 4] = torch.where(released[2], -1.0, action[2, 4])
            obs, reward, *_ = env.step(action)
            finite &= torch.isfinite(obs["actor"]).all(1) & torch.isfinite(obs["critic"]).all(1)
            finite &= torch.isfinite(reward)
            signals = env.runtime.signals()
            peak = torch.maximum(peak, torch.stack((
                signals["attachment_load"][:, 0], signals["grasped"][:, 0],
                signals["tactile_pressure_Pa"].flatten(1).amax(1),
                signals["left_target_contact_force_N"].amax(1),
            ), dim=1))
            if not args.reference:
                flags |= signals["solver_overflow"][:, 0] != 0
            if args.controls or n == 1:
                snapshots.append(torch.cat([signals[k] for k in (
                    "tomato_pos", "hand_closure", "attachment_load", "grasped", "detached",
                    "harvest_distance", "support_ready", "left_target_contact_force_N",
                    "right_contact_force_N", "ik_failed"
                )] + [signals["tactile_pressure_Pa"].flatten(1).amax(1, keepdim=True)], dim=1))
            if tick + 1 == warmup:
                torch.cuda.synchronize(device)
                result["warmup_s"] = time.perf_counter() - start
                print(f"Warmup: {result['warmup_s']:.2f} s", flush=True)
                start = time.perf_counter()
            if warmup < tick + 1 <= warmup + steps * repeats and (tick + 1 - warmup) % steps == 0:
                torch.cuda.synchronize(device)
                windows.append(time.perf_counter() - start)
                start = time.perf_counter()
        torch.cuda.synchronize(device)
        if snapshots:
            np.save(args.output.with_suffix(".npy"), torch.stack(snapshots).cpu().numpy())
        # The action sequence reached every terminal through real contact or timeout.
        valid = (done & finite & ~flags & (terminal[:, 0] == 1) & (terminal[:, 1] == 0)
                 & (terminal[:, 2:5] == 1).all(1) & (terminal[:, 6] == 1)
                 & (terminal[:, 5] >= cfg["task"]["minimum_harvest_distance_m"])
                 & (peak[:, 0] >= 1) & (peak[:, 1] == 1) & (peak[:, 2] > 0))
        if args.probe_steps:
            valid = finite & ~flags & ~done & (peak[:, 0] > 0)
        if args.controls:
            valid[1] = done[1] & (terminal[1, :3] == 0).all() & (peak[1, 1] == 0)
            valid[2] = done[2] & (terminal[2, 0] == 0) & (terminal[2, 1:3] == 1).all()
            valid[2] &= (terminal[2, 6] == 1) & (peak[2, 1] == 1) & (peak[2, 0] >= 1)
            valid[3] = done[3] & (terminal[3, :3] == 0).all() & (terminal[3, 3:5] == 1).all()
            valid[3] &= (peak[3, 0] > 0) & (peak[3, 0] < 1)
            valid &= finite & ~flags & (peak[:, 2] > 0)
        result.update(
            passed=int(valid.sum()), failed_worlds=torch.where(~valid)[0].tolist(),
            overflow_worlds=torch.where(flags)[0].tolist(),
            complete_episode=not bool(args.probe_steps),
            terminal_fields=[*fields, "detached_count"], terminal=None if args.probe_steps else terminal.tolist(),
            peak_fields=["load", "grasped", "pressure_Pa", "left_target_N"], peak=peak.tolist(),
            terminal_steps=[(step, ids.tolist()) for step, ids in events],
            warmup_steps=warmup, steps_per_window=steps, window_s=windows,
            warp_pool_peak_bytes=wp.get_mempool_used_mem_high(wp.get_device(device)),
            torch_peak_bytes=torch.cuda.max_memory_allocated(device),
        )
        if not args.reference:
            result["max_constraint_rows"] = int(torch.maximum(max_rows, backend.batch.capacity[:, 1]).max())
        if not valid.all():
            raise AssertionError(f"Invalid or failed worlds: {result['failed_worlds'][:12]}")
        if not args.controls:
            rates = [n * steps / sec for sec in windows]
            timing = dict(policy_steps_per_s=statistics.median(rates), window_rates=rates,
                          median_batch_ms=1000 * statistics.median(windows) / steps)
            result["early_probe" if args.probe_steps else "episode_windows"] = timing
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--controls", action="store_true", help="Include miss, drop and no-pull controls")
    parser.add_argument("--reference", action="store_true", help="Single-world pre-batch checkout")
    parser.add_argument("--probe-steps", type=int, default=0, help="Five early capacity windows only")
    parser.add_argument("--randomized", action="store_true", help="Probe training randomization and partial reset")
    args = parser.parse_args()
    if not 0 <= args.probe_steps <= 20 or (args.probe_steps and args.controls):
        parser.error("Choose 1..20 steps per early window without negative controls")
    if args.randomized and (not args.probe_steps or args.reference):
        parser.error("Use --randomized with --probe-steps on the replicated backend")
    if args.controls and args.num_envs < 4:
        parser.error("Use at least four worlds for negative controls")
    if args.reference and args.num_envs != 1:
        parser.error("Use one environment for the legacy reference")
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(num_envs=args.num_envs, controls=args.controls, reference=args.reference,
                  randomized=args.randomized, probe_steps=args.probe_steps,
                  revision=os.environ.get("LITCHISIM_REVISION"))
    try:
        run(args, result)
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print({k: v for k, v in result.items() if k not in {"peak", "terminal", "terminal_steps"}})


if __name__ == "__main__":
    main()
