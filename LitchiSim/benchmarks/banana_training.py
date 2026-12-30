"""CUDA regression and complete policy-episode timing for upright peeling.

Run from the checkout root with --check for mixed actions and masked replay.
The timing mode always integrates the whole horizon, even after a terminal
flag. It records first terminal outcomes separately from the final state.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
import warp as wp

from benchmarks.banana_upright import require, span
from benchmarks.check_hand_fixtures import device_only
from demos.food.banana.training import TrainingBatch


def grade_first(batch):
    """Offline geometry and the existing upright grade on a completed row."""
    scene = batch.scene
    robot = scene.robot
    scene.time = float(robot.tick.numpy()[0]) * robot.rigid.dt
    require(abs(scene.time - batch.dt * batch.horizon) < 1.0e-5, "incomplete workcell")
    result = scene.verify_world()
    # This is a final snapshot, with no recording of the first break time.
    for key in ("neck_first_cross_break_s", "body_first_long_break_s", "neck_arc_before_body_fraction"):
        result.pop(key, None)
    return robot.verify(result, scene.time, next(robot.readings()))


def measure(batch, result, boundary=None):
    n, dev = batch.num_envs, batch.device
    scene = batch.scene
    robot = scene.robot
    d = robot.rigid.data
    actions = batch.nominal_actions()
    actions[:, 1] = torch.linspace(0.0, 0.1 / 32, n, device=dev)
    batch.reset()
    torch.cuda.synchronize(dev)
    start = time.perf_counter()
    for _ in range(2):
        batch.step(actions)
        batch.observe()
    torch.cuda.synchronize(dev)
    result["warmup_s"] = time.perf_counter() - start
    result["warmup_steps"] = 2
    batch.reset()
    returns = torch.zeros(n, device=dev)
    first = torch.zeros(n, device=dev, dtype=torch.int32)
    won = torch.zeros(n, device=dev, dtype=torch.bool)
    finite = torch.ones_like(won)
    window = 10
    durations = []
    result.update(windows_s=durations, window=window, shoulder_torque_nm=[0.0, 0.1 if n > 1 else 0.0])
    for start_step in range(0, batch.horizon, window):
        torch.cuda.synchronize(dev)
        start = time.perf_counter()
        for step in range(start_step + 1, start_step + window + 1):
            reward, success, failure = batch.step(actions)
            obs = batch.observe()
            returns += reward
            won |= (first == 0) & success
            first.masked_fill_((first == 0) & (success | failure), step)
            finite &= torch.isfinite(obs).all(dim=1) & torch.isfinite(reward) & ~(success & failure)
        torch.cuda.synchronize(dev)
        durations.append(time.perf_counter() - start)
        print("window", step, round(durations[-1], 4), "s", int(success.sum()), "peels",
              int(failure.sum()), "failures", flush=True)
        if boundary is not None:
            boundary(result, step)
    require(bool(finite.all()), "invalid policy reading")
    robot.rigid.validate()
    require(not scene.solver.worlds.error.numpy().any(), "invalid shell")
    require(not robot.invalid.numpy().any() and not scene.batch.invalid.numpy().any(), "invalid action")
    ticks = robot.tick.numpy()
    require(np.all(ticks == round(batch.dt * batch.horizon / robot.rigid.dt)), "incomplete episode")
    q = d.qpos.numpy()
    if n > 1:
        require(np.ptp(q[:, 29]) > 0, "residual torque did not move the joint")
    last = obs.cpu().numpy()
    success, failure = success.cpu().numpy(), failure.cpu().numpy()
    won, first = won.cpu().numpy(), first.cpu().numpy()
    stats = robot.stats.numpy()
    fields = dict(
        broken_edges=last[:, 32] * 32, longitudinal_mm=last[:, 33] * 100,
        detached_fraction=last[:, 34], lifted_fraction=last[:, 35],
        distal_loss=last[:, 36], pull_mm=last[:, 37] * 100,
        alignment=last[:, 38], stretch=last[:, 39], active_corners=last[:, 18:20].sum(1) * 16,
        joint_29_rad=q[:, 29], max_drift_mm=stats[:, 3] * 1000, peak_resultant_n=stats[:, 7],
        episode_return=returns.cpu().numpy(),
    )
    result.update(
        completed=n, steps=batch.horizon, motor_ticks=int(ticks[0]),
        env_steps_s=span(n * window / np.array(durations)),
        batch_ms=span(np.array(durations) * 1000 / window),
        total_s=sum(durations), first_success=int(won.sum()),
        first_failure_ids=np.flatnonzero(~won & (first != 0)).tolist(),
        timed_out_ids=np.flatnonzero(first == 0).tolist(), first_terminal_step=span(first),
        final_success=int(success.sum()), final_failure=int(failure.sum()),
        final_unsuccessful_ids=np.flatnonzero(~success).tolist(),
        ranges={key: span(values) for key, values in fields.items()},
        extremal_worlds={key: [int(np.argmin(v)), int(np.argmax(v))] for key, v in fields.items()},
        iteration_flags=int(np.count_nonzero(d.overflow.numpy() & robot.rigid.iteration_flags)),
    )
    result["grade_world_zero"] = grade_first(batch)
    require(result["grade_world_zero"]["complete"], "incomplete offline grade")
    require(bool(won[0]), "nominal policy missed")
    # Reset alternating worlds after a complete solve. Clocks, observations
    # and damage in untouched worlds must survive bit for bit.
    mask = torch.arange(n, device=dev) % 2 == 0
    before = batch.observe()
    damage = wp.to_torch(scene.solver.worlds.damage)
    saved = damage.clone()
    batch.reset(mask)
    require(torch.equal(before[~mask], batch.observe()[~mask]), "reset changed live observations")
    require(torch.equal(saved[~mask], damage[~mask]) and not bool(damage[mask].any()),
            "reset changed unrelated damage or retained a crack")
    np.testing.assert_array_equal(robot.tick.numpy(), np.where(np.arange(n) % 2 == 0, 0, ticks))
    result["selective_reset"] = True


def check(batch, result):
    """Match unperturbed grasps to miss, slip, release and a stopped approach."""
    scene = batch.scene
    robot, rows = scene.robot, scene.solver.worlds
    d = robot.rigid.data
    dev = batch.device
    actions = batch.nominal_actions()
    actions[1, 2] = 1.0
    actions[4, 0] = -1.0
    actions[5, 1] = 1.0
    actions[6, 3] = 1.0
    mask = torch.arange(8, device=dev) % 2 == 0
    transfers = {}

    def sample(name, fn):
        wp.timing_begin(wp.TIMING_MEMCPY)
        with ExitStack() as guards:
            guards.enter_context(device_only())
            guards.enter_context(patch.object(wp.array, "assign", side_effect=AssertionError("upload")))
            for key in ("cpu", "numpy", "item", "tolist"):
                guards.enter_context(patch.object(torch.Tensor, key, side_effect=AssertionError(key)))
            out = fn()
        transfers[name] = dict(Counter(item.name for item in wp.timing_end()))
        require(not any("HtoD" in k or "DtoH" in k for k in transfers[name]), f"host copy at {name}")
        return out

    def step():
        reward, success, failure = batch.step(actions)
        return batch.observe(), reward, success, failure

    def state():
        return [a.numpy().copy() for a in (
            d.qpos, d.qvel, d.qacc_warmstart, d.xfrc_applied, robot.tick, robot.cursor,
            rows.tool, rows.q, rows.damage, rows.history, rows.interface_damage,
            rows.captured, rows.grip_count, rows.grip_lambda, scene.batch.slip, robot.reaction,
        )]

    sample("reset_all", batch.reset)
    initial = state()
    start = batch.observe()
    for op in (lambda: batch.step(actions[:1]), lambda: batch.reset(mask.int())):
        try:
            op()
        except ValueError:
            pass
        else:
            raise AssertionError("accepted incompatible policy input")
    first = sample("first", step)
    for tensor, dtype, shape in zip(first, (torch.float32, torch.float32, torch.bool, torch.bool),
                                    ((8, batch.obs_dim), (8,), (8,), (8,)), strict=True):
        require(tensor.device == dev and tensor.dtype == dtype and tensor.shape == shape, "bad API")
    sample("steady", step)
    q_early = d.qpos.numpy().copy()
    shell_early = rows.q.numpy().copy()
    for _ in range(22):
        step()
    acquired = rows.grip_count.numpy().copy()
    require(np.all(acquired[[0, 2, 3, 7]] > 0), "missing real grip")
    require(not acquired[[1, 4]].any(), "miss or stationary arm acquired a grip")
    require(abs(q_early[5, 29] - q_early[0, 29]) > 1.0e-4, "lateral action ignored")
    require(abs(q_early[6, 35] - q_early[0, 35]) > 1.0e-4, "wrist action ignored")
    require(robot.cursor.numpy()[4] == 0 and robot.tick.numpy()[4] > 0, "paused physics")
    wrench = d.xfrc_applied.numpy()[:, :, :3]
    require(np.linalg.norm(wrench[0, robot.fruit_id]) > 1.0e-5, "no reaction on fruit")
    imbalance = float(np.abs(wrench.sum(1)).max())
    require(imbalance < 2.0e-6, "unbalanced grip reaction")
    actions[2, 4:] = -0.98  # 0.05 N on each pad
    for _ in range(4):
        step()
    q = d.qpos.numpy()
    low_delta = float(np.abs(q[2, :58] - q[0, :58]).max())
    control_delta = float(np.abs(q[7, :58] - q[0, :58]).max())
    require(low_delta > max(2.0 * control_delta, 1.0e-6), "no feedback to the motors")
    actions[3, 4:] = -1.0
    actions[7, 4] = -1.0
    step()
    require(batch.observe()[7, 18] == 0 and batch.observe()[7, 19] > 0, "thumb release affected index")
    actions[7, 5] = -1.0
    for _ in range(29, batch.horizon):
        obs, reward, success, failure = step()
    require(bool(success[0] & ~failure[0]), "nominal control failed")
    require(bool(failure[1:4].all() & ~success[1:5].any()), "failed controls received a peel")
    require(not rows.damage.numpy()[[1, 4]].any(), "unloaded shell tore")
    require(not rows.grip_lambda.numpy()[3].any(), "release retained friction")
    slip = np.linalg.norm(scene.batch.slip.numpy(), axis=-1).max(axis=1)
    escaped = (rows.captured.numpy() == 2).sum(axis=1)
    require(escaped[2] > 0 and slip[2] > 1.0e-4, "weak force did not slip")
    require(not rows.error.numpy().any(), "nonfinite shell")
    result.update(
        acquired=acquired.tolist(), peak_anchor_slip_m=slip.tolist(), escaped=escaped.tolist(),
        final_success=success.tolist(), final_failure=failure.tolist(),
        final_broken_edges=(32 * obs[:, 32]).tolist(), final_reach_mm=(100 * obs[:, 33]).tolist(),
        low_preload_motor_delta_rad=low_delta, matched_motor_delta_rad=control_delta,
        max_force_imbalance_n=imbalance, grade_world_zero=grade_first(batch),
    )

    graph, motor = scene.solver._graph, robot.rigid.graph
    before = state()
    sample("selective", lambda: batch.reset(mask))
    selected = mask.cpu().numpy()
    for expected, original, actual in zip(initial, before, state(), strict=True):
        np.testing.assert_array_equal(actual[selected], expected[selected])
        np.testing.assert_array_equal(actual[~selected], original[~selected])
    require(torch.equal(batch.observe()[mask], start[mask]), "reset returned stale observations")
    require(torch.equal(batch.observe()[~mask], obs[~mask]), "live observations changed")
    actions[2, 4:] = 1.0
    replay = sample("after_reset", step)
    step()
    require(graph is scene.solver._graph and motor is robot.rigid.graph, "rebuilt solver graphs")
    require(torch.allclose(first[1][mask], replay[1][mask], atol=1.0e-4, rtol=0), "stale potential")
    q_error = float(np.abs(d.qpos.numpy()[selected] - q_early[selected]).max())
    shell_error = float(np.abs(rows.q.numpy()[selected] - shell_early[selected]).max())
    require(q_error < 1.0e-4 and shell_error < 2.0e-6, "reset changed early trajectory")
    np.testing.assert_array_equal(robot.tick.numpy(), np.where(selected, 2, batch.horizon + 2) * 24)
    result.update(reset_q_error=q_error, reset_shell_error_m=shell_error, transfers=transfers)


def run(args, result, boundary=None):
    start = time.perf_counter()
    batch = TrainingBatch(args.num_envs, args.device)
    try:
        dev = batch.device
        robot = batch.scene.robot
        shell = batch.scene.solver
        torch.cuda.synchronize(dev)
        result.update(
            num_envs=batch.num_envs, device=torch.cuda.get_device_name(dev), warp=wp.__version__,
            torch=torch.__version__, build_s=time.perf_counter() - start,
            motor_dt=robot.rigid.dt, shell_dt=shell.dt, shell_substeps=shell.substeps,
            iterations=shell.iterations, corners=len(shell.q), dt=batch.dt, horizon=batch.horizon,
        )
        print("built", result, flush=True)
        if args.check:
            check(batch, result)
        else:
            measure(batch, result, boundary)
    finally:
        result.update(peak_warp_pool_bytes=wp.get_mempool_used_mem_high(str(batch.device)),
                      peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(batch.device),
                      peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(batch.device))
        batch.close()


def main(boundary=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check and args.num_envs != 8:
        parser.error("--check uses eight workcells")
    result = {}
    try:
        if args.check:
            # Keep one shared stream active from setup through first
            # capture. Re-wrapping it during reset can lose registration.
            wp.init()
            stream = torch.cuda.Stream(device=args.device)
            with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
                run(args, result, boundary)
        else:
            run(args, result, boundary)
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        args.output.write_text(json.dumps(result, default=float, indent=2, allow_nan=False) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
