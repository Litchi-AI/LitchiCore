"""Exercise the default nail scenes, including selective reset, effort clipping and live contacts."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import warp as wp
import yaml

from benchmarks.nail_oracle import check_bore


def build(args):
    n = args.num_envs
    if args.task == "hammer":
        from demos.industrial.hammer_nail.scene import HammerTask

        path = Path(__file__).resolve().parents[1] / "configs/hammer_nail.yaml"
        cfg = yaml.safe_load(path.read_text())
        cfg["sim"].update(num_envs=n, device=args.device)
        task = HammerTask(cfg, config_path=path)
        batch = task.batch
        batch.law.set_boards(480.0, 28000.0*np.linspace(1., 1.02, n))
        batch.reset()
        return batch, batch.law.state.ticks, None

    if args.task in ("drive", "both"):
        from demos.industrial.drive_nail.simulate import evaluate, make_batch
        control = "hover"
    else:
        from demos.industrial.pull_nail.simulate import evaluate, make_batch
        control = "miss"
    if args.negative:
        modes = np.where(np.arange(n) % 2 == 1, control, args.task)
    else:
        modes = args.task
    batch = make_batch(mode=modes, num_envs=n, device=args.device, record=args.episode,
                       strength=1. if args.episode else np.linspace(1., 1.02, n))
    return batch, batch.drive.index, evaluate


def episode(args, batch, evaluate):
    r = batch.rigid
    wp.synchronize_device(r.device)
    then = time.perf_counter()
    batch.step(batch.length)
    wp.synchronize_device(r.device)
    elapsed = time.perf_counter() - then
    result = batch.results()
    reports = [evaluate(data) for data in result]
    failures = []
    for i, report in enumerate(reports):
        if args.task in ("drive", "both"):
            from demos.industrial.drive_nail.simulate import TURN
            row = result[i]
            a = row["trace"][:round(TURN*int(row["hz"]))]
            drive = report["drive"]
            drive["peak_overlap_mm"] = float(a[:, 24].max())
            drive["peak_drift_mm"] = float(a[:, 23].max())
            drive["grip_fraction"] = float((a[a[:, 0] > .2, 1:3] > .05).all(axis=1).mean())
        expected = not (i % 2 and args.negative)
        valid = report["success"] == expected
        if not expected:
            if args.task == "drive":
                valid &= not drive["impacts"] and abs(drive["net_advance_mm"]) < .10
            else:
                valid &= report["both_claws_loaded_s"] == 0 and report["exit_s"] is None
        if not valid:
            failures.append(i)
    return dict(scope="complete FR3 episode", seconds=elapsed, steps=batch.length, results=reports,
                negative_controls=args.negative, failed_worlds=failures, passed=len(reports)-len(failures))


def reset_check(batch, ticks):
    """Inject a bounded command into one lane and restart it independently."""
    r = batch.rigid
    n = r.num_envs
    policy = batch.policy
    before = r.data.qpos.numpy().copy()
    active = np.arange(n) == 0
    mask = wp.array(active, dtype=bool, device=r.device)
    policy.enabled.assign(active)
    policy.command.fill_(1000.)
    batch.step(1)
    batch.validate()
    limits = policy.limits.numpy()
    np.testing.assert_allclose(r.data.qfrc_applied.numpy()[0, :len(limits)], limits)
    batch.step(9)
    q = r.data.qpos.numpy().copy()
    v = r.data.qvel.numpy().copy()
    if n > 1:
        assert not np.allclose(q[0, :7], q[1, :7])
    # The guard must latch a transient solver overflow until reset
    # without clearing diagnostics from any neighbor.
    batch.validate()
    flags = r.data.overflow.numpy().copy()
    assert flags.shape == (n,)
    r.data.overflow[:1].fill_(int(r.solver.import_mujoco()[1].OverflowType.EPA_HORIZON))
    r.check_step()
    r.data.overflow[:1].zero_()
    r.check_step()
    np.testing.assert_array_equal(r.invalid.numpy(), active.astype(np.int32))
    batch.reset(mask)
    np.testing.assert_array_equal(r.invalid.numpy(), 0)
    np.testing.assert_array_equal(r.data.overflow.numpy()[:1], 0)
    np.testing.assert_array_equal(r.data.overflow.numpy()[1:], flags[1:])
    np.testing.assert_array_equal(ticks.numpy(), np.where(active, 0, 10))
    np.testing.assert_array_equal(r.data.qpos.numpy()[0], before[0])
    np.testing.assert_array_equal(r.data.qpos.numpy()[1:], q[1:])
    np.testing.assert_array_equal(r.data.qvel.numpy()[1:], v[1:])
    if hasattr(batch, "bore"):
        assert not batch.capture.trace[:1].numpy().any()
        assert not batch.bore.reaction[:1].numpy().any()
    assert not policy.enabled.numpy().any()
    batch.step(1)
    np.testing.assert_array_equal(ticks.numpy(), np.where(active, 1, 11))
    if hasattr(batch, "bore"):
        assert np.isfinite(batch.bore.memory.numpy()).all()
    batch.reset()
    np.testing.assert_array_equal(r.data.qpos.numpy(), before)
    assert not ticks.numpy().any()


def check(args, batch, ticks):
    r = batch.rigid
    reset_check(batch, ticks)
    wp.synchronize_device(r.device)
    t0 = time.perf_counter()
    batch.step(args.warmup)
    wp.synchronize_device(r.device)
    warmup = time.perf_counter() - t0
    windows = []
    for _ in range(5):
        wp.synchronize_device(r.device)
        start = time.perf_counter()
        batch.step(args.steps)
        wp.synchronize_device(r.device)
        windows.append(time.perf_counter() - start)
    batch.validate()
    assert np.all(ticks.numpy() == args.warmup + 5*args.steps)
    if hasattr(batch, "bore"):
        local = batch.bore.local.numpy()
        reaction = batch.bore.reaction.numpy()
        np.testing.assert_allclose(reaction[:, 1], -local[:, 2]*batch.bore.gradient.numpy(), atol=1.e-4)
        assert (reaction[:, 0] <= reaction[:, 1]*batch.bore.compression + 1.e-5).all()
        assert (reaction[:, 0] >= -reaction[:, 1] - 1.e-5).all()
    rates = r.num_envs * args.steps / np.array(windows)
    return dict(scope="native whole model steps before tool use", warmup_s=warmup,
                warmup_steps=args.warmup, steps_per_window=args.steps, dt_s=r.dt, windows_s=windows,
                env_steps_s=float(np.median(rates)), p10=float(np.percentile(rates, 10)),
                p90=float(np.percentile(rates, 90)), latency_ms=float(np.median(windows)*1000/args.steps))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=("hammer", "pull", "drive", "both"), required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=2)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=64)
    ap.add_argument("--episode", action="store_true", help="score complete drive, pull or continuous drive-and-pull recordings")
    ap.add_argument("--negative", action="store_true", help="alternate positive and missed controls")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if min(args.num_envs, args.steps, args.warmup) < 1:
        ap.error("all counts must be positive")
    if args.negative and (not args.episode or args.num_envs < 2):
        ap.error("negative controls require --episode and at least two worlds")
    if args.negative and args.task == "both":
        ap.error("check negative controls on the individual drive and pull tasks")
    if args.episode and args.task == "hammer":
        ap.error("use check_nail.py --demo for a full hammer episode")
    start = time.perf_counter()
    batch, ticks, evaluate = build(args)
    r = batch.rigid
    wp.synchronize_device(r.device)
    setup = time.perf_counter()-start
    print("Built", args.task, args.num_envs, setup, flush=True)
    data = episode(args, batch, evaluate) if args.episode else check(args, batch, ticks)
    if hasattr(batch, "bore"):
        data["max_reference_error"] = check_bore(r.device)
    data.update(task=args.task, worlds=args.num_envs, device=r.device.name, setup_s=setup,
                peak_warp_MiB=wp.get_mempool_used_mem_high(r.device)/2**20)
    result = json.dumps(data, indent=2, allow_nan=False)
    print(result)
    if args.output:
        args.output.write_text(result + "\n")
    if data.get("failed_worlds"):
        raise AssertionError(f"failed worlds {data['failed_worlds']}")


if __name__ == "__main__":
    main()
