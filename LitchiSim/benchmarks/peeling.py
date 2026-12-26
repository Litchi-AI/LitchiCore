"""Measure complete peeling episodes or an explicitly bounded capacity probe."""

import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from benchmarks.hand_fixtures import ranges
from demos.food.banana.scene import build
from litchisim.engine.backend.custom.device import cuda_device


def run(args):
    n = args.num_envs
    dev = cuda_device(args.device)
    workers = args.verification_workers
    if workers is None:
        workers = min(6, os.cpu_count() or 1) if n >= 4096 else 1
    if workers <= 0:
        raise ValueError("verification worker count must be positive")
    if args.controls and (n != 2 or args.probe_steps):
        raise ValueError("use exactly two complete worlds for the control")
    cfg = yaml.safe_load(Path("configs/banana.yaml").read_text())
    cfg["sim"].update(device=str(dev), num_envs=n)
    start = time.perf_counter()
    setup = build(cfg)
    try:
        scene = setup.step.__self__
        solver, batch = scene.solver, scene.batch
        rows = solver.worlds
        batch.surface_workers = min(workers, n)
        for field in rows.fields:
            a = getattr(rows, field)
            if a.device != dev or a.shape[0] != n:
                raise RuntimeError(f"misplaced world state in {field}")
        if args.controls:
            batch.enabled.assign(np.array([1, 0], np.int32))
        high = 1.0 if args.nominal or n == 1 or args.controls else 1.002
        preload = np.linspace(1., high, n, dtype=np.float32)
        initial = rows.preload.numpy()
        initial[:, :2] *= preload[:, None]
        rows.preload.assign(initial)
        wp.synchronize_device(dev)
        built = time.perf_counter() - start
        full_steps = round(setup.duration / setup.dt)
        probe = args.probe_steps
        if probe and not 3 <= probe < full_steps:
            raise ValueError("probes must be between 3 steps and one incomplete episode")
        count = probe or full_steps
        windows = 1 if probe else 5
        warm = 2 if probe else 50 + (count - 50) % windows
        width = (count - warm) // windows
        print("built", n, built, rows.state_bytes, wp.get_mempool_used_mem_high(dev), flush=True)

        def advance(steps):
            wp.synchronize_device(dev)
            start = time.perf_counter()
            for _ in range(steps):
                setup.step(scene.time, {})
            wp.synchronize_device(dev)
            return time.perf_counter() - start

        with patch.object(wp.array, "numpy", side_effect=AssertionError("step readback")), \
                patch.object(wp.array, "assign", side_effect=AssertionError("step upload")):
            warm_s = advance(warm)
            durations = []
            print("warmup", warm_s, flush=True)
            for j in range(windows):
                durations.append(advance(width))
                print("window", j + 1, durations[-1], flush=True)
        if scene.physical_steps != count or rows.error.numpy().any():
            raise RuntimeError("incomplete or invalid shell advance")
        result = dict(
            case="banana", num_envs=n, device=dev.name, steps=count, full_steps=full_steps,
            full_episode=not probe, dt=setup.dt, substeps=solver.substeps, iterations=solver.iterations,
            build_s=built, warmup=warm, warmup_s=warm_s, windows_s=durations, window=width,
            variation=dict(mixed=args.controls, preload_scale=[1., high]),
            corners=len(solver.q), bytes_per_world=rows.state_bytes,
            peak_warp_pool_bytes=wp.get_mempool_used_mem_high(dev),
        )
        if probe:
            result["probe_env_steps_s"] = n * width / durations[0]
            return result
        start = time.perf_counter()
        error = ""
        try:
            setup.verify()
        except RuntimeError as exc:
            error = str(exc)
        result.update(verification_s=time.perf_counter()-start, error=error,
                      verification_workers=batch.surface_workers,
                      failure_count=len(batch.failures), failed_ids=list(batch.failures),
                      examples=list(batch.failures.values())[:2], verification=batch.results[0])
        if len(batch.results) != n:
            raise RuntimeError("missing per-world measurements")
        if args.controls:
            if list(batch.failures) != [1] or np.any(rows.grip_count.numpy()[1, :2]):
                raise RuntimeError("the disabled grasp must fail in world 1 only")
            graph = solver._graph
            scene.reset()
            if rows.damage.numpy().any() or rows.grip_count.numpy().any() or (batch.first.numpy() >= 0).any():
                raise RuntimeError("reset retained a contact or damage history")
            np.testing.assert_array_equal(rows.q.numpy(), np.broadcast_to(solver.rest.numpy(),
                                                                        (*rows.q.shape, 3)))
            advance(count)
            try:
                setup.verify()
            except RuntimeError:
                pass
            if solver._graph is not graph or list(batch.failures) != [1]:
                raise RuntimeError("reset did not reproduce the isolated failure")
            result["replayed_controls"] = True
        elif not batch.failures and not error:
            scalars = [{k: v for k, v in r.items() if isinstance(v, (int, float, np.number))}
                       for r in batch.results]
            result.update(
                median_env_steps_s=float(n * width / np.median(durations)),
                median_batch_ms=float(1000 * np.median(durations) / width),
                aggregate_env_steps_s=n * width * windows / sum(durations),
                world_range=ranges(scalars),
            )
        return result
    finally:
        setup.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--num-envs", type=int, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--nominal", action="store_true")
    cli.add_argument("--controls", action="store_true")
    cli.add_argument("--verification-workers", type=int,
                     help="CPU processes for post-run mesh measurements only")
    cli.add_argument("--probe-steps", type=int, default=0)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    report = run(args)
    args.output.write_text(json.dumps(report, indent=2, default=float, allow_nan=False) + "\n")
    print(args.num_envs, report.get("failure_count"), report.get("median_env_steps_s"))
    if report.get("error") and not args.controls:
        raise RuntimeError(report["error"])
