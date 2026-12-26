"""Time complete paper lifts, including the measured-edge hand replanning."""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from demos.household.pick_up_a_sheet_of_paper.scene import build
from litchisim.engine.backend.custom.device import cuda_device


def run(args):
    n = args.num_envs
    if n < 1:
        raise ValueError("positive number of paper worlds required")
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    folder = out.parent / (out.stem + "-record")
    dev = cuda_device(args.device)
    cfg = yaml.safe_load(Path("configs/pick_up_a_sheet_of_paper.yaml").read_text())
    offsets = np.linspace(0.0, 0.0 if args.nominal else -0.0005, n, dtype=np.float32)
    cfg["sim"].update(num_envs=n, sheet_offsets_m=offsets, out=str(folder), device=str(dev))
    start = time.perf_counter()
    scene = build(cfg)
    try:
        shot = scene.runtime_backend
        stride = shot.sim.count
        q = shot.sim.state[0].particle_q
        assert q.device == dev and len(q) == n * stride and shot.planner.worlds == n
        initial = q.numpy().reshape(n, stride, 3)
        np.testing.assert_allclose(initial[:, 0, 1] - initial[0, 0, 1], offsets, atol=5.e-8, rtol=0.)
        wp.synchronize_device(dev)
        build_s = time.perf_counter() - start
        total = int(scene.duration / scene.dt)
        window, remainder = divmod(total - 4, 5)
        warmup = 4 + remainder

        def advance(count):
            wp.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(count):
                scene.step(shot.frame * scene.dt, {})
            wp.synchronize_device(dev)
            elapsed = time.perf_counter() - t0
            print(n, shot.frame, elapsed, flush=True)
            return elapsed

        with patch.object(wp.array, "numpy", side_effect=AssertionError("paper step host read")):
            warm_s = advance(warmup)
            times = [advance(window) for _ in range(5)]
        peak = wp.get_mempool_used_mem_high(dev)
        assert shot.frame == total == shot.frames - 1
        assert shot.sim.step_count.numpy()[0] == total * shot.spec.substeps
        heights = shot.final_heights()
        failed = np.flatnonzero(heights < .02)
        t0 = time.perf_counter()
        try:
            scene.verify()
        except AssertionError:
            if not len(failed):
                raise
        look = shot.planner.look.numpy()
        if not np.isfinite(look).all() or shot.planner.failed.numpy().any():
            raise RuntimeError("invalid paper measurements or IK failure")
        limits = {}
        for field, series in (("lowest", heights), ("edge_y", look[:, 0]), ("z", look[:, 1])):
            limits[field] = dict(min=float(series.min()), median=float(np.median(series)), max=float(series.max()),
                                 argmin=int(series.argmin()), argmax=int(series.argmax()))
        data = dict(
            case="paper", device=dev.name, num_envs=n, dt=scene.dt, steps=total, substeps=shot.spec.substeps,
            full_episode=True, world_range=limits, warmup=warmup, warmup_s=warm_s, window=window, windows_s=times,
            peak_warp_pool_bytes=peak, build_s=build_s, verification_s=time.perf_counter()-t0,
            variation={"initial_y_m": [float(offsets[0]), float(offsets[-1])]}, failure_count=len(failed),
            failed_ids=failed.tolist(), lowest_end_m=heights.tolist(), look_yz_m=look.tolist(),
            contacts=shot.sim.contacts.soft_contact_max, step_array_reads=0,
            peak_contacts=int(shot.sim.peak_contacts.numpy()[0]) if n > 1 else None,
            pair_count=len(shot.sim.contacts.soft_contact_tids),
        )
        if not len(failed):
            data.update(median_env_steps_s=n * window / float(np.median(times)),
                        median_batch_ms=1000.0 * float(np.median(times)) / window)
        out.write_text(json.dumps(data, indent=2, allow_nan=False))
        print(n, len(failed), limits, data.get("median_env_steps_s"))
        if len(failed):
            raise RuntimeError("paper lift verification failed")
    finally:
        scene.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nominal", action="store_true")
    run(parser.parse_args())
