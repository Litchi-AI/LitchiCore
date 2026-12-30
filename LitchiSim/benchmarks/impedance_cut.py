"""Benchmark the complete Newton VBD slicing scene, including its impedance drive."""

import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from benchmarks.hand_fixtures import ranges
from demos.food.meat_cutting.scene import build
from litchisim.engine.backend.custom.device import cuda_device


def run(args):
    n = args.num_envs
    dev = cuda_device(args.device)
    cfg = yaml.safe_load(Path("configs/meat_cutting.yaml").read_text())
    cfg["sim"].update(device=str(dev), num_envs=n)
    start = time.perf_counter()
    setup = build(cfg)
    try:
        w = setup.runtime_backend
        if w.model.particle_count != n * len(w.mesh.points) or w.state.particle_q.device != dev:
            raise RuntimeError("wrong device or world count")
        if args.controls:
            if n < 2:
                raise ValueError("mixed controls require at least two worlds")
            enabled = np.ones(n, np.int32)
            enabled[1::2] = 0
            w.enabled.assign(enabled)
        w.toughness.assign(np.linspace(1.0, 1.01, n, dtype=np.float32))
        wp.synchronize_device(dev)
        duration = time.perf_counter() - start
        print("built", n, duration, wp.get_mempool_used_mem_high(dev), flush=True)
        total = round(setup.duration / setup.dt)
        width, remainder = divmod(total - 50, 5)
        warm = 50 + remainder

        def advance(ticks):
            wp.synchronize_device(dev)
            start = time.perf_counter()
            for _ in range(ticks):
                setup.step(w.time, {})
            wp.synchronize_device(dev)
            return time.perf_counter() - start

        with patch.object(wp.array, "numpy", side_effect=AssertionError("step readback")):
            warm_s = advance(warm)
            windows = []
            for j in range(5):
                windows.append(advance(width))
                print("window", j+1, windows[-1], flush=True)
        if w.steps != total or np.any(w.frame.numpy() != total):
            raise RuntimeError("incomplete scene")
        peak = wp.get_mempool_used_mem_high(dev)
        started = time.perf_counter()
        error = ""
        try:
            setup.verify()
        except RuntimeError as exc:
            error = str(exc)
        failures = list(w.failures)
        values = [{k: v for k, v in row.items() if np.isscalar(v)} for row in w.results]
        result = dict(
            case="meat", num_envs=n, device=dev.name, build_s=duration,
            variation={"mixed": args.controls, "fracture_energy_scale": [1.0, 1.01 if n > 1 else 1.0]}, steps=total, dt=setup.dt, substeps=cfg["sim"]["substeps"],
            warmup=warm, warmup_s=warm_s, window=width, windows_s=windows, peak_warp_pool_bytes=peak,
            verification=w.results[0] if values else {}, world_range=ranges(values) if values else {},
            failure_count=len(failures) if values else n, failed_ids=failures, error=error,
            verification_s=time.perf_counter()-started,
        )
        if not error and len(values) == n:
            if args.controls:
                cuts = [x["severed_bonds"] for x in w.results]
                if cuts != [w.mesh.section_size if v else 0 for v in enabled]:
                    raise AssertionError("cut and intact worlds influenced each other")
                result["severed"] = cuts
                graph = w.graph
                w.reset()
                if np.any(w.cut_time.numpy() >= 0) or w.frame.numpy().any():
                    raise AssertionError("reset retained bond history")
                np.testing.assert_array_equal(w.state.particle_q.numpy(), w.model.particle_q.numpy())
                np.testing.assert_array_equal(w.model.spring_stiffness.numpy(), w.initial_stiffness.numpy())
                advance(total)
                setup.verify()
                if w.graph is not graph or [x["severed_bonds"] for x in w.results] != cuts:
                    raise AssertionError("inconsistent graph replay")
                result["replayed_controls"] = True
            result.update(median_env_steps_s=float(n*width/np.median(windows)),
                          aggregate_env_steps_s=float(n*width*5/sum(windows)),
                          median_batch_ms=float(1000*np.median(windows)/width))
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False, default=float) + "\n")
        print("meat", n, result["failure_count"], result.get("median_env_steps_s"))
        if error or len(values) != n:
            raise RuntimeError(error or "incomplete measurement")
    finally:
        setup.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--controls", action="store_true")
    run(parser.parse_args())
