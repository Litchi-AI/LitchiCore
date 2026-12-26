"""Whole-episode throughput of contact-driven hand fixtures, including feedback."""

import argparse
import json
import time
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from litchisim.engine.backend.custom.device import cuda_device

CASES = {
    "plant": ("household.repot_a_houseplant", "offset", 0.0005),
    "lint": ("household.roll_lint_off_a_sleeve", "clearance", 0.0002),
    "punch": ("household.punch_a_filing_sheet", "depth", 1.01),
    "soap": ("household.refill_a_soap_bottle", "stroke", 1.01),
    "press": ("food.press_a_pot_of_coffee", "resistance", 1.01),
    "chime": ("household.play_a_chime_phrase", "clearance", 0.0002),
}


def build(case, n, device, nominal=False):
    name, field, bound = CASES[case]
    cfg = yaml.safe_load(Path("configs", name.split(".")[-1] + ".yaml").read_text())
    cfg["device"] = str(device)
    cfg["sim"].update(device=str(device), num_envs=n)
    setup = import_module(f"demos.{name}.scene").build(cfg)
    driver = setup.runtime_backend.gpu
    a = getattr(driver, field)
    if not all(x.device == device and len(x) == n for x in
               (driver.rigid.data.qpos, driver.stages.index, driver.state, a)):
        raise RuntimeError("incomplete or misplaced device state")
    low = float(a.numpy()[0])
    high = bound if field in ("clearance", "offset") else low * bound
    values = np.linspace(low, low if nominal else high, n, dtype=np.float32)
    a.assign(values)
    return setup, driver, {field: [float(values[0]), float(values[-1])]}


def ranges(rows):
    result = {}
    for key in sorted(set.intersection(*(set(row) for row in rows)) - {"success"}):
        values = np.array([row[key] for row in rows], dtype=float)
        result[key] = dict(min=float(values.min()), median=float(np.median(values)),
                           max=float(values.max()), argmin=int(values.argmin()), argmax=int(values.argmax()))
    return result


def run(args):
    dev = cuda_device(args.device)
    start = time.perf_counter()
    setup, g, variation = build(args.case, args.num_envs, dev, args.nominal)
    try:
        wp.synchronize_device(dev)
        build_s = time.perf_counter() - start
        total = int(setup.duration / setup.dt)
        window, remainder = divmod(total - 50, 5)
        warmup = 50 + remainder
        if window < 1:
            raise ValueError("episode too short")

        def advance(begin, count):
            wp.synchronize_device(dev)
            t0 = time.perf_counter()
            for tick in range(begin, begin + count):
                setup.step(tick * setup.dt, {})
            wp.synchronize_device(dev)
            return time.perf_counter() - t0

        with patch.object(wp.array, "numpy", side_effect=AssertionError("step readback")):
            warm_s = advance(0, warmup)
            times = []
            for i in range(5):
                times.append(advance(warmup + i * window, window))
                print("window", i + 1, times[-1], flush=True)
        peak = wp.get_mempool_used_mem_high(dev) if wp.is_mempool_enabled(dev) else None
        if g.rigid.steps != total * round(setup.dt / g.rigid.dt):
            raise RuntimeError("incomplete integrated trajectory")
        validation = time.perf_counter()
        visible = setup.verify()
        failed = list(g.failures)
        report = dict(
            case=args.case, device=dev.name, num_envs=args.num_envs, variation=variation,
            build_s=build_s, dt=setup.dt, steps=total, substeps=g.rigid.steps // total,
            warmup=warmup, warmup_s=warm_s, window=window, windows_s=times,
            peak_warp_pool_bytes=peak, verification=visible, world_range=ranges(g.results),
            iteration_limit_worlds=g.iteration_limits, failure_count=len(failed), failed_ids=failed, examples=[g.failures[i] for i in failed[:3]],
            verification_s=time.perf_counter() - validation,
        )
        if not failed and visible["success"]:
            rates = args.num_envs * window / np.array(times)
            report.update(median_env_steps_s=float(np.median(rates)),
                          aggregate_env_steps_s=args.num_envs * window * 5 / sum(times),
                          median_batch_ms=1000 * float(np.median(times)) / window)
        print(args.case, args.num_envs, len(failed), report.get("median_env_steps_s"))
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False, default=float) + "\n")
        if "median_env_steps_s" not in report:
            raise RuntimeError("fixture validation failed, suppressing throughput")
    finally:
        setup.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-envs", type=int, required=True)
    p.add_argument("--nominal", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
