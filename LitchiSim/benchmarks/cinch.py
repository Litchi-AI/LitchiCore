"""Compare cinch rollouts with an independent wrist friction per simulated world."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import warp as wp
import yaml

from benchmarks.check_hand_fixtures import device_only
from demos.industrial.rod_zip_tie.cinch_setup import build_cinch


def measure(n, device, repeats, control):
    cfg = yaml.safe_load(Path("configs/rod_zip_tie.yaml").read_text())
    cfg["cinch"]["device"] = device
    cfg["sim"]["num_envs"] = n
    mu = cfg["cinch"]["pad_friction"] * np.linspace(1.0, 1.1, n)
    cfg["cinch"]["pad_friction"] = mu.tolist()
    t0 = time.perf_counter()
    setup = build_cinch(cfg)
    c = setup.runtime_backend
    assert c.num_envs == n
    dev = c.beams.device
    wp.synchronize_device(dev)
    setup_s = time.perf_counter() - t0

    def run():
        for i in range(c.steps):
            setup.step(i * c.dt, {})

    t0 = time.perf_counter()
    with device_only():
        run()
    wp.synchronize_device(dev)
    warmup_s = time.perf_counter() - t0
    reference = [x.numpy().copy() for x in (c.state, c.beams.state)]
    check = setup.verify()
    times = []
    for _ in range(repeats):
        with device_only():
            c.reset()
        wp.synchronize_device(dev)
        t0 = time.perf_counter()
        run()
        wp.synchronize_device(dev)
        times.append(time.perf_counter() - t0)
        for x, saved in zip((c.state, c.beams.state), reference, strict=True):
            np.testing.assert_array_equal(x.numpy(), saved)
    check = setup.verify()
    pool = wp.get_mempool_used_mem_high(dev)
    if control:
        # A frictionless grip in the last world cannot advance the pawl.
        mu[-1] = 0.0
        c.friction.assign(mu)
        with device_only():
            c.reset()
            run()
        for x, saved in zip((c.state, c.beams.state), reference, strict=True):
            np.testing.assert_array_equal(x.numpy()[:-1], saved[:-1])
        failed = c.state.numpy()[-1]
        assert failed[0] == c.initial and failed[2] == 0 and failed[8] == 0
        try:
            setup.verify()
        except RuntimeError as exc:
            if f"failed 1/{n}" not in str(exc) or f"world {n-1}:" not in str(exc):
                raise
        else:
            raise AssertionError("zero friction unexpectedly passed")
    latency = float(np.median(times) / c.steps)
    return dict(
        worlds=n, steps=c.steps, dt_s=c.dt, batch_latency_ms=1e3*latency,
        env_steps_per_s=n/latency, windows_s=times, setup_s=setup_s, warmup_s=warmup_s,
        warp_peak_bytes=int(pool), episode=check, negative_control=control,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    a = parser.parse_args()
    if a.num_envs <= 0 or a.repeats <= 0:
        parser.error("world and repeat counts must be positive")
    result = measure(a.num_envs, a.device, a.repeats, a.control)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result))
