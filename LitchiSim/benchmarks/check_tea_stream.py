"""Exercise grouped live VBD worlds, native state parity and selective grip loss."""

import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from demos.food.tea.streaming import StreamingTea


def run(n, width, steps, cache):
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/tea.yaml").read_text())
    cfg["sim"]["num_envs"] = n
    if cache:
        cfg["collision"]["cache_dir"] = str(cache)
    if steps < 1 or width < 1 or n < 2 * width:
        raise ValueError("need at least two groups and one step")
    sim = StreamingTea(cfg, width=width)
    t, s = sim.task, sim.state
    force = np.full(n, t.grip.default, np.float32)
    force[width:2*width] = 0.
    command = wp.array(force, dtype=float, device=sim.device)
    try:
        q0 = s.q[:sim.stride].numpy().copy()
        t.reset()
        for k in range(steps):
            t.step(t.time, {"grip_normal_n": command[:width]})
            if k == 0:
                first = t.state_0.particle_q.numpy().copy()
        reference = t.state_0.particle_q.numpy().copy()
        ref_mass = t.model.particle_mass.numpy().copy()
        sim.reset()
        t.step(0., {"grip_normal_n": command[:width]})
        repeat = t.state_0.particle_q.numpy().copy()
        sim.reset()
        # Compare the first native step before contact reduction noise can
        # amplify over successive VBD iterations. Exclude this probe from timing.
        sim.step(command)
        candidate = s.q[:len(first)].numpy().copy()
        if steps >= 2:
            # At the next step every group must start with the same boundary
            # history. The VBD contact solver reads these preceding transforms.
            previous = t.solver.body_q_prev.numpy().copy()
            native_step = t.step

            def check_history(*args):
                np.testing.assert_array_equal(t.solver.body_q_prev.numpy(), previous)
                native_step(*args)

            with patch.object(t, "step", check_history):
                sim.step(command)
        # Compare the native solver's own repeatability on the same inputs.
        # Bound RMS independently of outliers and cap every component by the
        # smaller of the two physical particle radii.
        tol = min(float(cfg[key]["radius_m"]) for key in ("cloth", "leaves"))
        deviations = {}
        for name, q in (("native_repeat", repeat), ("stream", candidate)):
            diff = q - first
            rms = float(np.sqrt(np.mean(diff**2)))
            deviations[name] = [rms, float(np.max(np.abs(diff)))]
            print(name, "RMS and maximum error (m)", deviations[name], flush=True)
            assert rms < 1.e-5 and deviations[name][1] < tol
        sim.reset()
        with patch.object(wp.array, "numpy", side_effect=AssertionError("readback during stepping")):
            wp.synchronize_device(sim.device)
            start = time.perf_counter()
            for _ in range(steps):
                sim.step(command)
            wp.synchronize_device(sim.device)
            dt = time.perf_counter() - start
        peak = t.gpu.capacity(t)
        q = s.q.numpy().reshape(n, sim.stride, 3)
        assert np.isfinite(q).all() and not s.errors.numpy().any()
        np.testing.assert_array_equal(s.released.numpy(), (force == 0).astype(np.int32))
        np.testing.assert_array_equal(s.mass[:len(ref_mass)].numpy(), ref_mass)
        comparison = np.max(np.abs(q[:width].reshape(-1, 3)-reference))
        assert comparison < tol, comparison
        # A transfer by itself must be bitwise exact for every field.
        for start_idx in (0, width, n-width):
            sim._move(s, sim._local, start_idx, 0)
            for key in ("q", "v", "mass", "inverse", "peak", "demand", "emitted",
                        "released", "delay", "offset", "separation", "stats", "errors"):
                buf = getattr(sim._local, key)
                pos = start_idx * len(buf) // width
                np.testing.assert_array_equal(buf.numpy(), getattr(s, key)[pos:pos+len(buf)].numpy())
        if n >= 3 * width:
            np.testing.assert_allclose(q[:width], q[2*width:3*width], rtol=0, atol=tol)
        assert np.max(np.abs(q[width] - q[0])) > 2 * tol
        sim.reset()
        np.testing.assert_array_equal(s.q[:sim.stride].numpy(), q0)
        assert not s.emitted.numpy().any() and not s.released.numpy().any()
        assert not s.peak.numpy().any() and not s.errors.numpy().any()
        print(json.dumps(dict(worlds=n, width=width, steps=steps, batch_ms=dt*1000/steps,
                              steps_s=steps*n/dt, max_position_error_m=float(comparison),
                              first_step_errors_m=deviations,
                              pool_bytes=wp.get_mempool_used_mem_high(sim.device), capacity=peak)))
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=6)
    parser.add_argument("--width", type=int, default=2)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    run(args.num_envs, args.width, args.steps, args.cache)
