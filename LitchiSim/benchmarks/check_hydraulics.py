"""Check and time the float64 tube and valve laws, one evaluation per world.

Run once per size, for example:
    python benchmarks/check_hydraulics.py --device cuda:0 --num-envs 4096
Timing includes one CUDA graph replay per batch, with validation on device.
CPU rates use the scalar references in a serial loop on the same inputs.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import warp as wp

from litchisim.engine.backend.custom import hydraulics as ref
from litchisim.engine.backend.custom import hydraulics_batch as gpu
from litchisim.engine.backend.custom.device import cuda_device


def upload(values):
    return [wp.array(a, dtype=wp.float64) for a in values]


def oracle(fn, values):
    return np.array([fn(*row) for row in zip(*values)])


def check_controls():
    """Check physical limits, invalid data, independent worlds and a full reset."""
    # Binary-exact dimensions put a 1 Pa threshold exactly at 8 Pa.
    dp = np.array([-16., -8., 0., 8., 8. + 2.**-25, 16., 32.])
    n = len(dp)
    r, length, tau, mu = (np.full(n, x) for x in (1 / 256, 1 / 64, 1., 0.001))
    area, cd, rho = (np.full(n, x) for x in (9.e-6, 0.66, 998.))
    r[-1] *= 2
    tau[-2] = 0.
    area[1] = 0.
    p, radius, size, stress, viscosity, opening, coeff, density = upload(
        [dp, r, length, tau, mu, area, cd, rho]
    )
    drag, flow, valve = [wp.empty_like(p) for _ in range(3)]
    status = wp.zeros(n, dtype=int)

    def evaluate():
        gpu.tube_resistance_batch(viscosity, size, radius, drag, status)
        gpu.bingham_tube_flow_batch(p, radius, size, stress, viscosity, flow, status)
        gpu.liquid_orifice_flow_batch(p, opening, coeff, density, drag, valve, status)

    # Guard the first evaluation, steady state and first launch after reset.
    with (patch.object(wp.array, "numpy", side_effect=AssertionError("host read")),
          patch.object(wp.array, "assign", side_effect=AssertionError("host update")),
          patch.object(wp, "synchronize_device", side_effect=AssertionError("host barrier"))):
        evaluate()
        evaluate()
        status.zero_()
        evaluate()
    R, Q, V = (a.numpy().copy() for a in (drag, flow, valve))
    np.testing.assert_array_equal(status.numpy(), 0)
    np.testing.assert_allclose(R[0], 16 * R[-1], rtol=2e-15)
    np.testing.assert_array_equal(Q[1:4], 0)
    assert Q[0] < 0 < Q[4] < Q[5]
    np.testing.assert_allclose(Q[5], dp[5] / R[5], rtol=2e-15)
    np.testing.assert_array_equal(V[1:3], 0)
    np.testing.assert_allclose(-V[0], V[5], rtol=2e-15)
    active = area > 0
    u = V[active] / (cd[active] * area[active])
    loss = R[active] * V[active] + 0.5 * rho[active] * u * abs(u)
    np.testing.assert_allclose(loss, dp[active], rtol=3e-15)

    # Poison disjoint lanes. Invalid state must survive subsequent launches.
    broken = [(radius, r, 0, 0.), (stress, tau, 1, -1.), (coeff, cd, 2, 1.1),
              (p, dp, 3, np.nan), (opening, area, 4, -1.), (density, rho, 5, np.inf)]
    for buf, original, i, value in broken:
        altered = original.copy()
        altered[i] = value
        buf.assign(altered)
    evaluate()
    np.testing.assert_array_equal(status.numpy(), [1, 2, 3, 2, 3, 3, 0])
    np.testing.assert_array_equal(valve.numpy(), [0.] * 6 + [V[-1]])
    for buf, original, _, _ in broken:
        buf.assign(original)
    evaluate()
    np.testing.assert_array_equal(flow.numpy(), [0.] * 6 + [Q[-1]])
    status.zero_()
    evaluate()
    for actual, initial in zip((drag, flow, valve), (R, Q, V)):
        np.testing.assert_array_equal(actual.numpy(), initial)

    # No in-line resistance reduces to the free orifice law.
    drag.zero_()
    gpu.liquid_orifice_flow_batch(p, opening, coeff, density, drag, valve, status)
    free = np.sign(dp) * cd * area * np.sqrt(2 * abs(dp) / rho)
    np.testing.assert_allclose(valve.numpy(), free, rtol=3e-15)
    with np.testing.assert_raises(ValueError):
        gpu.tube_resistance_batch(viscosity, size, radius, drag, wp.zeros(n + 1, dtype=int))
    with np.testing.assert_raises(ValueError):
        bad = wp.empty(n, dtype=float)
        gpu.bingham_tube_flow_batch(p, radius, size, stress, viscosity, bad, status)


def cases(n):
    x = np.arange(n) / n
    r, length = 0.0038 + 0.001 * x, 0.31 + 0.05 * x
    mu = 0.001 + 0.0002 * x
    pressure = 93000. * np.cos(5 * x)
    tube = [mu, length, r]
    yield_tube = [pressure, r, length, 135. + 20 * x, 1.5 + x]
    valve = [pressure, 9.e-6 * (1 - x), 0.66 + 0.2 * x, 998. + x,
             oracle(ref.tube_resistance, tube)]
    yield ref.tube_resistance, gpu.tube_resistance_batch, tube
    yield ref.bingham_tube_flow, gpu.bingham_tube_flow_batch, yield_tube
    yield ref.liquid_orifice_flow, gpu.liquid_orifice_flow_batch, valve


def measure(scalar, batch, values, args, device):
    n = args.num_envs
    expected = oracle(scalar, values)
    inputs = upload(values)
    out = wp.empty_like(inputs[0])
    status = wp.zeros(n, dtype=int)
    batch(*inputs, out, status)
    with wp.ScopedCapture(device=device) as capture:
        batch(*inputs, out, status)
    for _ in range(32):
        wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(status.numpy(), 0)
    np.testing.assert_allclose(out.numpy(), expected, rtol=5e-12, atol=1e-20)
    windows = []
    for _ in range(args.repeats):
        wp.synchronize_device(device)
        start = perf_counter()
        for _ in range(args.steps):
            wp.capture_launch(capture.graph)
        wp.synchronize_device(device)
        windows.append(perf_counter() - start)
    actual = out.numpy()
    np.testing.assert_array_equal(status.numpy(), 0)
    np.testing.assert_allclose(actual, expected, rtol=5e-12, atol=1e-20)

    # Prepack the scalar inputs to exclude host array conversion and indexing.
    rows = list(zip(*(a.tolist() for a in values)))
    host_steps = max(1, 16384 // n)
    host_times = []
    for _ in range(args.repeats):
        start = perf_counter()
        for _ in range(host_steps):
            for row in rows:
                scalar(*row)
        host_times.append(perf_counter() - start)
    rates = args.steps * n / np.asarray(windows)
    return dict(
        max_abs_error=float(np.max(abs(actual - expected))),
        median_worlds_per_s=float(np.median(rates)),
        min_worlds_per_s=float(rates.min()),
        max_worlds_per_s=float(rates.max()),
        median_batch_us=float(1.e6 * np.median(windows) / args.steps),
        gpu_windows_s=windows,
        cpu_batch_steps=host_steps,
        cpu_windows_s=host_times,
        cpu_median_worlds_per_s=float(host_steps * n / np.median(host_times)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.num_envs, args.steps, args.repeats) < 1:
        parser.error("expected positive counts")
    start = perf_counter()
    wp.init()
    device = cuda_device(args.device)
    with wp.ScopedDevice(device):
        check_controls()
        report = dict(
            device=device.name, warp=wp.__version__, num_envs=args.num_envs,
            batch_steps=args.steps, checks_and_compilation_s=perf_counter() - start,
        )
        for scalar, batch, values in cases(args.num_envs):
            report[scalar.__name__] = measure(scalar, batch, values, args, device)
        report["warp_pool_peak_bytes"] = (
            wp.get_mempool_used_mem_high(device) if wp.is_mempool_enabled(device) else None
        )
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
