"""Audit live carrier state, compare native VBD and grade small complete batches."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from benchmarks.check_hand_fixtures import device_only
from demos.household.plastic_bag import scene
from demos.household.plastic_bag.physics import ShoppingBag
from demos.household.plastic_bag.streaming import StreamingShoppingBags, _Worlds


def arrays(state):
    return {name: getattr(state, name) for name in _Worlds.vars}


def snapshot(state, n):
    return {key: value.numpy().copy().reshape(n, -1) for key, value in arrays(state).items()}


def handoff(b):
    """Test both directions across the exact same solves, including tail padding."""
    sim, n, w = b.sim, b.num_envs, b.width
    before = snapshot(b.state, n)
    swap = []
    original = sim._advance

    def advance():
        a = {key: wp.clone(x) for key, x in arrays(b._stage).items()}
        original()
        z = {key: wp.clone(x) for key, x in arrays(b._stage).items()}
        swap.append((a, z))

    with patch.object(sim, "_advance", advance), device_only():
        b.step()
    after = snapshot(b.state, n)
    assert len(swap) == (n+w-1)//w
    for offset, (start, end) in enumerate(swap):
        first = offset*w
        last = min(first+w, n)
        ids = np.minimum(first + np.arange(w), n-1)
        for key in before:
            np.testing.assert_array_equal(start[key].numpy().reshape(w, -1), before[key][ids])
            np.testing.assert_array_equal(end[key].numpy().reshape(w, -1)[:last-first],
                                          after[key][first:last])
    return len(swap)


def controls(b, cfg):
    """Mixed action, release, transfer, independent reset and equal-width reference."""
    n, w, d, model = b.num_envs, b.width, b.device, b.sim
    if n < 4 or n <= w:
        raise ValueError("use at least four bags and two groups for --controls")
    v = np.zeros((2*n, 3), dtype=np.float32)
    v[:, 2] = np.repeat(np.linspace(-.02, .04, n), 2)
    force = np.full(2*n, model.grip.default, np.float32)
    force[-2] = 0.
    velocity = wp.array(v, dtype=wp.vec3, device=d)
    command = wp.array(force, dtype=float, device=d)
    initial = snapshot(b.state, n)
    pins = model.grid["grips"]
    wp.synchronize_device(d)
    with device_only():
        b.apply(grip_normal_n=command, jaw_velocity_m_s=velocity)
        b.step()
    first = b.state.q.numpy().reshape(n, b.stride, 3).copy()
    groups = handoff(b)
    usage = b.validate()
    expected = (force <= 0.).reshape(n, 2)
    np.testing.assert_array_equal(b.state.released.numpy().reshape(n, 2), expected)
    q = b.state.q.numpy().reshape(n, b.stride, 3)
    delta = q[:, pins] - initial["q"].reshape(n, b.stride, 3)[:, pins]
    error = np.linalg.norm(delta-v.reshape(n, 2, 1, 3)*2*b.dt, axis=3)
    assert error[~expected].max() < 1.e-5 and error[expected].max() > .001
    mask = (np.arange(n) == n-1)
    selected = wp.array(mask, dtype=bool, device=d)
    before = snapshot(b.state, n)
    with device_only():
        b.reset(selected)
    reset = snapshot(b.state, n)
    for key in before:
        np.testing.assert_array_equal(reset[key][mask], initial[key][mask])
        np.testing.assert_array_equal(reset[key][~mask], before[key][~mask])
    np.testing.assert_array_equal(b.ticks.numpy(), 2*(~mask))
    handoff(b)
    np.testing.assert_array_equal(b.ticks.numpy(), 1+2*(~mask))
    np.testing.assert_allclose(b.state.clock.numpy(), (1+2*(~mask))*b.dt, atol=2.e-6)
    np.testing.assert_array_equal(b.state.override.numpy(), ~mask)
    assert not b.state.released.numpy().any()
    with device_only():
        b.reset()
    for name, value in snapshot(b.state, n).items():
        np.testing.assert_array_equal(value, initial[name])
    assert not b.failed.numpy().any() and not b.ticks.numpy().any()
    np.testing.assert_array_equal(model._usage.numpy(), 0)
    # Independent VBD solves can differ in contact reduction order. Compare
    # the first frame against two native runs, alongside exact swap checks.
    cfg = {**cfg, "sim": {**cfg["sim"], "num_envs": w}}
    native = ShoppingBag(cfg, b.frames, record=False)
    reference = []
    for _ in range(2):
        native.reset()
        native.apply(grip_normal_n=command[:2*w], jaw_velocity_m_s=velocity[:2*w])
        native.step()
        reference.append(native.state[0].particle_q.numpy().reshape(w, b.stride, 3).copy())
        native.contact_peaks()

    def differences(a, z):
        delta = a-z
        fruit = delta[:, model.count:].reshape(w, 3, model.fruit_count, 3)
        return dict(rms_m=float(np.sqrt(np.mean(delta**2))),
                    max_pin_m=float(np.abs(delta[:, pins]).max()),
                    max_fruit_center_m=float(np.abs(fruit[:, :, :-1].mean(axis=2)).max()))

    compared = differences(first[:w], reference[0])
    repeat = differences(*reference)
    assert compared["max_pin_m"] < 1.e-6 and compared["max_fruit_center_m"] < .001
    assert compared["rms_m"] < b.sim.spec.cell_m / 2.
    return dict(contacts=usage, checked_groups=groups, transferred_fields=len(initial),
                max_held_error_m=float(error[~expected].max()),
                open_handle_displacement_error_m=float(error[expected].max()),
                native_repeat=repeat, streamed_vs_native=compared, selected_reset=True)


def episode(b, cfg):
    """The test alone records a complete batch for the unmodified production grader."""
    setup = scene.build(cfg)
    sink = setup.runtime_backend
    try:
        assert sink.history.shape == (b.frames, b.num_envs * b.stride)
        with device_only():
            b.reset()
            for _ in range(b.preroll_frames):
                b.preroll_frame()
            for i in range(b.frames):
                if i:
                    b.step()
                wp.copy(sink.history[i], b.state.q)
                sink.recorded += 1
            wp.copy(sink.grip.released, b.state.released)
        usage = b.validate()
        np.testing.assert_array_equal(b.ticks.numpy(), b.preroll_frames+b.frames-1)
        setup.verify()
        assert len(sink.results) == b.num_envs
        return dict(results=sink.results, contacts=usage, preroll=b.preroll_frames,
                    recorded_frames_for_grading=b.frames)
    finally:
        setup.close()


def run(args, report):
    cfg = yaml.safe_load(Path("configs/plastic_bag.yaml").read_text())
    cfg["sim"].update(device=args.device, num_envs=args.num_envs)
    start = perf_counter()
    b = StreamingShoppingBags(cfg, width=args.width)
    d = b.device
    wp.synchronize_device(d)
    assert b.sim.history is None
    report.update(device=d.name, setup_s=perf_counter()-start, worlds=b.num_envs,
                  width=b.width, particles=b.stride, substeps=b.sim.spec.substeps,
                  iterations=b.sim.spec.iterations, history=False)
    print(report, flush=True)
    if args.controls:
        report["controls"] = controls(b, cfg)
    if args.episode:
        report["episode"] = episode(b, cfg)
    if not args.controls and not args.episode:
        start = perf_counter()
        with device_only():
            for _ in range(args.steps):
                b.step()
        wp.synchronize_device(d)
        report["elapsed_including_first_graph_s"] = perf_counter()-start
        report["contacts"] = b.validate()
        np.testing.assert_array_equal(b.ticks.numpy(), args.steps)
        assert np.all(b.state.peak.numpy() > 0.)
        report["frames"] = args.steps
    report["peak_warp_bytes"] = wp.get_mempool_used_mem_high(d)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--episode", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    report = dict(passed=False)
    try:
        run(args, report)
        report["passed"] = True
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        text = json.dumps(report, indent=2, allow_nan=False)
        print(text)
        if args.output:
            args.output.write_text(text+"\n")
