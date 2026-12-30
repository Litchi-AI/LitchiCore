"""Exercise the default two-dropper bench on CUDA.

Run `python benchmarks/check_pipette_pair.py --case check` for a measured
transfer beside a held-open control, masked reset and transfer guards.
Use `--case bench --num-envs N` once per process for short approach windows, or
`--case episode` for complete 7200-tick transfers under reference control.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from demos.laboratory.pipette_transfer.scene import build


@contextmanager
def resident():
    """Check Python-visible transfers. Device-to-device action copies are allowed."""
    copy = wp.copy

    def device_copy(dest, src, *args, **kwargs):
        if not dest.device.is_cuda or not src.device.is_cuda:
            raise AssertionError("host copy during physics")
        return copy(dest, src, *args, **kwargs)

    with (
        patch.object(wp.array, "numpy", side_effect=AssertionError("host read")),
        patch.object(wp.array, "assign", side_effect=AssertionError("host update")),
        patch.object(wp, "copy", device_copy),
        patch.object(wp, "synchronize_device", side_effect=AssertionError("device barrier")),
    ):
        yield


def held_open(n, device):
    # Keep the hand clear at the nominal approach. No scripted squeezing.
    goals = np.zeros((n, 7), np.float32)
    goals[:, :3] = [0.32, 0.042, 0.267]
    goals[:, 0] += np.linspace(0, 0.003, n)
    return wp.array(goals, device=device), wp.array(np.arange(n) != 0, device=device)


def check(pair):
    g = pair.hw.gpu
    action, peers = held_open(pair.n, pair.device)
    home = g.rigid.data.qpos.numpy().copy()
    initial = pair.observations()["tip_axis_compression"].numpy().copy()
    with resident():
        pair.step(inputs={"action": action, "action_mask": peers})
        for _ in range(4):
            pair.step()
    # Check virtual work during compression and the suspended column's weight.
    for _ in range(245):
        pair.step()
    pressure, force, _ = g.reactions.numpy()[0, 0]
    bulb = pair.props[0].fluid
    area = bulb.bulb_volume * bulb.maximum_compression / 0.0105
    np.testing.assert_allclose(force, -pressure * area, rtol=3.e-6)
    assert pressure > 0.0 and force < 0.0
    model = pair.hw.model
    dof = model.joint("bulb_0_0").dofadr[0]
    np.testing.assert_allclose(g.rigid.data.qfrc_applied.numpy()[0, dof:dof + 2], force)
    for _ in range(1350):
        pair.step()
    flow, other = pair.flows
    loaded = flow.states.numpy()
    total = loaded["liquid"] + loaded["pendant"]
    assert total[0] > 2.e-7 and np.all(total[1:] == 0.)
    weight = g.reactions.numpy()[0, 0, 2]
    np.testing.assert_allclose(weight, total[0] * bulb.gravity * bulb.rho, rtol=3.e-3)
    body = model.body("dropper_0").id
    np.testing.assert_allclose(g.rigid.data.xfrc_applied.numpy()[0, body, :3], [0., 0., -weight])
    for _ in range(1150):
        pair.step()
    pair.hw.gpu.validate()
    for f in pair.flows:
        f.validate(pair.cfg["verification"], False)
    state = flow.records.numpy().copy()
    assert state[0]["received"] >= pair.cfg["verification"]["minimum_received_m3"]
    assert state[0]["spilled"] == 0 and np.all(state[1:]["emitted"] == 0)
    assert np.all(other.records.numpy()["emitted"] == 0)
    np.testing.assert_allclose(pair.receiver.numpy(), state["receiver"], atol=1.e-18, rtol=0.)

    q = g.rigid.data.qpos.numpy().copy()
    with resident():
        pair.reset(peers)
    np.testing.assert_array_equal(g.rigid.data.qpos.numpy()[0], q[0])
    np.testing.assert_array_equal(g.rigid.data.qpos.numpy()[1:], home[1:])
    np.testing.assert_array_equal(flow.records.numpy()[0], state[0])
    np.testing.assert_array_equal(flow.records.numpy()["tick"][1:], 0)
    np.testing.assert_array_equal(g.sample.numpy()[1:], initial[1:])
    np.testing.assert_allclose(g.stages.clock.numpy(), [11.] + [0.] * (pair.n - 1))
    with resident():
        pair.step()
    np.testing.assert_array_equal(flow.records.numpy()["tick"], [2751] + [1] * (pair.n - 1))

    # Reset a loaded world after an odd tick. Preserve a running neighbour.
    reset_first = wp.array(np.arange(pair.n) == 0, device=pair.device)
    q = g.rigid.data.qpos.numpy().copy()
    with resident():
        pair.reset(reset_first)
    np.testing.assert_array_equal(g.rigid.data.qpos.numpy()[1:], q[1:])
    assert pair.receiver.numpy()[0] == pair.props[0].receiver
    for f in pair.flows:
        assert f.records.numpy()[0]["emitted"] == 0
        assert f.states.numpy()[0]["liquid"] == 0
        np.testing.assert_array_equal(f.released.numpy()[0], 0)
        np.testing.assert_array_equal(f.landed.numpy()[0], 0)
        for buf in f.buffers:
            np.testing.assert_array_equal(buf.particle_qd[:f.maximum].numpy(), 0)
    with resident():
        pair.reset()
        for _ in range(4):
            pair.step()
    np.testing.assert_allclose(g.stages.clock.numpy(), 0.016)
    np.testing.assert_array_equal(g.override.numpy(), False)
    return dict(
        active_received_ul=float(state[0]["received"] * 1.e9),
        idle_max_received_ul=float(state[1:]["received"].max() * 1.e9),
        active_drops=int(state[0]["emitted"]),
        pressure_pa=float(pressure), cheek_force_n=float(force), weight_n=float(weight),
        peak_balance_m3=float(state["worst"].max()),
    )


def measure(pair, args):
    episode = args.case == "episode"
    if episode:
        warmup, steps, repeats = 200, 1400, 5
    else:
        warmup, steps, repeats = args.warmup, args.steps, args.repeats
        pair.set_action(*held_open(pair.n, pair.device))
    start = perf_counter()
    for _ in range(warmup):
        pair.step()
    wp.synchronize_device(pair.device)
    report = dict(warmup=warmup, warmup_s=perf_counter() - start, steps_per_window=steps)
    windows = []
    for _ in range(repeats):
        wp.synchronize_device(pair.device)
        mark = perf_counter()
        for _ in range(steps):
            pair.step()
        wp.synchronize_device(pair.device)
        windows.append(perf_counter() - mark)
    if not episode:
        pair.hw.gpu.validate()
        for f in pair.flows:
            f.validate(pair.cfg["verification"], False)
        if pair.n > 1:
            q = pair.hw.gpu.rigid.data.qpos.numpy()
            assert np.linalg.norm(q[-1] - q[0]) > 0.
    for f in pair.flows:
        np.testing.assert_array_equal(f.records.numpy()["tick"], warmup + steps * repeats)
    rates = pair.n * steps / np.array(windows)
    report.update(
        windows_s=windows, median_world_steps_s=float(np.median(rates)),
        min_world_steps_s=float(rates.min()), max_world_steps_s=float(rates.max()),
        median_batch_ms=float(1000 * np.median(windows) / steps),
        iteration_limits=pair.hw.gpu.iteration_limits,
    )
    if episode:
        try:
            pair.verify()
        except AssertionError as exc:
            report["error"] = str(exc)
        report["complete"] = pair.metrics
        report["iteration_limits"] = pair.hw.gpu.iteration_limits
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--num-envs", type=int, default=2)
    cli.add_argument("--case", choices=["check", "bench", "episode"], default="check")
    cli.add_argument("--steps", type=int, default=16)
    cli.add_argument("--repeats", type=int, default=5)
    cli.add_argument("--warmup", type=int, default=8)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if min(args.steps, args.num_envs, args.warmup, args.repeats) < 1:
        cli.error("positive counts are required")
    if args.case == "check" and args.num_envs < 2:
        cli.error("the control requires at least two worlds")
    wp.init()
    start = perf_counter()
    device = wp.get_device(args.device)
    report = dict(case=args.case, worlds=args.num_envs, device=device.name, warp=wp.__version__)
    setup = None
    try:
        cfg = yaml.safe_load(Path("configs/pipette_transfer_pair.yaml").read_text())
        cfg["sim"].update(device=args.device, num_envs=args.num_envs)
        setup = build(cfg)
        pair = setup.runtime_backend
        wp.synchronize_device(device)
        report["setup_s"] = perf_counter() - start
        report.update(check(pair) if args.case == "check" else measure(pair, args))
        if "error" in report:
            raise AssertionError(report["error"])
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        if device.is_cuda and wp.is_mempool_enabled(device):
            report["warp_pool_peak_bytes"] = wp.get_mempool_used_mem_high(device)
        content = json.dumps(report, allow_nan=False, indent=2)
        if args.output:
            args.output.write_text(content + "\n")
        print(content)
        if setup is not None:
            setup.close()


if __name__ == "__main__":
    main()
