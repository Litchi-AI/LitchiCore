"""Run the three CUDA fixture drives. Timings exclude MPM, rendering and readback."""

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from litchisim.core.demo_registry import get_demo
from demos.food.dispense_soft_serve.online import Pipe, flow


@wp.kernel(enable_backward=False)
def _series(p: Pipe, opening: wp.array(dtype=wp.float64), pressure: wp.array(dtype=wp.float64),
            flux: wp.array(dtype=wp.float64)):
    i = wp.tid()
    flux[i] = flow(p, opening[i], pressure[i])


def check_series(g):
    """Invert the scalar three-section pressure sum for a range of doses."""
    from demos.food.dispense_soft_serve.physics import FlowLaw, FlowPath

    cfg = config("dispense-soft-serve")
    law = FlowLaw(cfg, FlowPath(cfg["machine"]["flow"]))
    start = law.flow.f["gate_half_length"] - law.flow.r_port
    opening = np.r_[np.linspace(start + .002, law.full, 21), 0., start, law.full, law.full, law.full]
    expected = np.r_[np.geomspace(1.e-10, 5.e-5, 21), np.zeros(5)]
    dp = np.array([law.drop(q, s) if q else 0. for q, s in zip(expected, opening, strict=True)])
    dp[-5:] = (law.pressure, law.pressure, 0., -law.pressure, .01*law.pressure)
    with wp.ScopedDevice(g.device):
        observed = wp.empty(len(dp), dtype=wp.float64)
        wp.launch(_series, len(dp), inputs=[g.p, wp.array(opening), wp.array(dp), observed])
    actual = observed.numpy()
    np.testing.assert_allclose(actual, expected, rtol=2.e-5, atol=2.e-15)
    np.testing.assert_array_equal(actual[-5:], 0.)
    return float(np.max(np.abs(actual - expected)))


@contextmanager
def transfer_check():
    """Instrument Python Warp reads, assignments and explicit copies."""
    assign, copy = wp.array.assign, wp.copy

    def local(fn):
        def checked(dst, src, *args, **kwargs):
            if not isinstance(src, wp.array) or not src.device.is_cuda or src.device != dst.device:
                raise AssertionError("nonlocal transfer in step")
            return fn(dst, src, *args, **kwargs)
        return checked

    with (patch.object(wp.array, "numpy", side_effect=AssertionError("step readback")),
          patch.object(wp.array, "assign", local(assign)), patch.object(wp, "copy", local(copy))):
        yield


def config(name):
    return yaml.safe_load(get_demo(name).config_path.read_text("utf8"))


def build(case, n, device, control, hand_poses):
    if case == "toothpaste":
        from demos.household.toothpaste.online import TubeBatch

        b = TubeBatch(num_envs=n, device=device, control=control)
        return b, b.bins * b.stride
    if case == "faucet":
        from demos.household.run_and_shut_a_faucet.scene import Faucet

        cfg = config("run-and-shut-a-faucet")
        cfg["device"] = device
        cfg["sim"]["num_envs"] = n
        g = Faucet(cfg).gpu
        return g, g.trace.size
    from demos.food.dispense_soft_serve.lever import LeverSim
    from demos.food.dispense_soft_serve.online import LeverBatch
    from demos.food.dispense_soft_serve.physics import FlowLaw, FlowPath
    from demos.food.dispense_soft_serve.robot import SoftServeRobot

    cfg = config("dispense-soft-serve")
    if hand_poses is None:
        robot = SoftServeRobot(cfg)
        kin, set_time, table = robot.kin, robot.set_time, None
    else:
        from demos.household.courier_bag.tools.previz_robot import DualWaveKinematics

        kin = DualWaveKinematics(cfg["robot"])
        set_time, table = None, np.load(hand_poses, allow_pickle=False)
    law = FlowLaw(cfg, FlowPath(cfg["machine"]["flow"]))
    lever = LeverSim(cfg, kin, law.pressure)
    g = LeverBatch(lever, law, 0., cfg["sim"]["duration"], set_time, num_envs=n,
                   device=device, hand_poses=table)
    return g, g.count


def perturb(g, case):
    """Keep world zero nominal and expose independent physical inputs."""
    if g.n < 3:
        raise ValueError("use at least three worlds for the controls")
    if case == "toothpaste":
        cap = g.capacity.numpy()
        cap[1], cap[2] = 0., 3.e-8
        g.capacity.assign(cap)
        return
    p = g.pressure.numpy()
    p[1] = 0.
    g.pressure.assign(p)
    if case == "faucet":
        c = g.fraction.numpy()
        c[2] = 0.
        g.fraction.assign(c)
    else:
        actions = np.zeros((g.n, 3), np.float32)
        actions[2, 2] = .1
        g.actions.assign(actions)
        if g.n > 3:
            cap = g.capacity.numpy()
            cap[3] = 3.e-6
            g.capacity.assign(cap)


def observe(g, case, check, full, control):
    g.validate()
    state = g.state.numpy()
    if case == "faucet":
        if full and not g.results[0]["success"]:
            raise AssertionError(g.results[0])
        if check:
            assert state["emitted"][1] == 0.
            if full:
                assert state["rate"][2] > 0. and state["emitted"][2] > state["emitted"][0]
                assert state["thrust"][2] > 0. and not g.results[2]["success"]
        if max(r["balance_error_ml"] for r in g.results) > 1.e-4:
            raise AssertionError("ballistic parcel imbalance")
        return dict(nominal=g.results[0], successful=sum(r["success"] for r in g.results),
                    controls=g.results[1:3] if check else [])
    if case == "toothpaste":
        dose = state["emitted"]
        if full:
            if control == "no-squeeze":
                assert dose[0] == 0.
            else:
                assert dose[0] > 2.4e-7
            assert state["rate"][0] < 1.e-10
        if check:
            assert dose[1] == 0. and dose[2] <= 3.e-8
            if full and control != "no-squeeze":
                assert dose[2] == 3.e-8
        trace = g.record.flow.numpy()
        return dict(ml=(dose[:4]*1.e6).tolist(), pressure_pa=float(trace[:, 1].max()),
                    peak_ml_s=float(trace[:, 3].max()*1.e6), end_ml_s=float(state["rate"][0]*1.e6))
    dose = state["volume"]
    if full:
        assert dose[0] > 1.e-4 and state["rate"][0] == 0.
    if check:
        assert dose[1] == 0. and dose[2] == 0.
        if g.n > 3 and full:
            assert dose[3] == 3.e-6
    return dict(ml=(dose[:4]*1.e6).tolist(), friction_work_j=state["work"][:4].tolist(),
                end_ml_s=float(state["rate"][0]*1.e6),
                peak_angle_deg=float(np.rad2deg(g.trace.numpy()[:, 1].max())))


def reset_test(g, case):
    key = "ticks" if case == "faucet" else "tick"
    mask = np.arange(g.n) % 2 == 0
    arrays = (g.state, g.rigid.data.qpos, g.rigid.data.qvel)
    saved = [a.numpy().copy() for a in arrays]
    selected = wp.array(mask, dtype=wp.bool, device=g.device)
    with transfer_check():
        g.reset(selected)
    for a, b in zip(arrays, saved, strict=True):
        np.testing.assert_array_equal(a.numpy()[~mask], b[~mask])
    if np.any(g.state.numpy()[key][mask]):
        raise AssertionError("masked tick reset failed")
    np.testing.assert_array_equal(g.rigid.data.qpos.numpy()[mask], g.rigid.initial_q.numpy()[mask])
    # A full reset permits a new step even at an episode boundary.
    with transfer_check():
        g.reset()
        g.step()
    assert np.all(g.state.numpy()[key] == 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("faucet", "toothpaste", "soft-serve"))
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--steps", type=int, default=64, help="total ticks, 0 for the entire episode")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--control", choices=("default", "no-squeeze"), default="default")
    p.add_argument("--perturb", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--hand-poses", type=Path, help="precomputed soft-serve hand FK inputs")
    p.add_argument("--prepare-hand", type=Path, help="generate the static FK commands once, on CPU")
    args = p.parse_args()
    if args.prepare_hand:
        from demos.food.dispense_soft_serve.lever import LeverSim
        from demos.food.dispense_soft_serve.physics import FlowLaw, FlowPath
        from demos.food.dispense_soft_serve.robot import SoftServeRobot

        cfg = config("dispense-soft-serve")
        robot = SoftServeRobot(cfg)
        law = FlowLaw(cfg, FlowPath(cfg["machine"]["flow"]))
        lever = LeverSim(cfg, robot.kin, law.pressure)
        dt = cfg["lever"]["timestep"]
        times = dt * np.arange(int(round(cfg["sim"]["duration"] / dt)) + 1)
        np.save(args.prepare_hand, lever.hand_table(times, robot.set_time))
        return
    wp.init()
    start = time.perf_counter()
    g, limit = build(args.case, args.num_envs, args.device, args.control, args.hand_poses)
    steps = args.steps or limit
    if not 2 <= args.warmup < steps <= limit:
        p.error("require 2 <= warmup < steps <= episode length")
    if args.perturb:
        perturb(g, args.case)
    series_error = check_series(g) if args.case == "soft-serve" and args.perturb else None
    with transfer_check():
        for _ in range(args.warmup):
            g.step()
    wp.synchronize_device(g.device)
    ready = time.perf_counter()
    ms = []
    for window in np.array_split(np.arange(steps - args.warmup), 4):
        if len(window):
            before = time.perf_counter()
            for _ in window:
                g.step()
            wp.synchronize_device(g.device)
            ms.append((time.perf_counter()-before)*1.e3/len(window))
    elapsed = time.perf_counter()-ready
    result = observe(g, args.case, args.perturb, steps == limit, args.control)
    reset_test(g, args.case)
    if series_error is not None:
        result["series_error_m3_s"] = series_error
    result.update(case=args.case, prepared_hand=bool(args.hand_poses), control=args.control, perturb=args.perturb, num_envs=g.n, steps=steps,
                  full_episode=steps == limit, material_mpm=False, warmup=args.warmup, setup_s=ready-start,
                  elapsed_s=elapsed, world_ticks_s=(steps-args.warmup)*g.n/elapsed, reset_passed=True,
                  batch_ms=ms, median_world_ticks_s=args.num_envs*1000./float(np.median(ms)),
                  warp_pool_peak_gib=wp.get_mempool_used_mem_high(g.device) / 2**30)
    report = json.dumps(result, allow_nan=False, indent=2)
    print(report)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
