"""CUDA regressions for the optional toothpaste and soft-serve training fixtures.

Run `python -m benchmarks.check_extrusion_training toothpaste` or pass
`dispense-soft-serve`. The default mixes controls and tests masked reset.
Use --num-envs N instead for an independent full-episode timing run.
"""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
import warp as wp
import yaml

from litchisim.core.demo_registry import get_demo
from litchisim.engine.backend.custom.hydraulics import bingham_tube_flow


def make(case, n, device):
    if case == "toothpaste":
        from demos.household.toothpaste.training import TrainingBatch
    else:
        from demos.food.dispense_soft_serve.training import TrainingBatch
    return TrainingBatch(n, device, seed=19)


@contextmanager
def device_only():
    """Python-level transfer guard. Profile native CUDA calls separately."""
    copy = wp.copy

    def local(dst, src, *args, **kwargs):
        if not src.device.is_cuda or src.device != dst.device:
            raise AssertionError("host transfer")
        return copy(dst, src, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(wp, "copy", local))
        for obj, name in ((wp.array, "numpy"), (wp.array, "assign"), (torch.Tensor, "cpu"),
                          (torch.Tensor, "numpy"), (torch.Tensor, "item"), (wp, "synchronize_device")):
            stack.enter_context(patch.object(obj, name, side_effect=AssertionError(name)))
        yield


def advance(b, actions):
    reward, success, failure = b.step(actions)
    obs = b.observe()
    for t, dtype, shape in ((obs, torch.float32, (b.n, b.obs_dim)), (reward, torch.float32, (b.n,)),
                            (success, torch.bool, (b.n,)), (failure, torch.bool, (b.n,))):
        assert t.device == b.device and t.dtype == dtype and t.shape == shape
    return obs, reward, success, failure


def snapshot(b):
    torch.cuda.synchronize(b.device)
    m = b.material
    return [x.numpy().copy() for x in (b.rigid.data.qpos, b.rigid.data.qvel, b.rigid.invalid, m.state,
                                       m.volume, m.parcel, m.overflow, b.press if hasattr(b, "press") else b.draw)]


def check_resets(b):
    mask = torch.arange(b.n, device=b.device) % 2 == 0
    selected = mask.cpu().numpy()
    with device_only():
        b.reset(None)
        initial = b.observe()
    fresh = snapshot(b)
    with device_only():
        for _ in range(20):
            advance(b, b.nominal_actions())
        before = b.observe()
    active = snapshot(b)
    assert np.all(active[3]["retained"] > 0.)
    with device_only():
        b.reset(mask)
        after = b.observe()
    actual = snapshot(b)
    assert torch.equal(before[~mask], after[~mask]) and torch.equal(initial[mask], after[mask])
    for old, full, new in zip(active, fresh, actual, strict=True):
        np.testing.assert_array_equal(old[~selected], new[~selected])
        np.testing.assert_array_equal(full[selected], new[selected])
    with device_only():
        resumed = advance(b, b.nominal_actions())[0]
        b.reset()
        first = advance(b, b.nominal_actions())[0]
    torch.testing.assert_close(resumed[mask], first[mask], rtol=2.e-5, atol=1.e-6)
    assert torch.all(resumed[~mask, 7] > resumed[mask, 7])


def check_masked_replay(b):
    """An empty reset must preserve the next transition, even during flow."""
    none = torch.zeros(b.n, device=b.device, dtype=torch.bool)
    b.reset()
    reference = []
    for _ in range(23):
        reference.append(advance(b, b.nominal_actions()))
    b.reset()
    actual = []
    for _ in reference:
        b.reset(none)
        actual.append(advance(b, b.nominal_actions()))
    for trial, control in zip(actual, reference, strict=True):
        for new, old in zip(trial, control, strict=True):
            torch.testing.assert_close(new, old, rtol=0., atol=0.)

    # Cause a physical failure in just one lane. Preserve issued reward and
    # flags across recovery, including the previously failed lane's next step.
    selected = torch.arange(b.n, device=b.device) == 0
    b.reset()
    for _ in range(25):
        a = b.nominal_actions()
        a[0, 2] = 1.
        _, reward, success, failure = advance(b, a)
    assert failure[0] and not failure[1:].any()
    issued = tuple(t.clone() for t in (reward, success, failure))
    b.reset(selected)
    first = advance(b, b.nominal_actions())
    for left, right in zip(issued, (reward, success, failure), strict=True):
        assert torch.equal(left, right)
    for left, right in zip(first, reference[0], strict=True):
        torch.testing.assert_close(left[0], right[0], rtol=0., atol=0.)


def check_axes(b):
    # Replay from identical initial states, varying exactly one column
    # of the action in each lane. Compare against its own reference.
    baseline = torch.zeros_like(b.nominal_actions())
    b.reset()
    for _ in range(3):
        reference = advance(b, baseline)[0]
    actions = baseline.clone()
    actions[:b.action_dim].diagonal().fill_(1.)
    b.reset()
    for _ in range(3):
        observed = advance(b, actions)[0]
    torch.testing.assert_close(observed[b.action_dim:], reference[b.action_dim:], rtol=2.e-5, atol=1.e-6)
    idx = torch.arange(b.action_dim, device=b.device)
    cols = torch.tensor([2, 20, 21, 22, 28][:b.action_dim], device=b.device)
    response = (observed[idx, cols] - reference[idx, cols]).abs()
    assert torch.all(response > .01), response
    return response.tolist()


def check_reference(b, paste):
    """Independent scalar evaluation at one measured, flowing state."""
    if paste:
        from demos.household.toothpaste.paste import BORE_LENGTH, HOLE, YIELD

        d = b.press.numpy()[0]["tube"]
        q = bingham_tube_flow(d["pressure"] + d["head"], HOLE, BORE_LENGTH, YIELD, b.viscosity.numpy()[0])
    else:
        from demos.food.dispense_soft_serve.physics import FlowLaw, FlowPath

        d = b.draw.numpy()[0]
        cfg = yaml.safe_load(get_demo("dispense-soft-serve").config_path.read_text("utf8"))
        q = FlowLaw(cfg, FlowPath(cfg["machine"]["flow"])).flow_at(d["opening"])
    assert q > 0.
    np.testing.assert_allclose(d["rate"], q, rtol=2.e-5, atol=2.e-15)
    return abs(d["rate"] - q)


def inventory(b):
    """Check the dose directly against live flight samples, grid and losses."""
    torch.cuda.synchronize(b.device)
    b.rigid.validate()
    m = b.material
    s = m.state.numpy()
    grid, flight = m.volume.numpy(), m.parcel.numpy()
    assert np.all(s["invalid"] == 0) and np.all(m.overflow.numpy() == 0)
    assert np.isfinite(grid).all() and (grid >= 0.).all()
    assert np.isfinite(flight["x"]).all() and np.isfinite(flight["v"]).all()
    landed = grid.sum(1)
    airborne = flight["volume"].sum(1)
    np.testing.assert_allclose(landed, s["retained"], atol=1.e-14)
    np.testing.assert_allclose(airborne, s["airborne"], atol=1.e-14)
    error = np.abs(landed + airborne + s["spilled"] - s["dose"])
    assert error.max() < b.bed.target * 2.e-5
    assert np.all(s["dose"] <= b.capacity.numpy() + 1.e-15)
    return s, float(error.max() * 1.e6)


def controls(b, paste):
    check_resets(b)
    check_masked_replay(b)
    response = check_axes(b)
    capacity = wp.to_torch(b.capacity)
    capacity[3], capacity[4] = 0., 3.e-8 if paste else 3.e-6
    if paste:
        wp.to_torch(b.viscosity)[8] *= 2.
    else:
        wp.to_torch(b.pressure)[8] = 0.
    b.reset()
    total = torch.zeros(b.n, device=b.device)
    failed = torch.zeros_like(total, dtype=torch.bool)
    succeeded = torch.zeros_like(failed)
    peak = torch.zeros_like(b.observe())
    for step in range(b.horizon):
        a = b.nominal_actions()
        a[1].zero_()
        a[2, 0] = -1.
        a[5, 2] = 1.  # steer entirely off the support
        a[6, 1 if paste else 4] = 0. if paste else -1.
        a[7, 3 if paste else 0] = 0. if paste else 1.
        a[9, 0] = .32
        with device_only() if step == 20 else ExitStack():
            obs, reward, success, failure = advance(b, a)
        peak = torch.maximum(peak, obs.abs())
        failed |= failure
        succeeded |= success
        total += reward
        if step == 19:
            active, _ = inventory(b)
            scalar_error = check_reference(b, paste)
            assert 0. < active[0]["airborne"] < active[0]["dose"]
            assert 0. < active[0]["retained"] < active[0]["dose"]
    s, err = inventory(b)
    report = dict(empty_mask_replay_steps=23, failed_lane_recovered=True, axis_responses=response, max_balance_error_ml=err, scalar_flow_error_m3_s=scalar_error,
                  dose_ml=(s["dose"]*1.e6).tolist(), retained_ml=(s["retained"]*1.e6).tolist(),
                  lost_ml=(s["spilled"]*1.e6).tolist(), peak_load_N=(peak[:, 11]*b.bed.target*b.bed.density*9.81).tolist(),
                  peak_contact_N=(peak[:, 5]*6.).tolist(), final_height_mm=(s["height"]*1000).tolist(),
                  final_span_mm=(s["span"]*1000).tolist(), reward=total.tolist(), success=success.tolist(),
                  any_success=succeeded.tolist(), any_failure=failed.tolist())
    print(json.dumps(report, allow_nan=False))
    assert torch.isfinite(peak).all() and torch.isfinite(total).all()
    assert success[0] and not failed[0] and peak[0, 5] > 0. and peak[0, 11] > .1
    assert not succeeded[1:8].any()
    assert np.all(s["dose"][1:4] == 0.)
    assert s["dose"][4] == capacity[4].item()
    np.testing.assert_allclose(s["dose"][5], s["dose"][0], rtol=1.e-4)
    assert s["spilled"][5] > .5*s["dose"][5] and failed[5]
    assert total[0] > total[1] and total[0] > total[5]
    if paste:
        assert s["span"][6] < s["span"][0] and obs[7, 22] < obs[0, 22]
        assert active[8]["dose"] < active[0]["dose"] and peak[0, 26] > 0.
    else:
        assert failed[6] and peak[6, 26] > .2 and obs[7, 2] > .9
        assert s["dose"][8] == 0. and peak[8, 2] > .5
    return report


def extent(x):
    return np.percentile(x, [0., 50., 100.]).tolist()


def timed(b):
    # Vary pad command by up to 1% in addition to seeded geometry offsets.
    scale = 1. - .01 * torch.arange(b.n, device=b.device) / max(1, b.n-1)

    def tick():
        a = b.nominal_actions()
        a[:, 0] *= scale
        return advance(b, a)

    start = time.perf_counter()
    b.reset()
    for _ in range(5):
        tick()
    b.reset()
    torch.cuda.synchronize(b.device)
    warmup = time.perf_counter() - start
    failed = torch.zeros(b.n, dtype=torch.bool, device=b.device)
    first = torch.full((b.n,), b.horizon, dtype=torch.int32, device=b.device)
    peak = torch.zeros_like(b.observe())
    total = torch.zeros(b.n, device=b.device)
    windows = []
    for window in np.array_split(np.arange(b.horizon), 6):
        torch.cuda.synchronize(b.device)
        start = time.perf_counter()
        for j in window:
            obs, reward, success, failure = tick()
            failed |= failure
            peak = torch.maximum(peak, obs.abs())
            first = torch.where(success & (first > int(j)), int(j), first)
            total += reward
        torch.cuda.synchronize(b.device)
        elapsed = time.perf_counter() - start
        windows.append(dict(end_step=int(j+1), elapsed_s=elapsed,
                            batch_ms=1000.*elapsed/len(window), world_steps_s=b.n*len(window)/elapsed,
                            retained_ml=extent(obs[:, 8].cpu().numpy() * b.bed.target * 1.e6),
                            successes=int(success.sum()), failures=int(failed.sum())))
    s, err = inventory(b)
    good = success & ~failed
    if not (torch.isfinite(peak).all() and torch.isfinite(total).all()
            and torch.all(peak[:, 9] > 0.) and torch.all(peak[:, 11] > 0.)):
        raise AssertionError("non-finite output or missing material motion")
    result = dict(warmup_s=warmup, windows=windows, successes=int(good.sum()),
                  failed_ids=(~good).nonzero().flatten().tolist(), first_success_step=extent(first.cpu().numpy()+1),
                  max_balance_error_ml=err, dose_ml=extent(s["dose"]*1.e6), retained_ml=extent(s["retained"]*1.e6),
                  lost_ml=extent(s["spilled"]*1.e6), span_mm=extent(s["span"]*1000.),
                  height_mm=extent(s["height"]*1000.), load_N=extent(s["load"]),
                  peak_airborne_ml=extent(peak[:, 9].cpu().numpy()*b.bed.target*1.e6),
                  peak_contact_N=extent(peak[:, 5].cpu().numpy()*6.), reward=extent(total.cpu().numpy()))
    if good.all():
        result.update(world_steps_s=extent([w["world_steps_s"] for w in windows]),
                      batch_ms=extent([w["batch_ms"] for w in windows]),
                      full_world_steps_s=b.n*b.horizon/sum(w["elapsed_s"] for w in windows))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("toothpaste", "dispense-soft-serve"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-envs", type=int)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    start = time.perf_counter()
    b = make(args.case, 10 if args.num_envs is None else args.num_envs, args.device)
    torch.cuda.synchronize(b.device)
    result = dict(case=args.case, worlds=b.n, horizon=b.horizon, dt=b.dt, setup_s=time.perf_counter()-start,
                  torch=torch.__version__, warp=wp.__version__, device=torch.cuda.get_device_name(b.device))
    if args.num_envs is None:
        result.update(controls(b, args.case == "toothpaste"))
    else:
        result.update(timed(b))
    result.update(warp_pool_peak_mib=wp.get_mempool_used_mem_high(b.wp_device)/2**20,
                  torch_peak_mib=torch.cuda.max_memory_allocated(b.device)/2**20)
    b.close()
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf8")
    if result.get("failed_ids"):
        raise SystemExit("not all nominal worlds succeeded")


if __name__ == "__main__":
    main()
