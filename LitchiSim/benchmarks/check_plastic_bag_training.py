"""Check independent loaded CUDA carriers or time a full 143-step batch."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import warp as wp
import yaml
from newton._src.geometry.kernels import triangle_closest_point

from demos.household.plastic_bag.carrier import carrier
from demos.household.plastic_bag.pattern import pattern
from demos.household.plastic_bag.training import TrainingBatch
from litchisim.engine.backend.custom.thin_film_vbd.sheet import rest_lengths


def check_pattern():
    cfg = yaml.safe_load(Path("configs/plastic_bag.yaml").read_text())
    fine = pattern(cfg["film"]["cell_m"])
    g = carrier(cfg)
    mass = g["mass"][:g["count"]].sum(dtype=np.float64)
    np.testing.assert_allclose(mass, g["area"] * cfg["film"]["areal_density_kg_m2"], rtol=1.e-7)
    np.testing.assert_allclose(g["mass"][g["count"]:].sum(), 3 * cfg["produce"]["mass_kg"])
    # Equality of elastic energy for uniform biaxial strain. Each link
    # occurs twice in the row-oriented matrix and once in the native grid.
    k = cfg["film"]["spring_ke_n_m"]
    native = k * np.square(list(rest_lengths(fine).values())).sum()
    adj = g["adj"].astype(np.float64)
    coarse = 0.5 * k * np.sum(adj[:, :, 1]**2 * adj[:, :, 2])
    np.testing.assert_allclose(coarse, native, rtol=2.e-4)
    bend = g["bend"]
    np.testing.assert_allclose(bend[:, :, 1].sum(axis=0), 0., atol=3.e-5)
    return dict(area_m2=g["area"], film_kg=float(mass), native_biaxial_j=float(native),
                coarse_biaxial_j=float(coarse), vertices=g["count"], triangles=len(g["triangles"]))


def check_reset(b):
    n = b.num_envs
    mask = torch.arange(n, device=b.device) % 2 == 1
    initial = b.observe()
    a = b.nominal_actions()
    a[1:, 0] = 0.2
    a[1:, 6] = 0.4
    a[1, 3] = -1.0
    with patch.object(wp.array, "numpy", side_effect=AssertionError("unexpected host read")):
        reward, success, failure = b.step(a)
        before = {key: getattr(b, key).clone() for key in b._initial}
        b.reset(mask)
    assert reward.shape == success.shape == failure.shape == (n,)
    assert reward.dtype == torch.float32 and success.dtype == failure.dtype == torch.bool
    assert initial.shape == (n, b.obs_dim) and initial.dtype == torch.float32
    assert all(t.device == b.device for t in (initial, reward, success, failure))
    assert failure[1] and not failure[0]
    for key, value in before.items():
        restored = getattr(b, key)
        assert torch.equal(restored[mask], b._initial[key][mask]), key
        assert torch.equal(restored[~mask], value[~mask]), key
    assert torch.equal(initial[mask], b.observe()[mask])
    b.step(b.nominal_actions())
    assert torch.equal(b.ticks, 2 - mask.long())
    neighbor = b.q[0].clone()
    b.reset()
    assert torch.equal(initial, b.observe())
    # Repeat with completely different neighbors including the released bag.
    b.step(b.nominal_actions())
    b.step(b.nominal_actions())
    assert torch.equal(neighbor, b.q[0])
    b.reset()


def check_controls(device):
    b = TrainingBatch(8, device)
    check_reset(b)
    # Give the eight interventions exactly the same initial condition.
    for key in (*b._initial, "start_x"):
        t = getattr(b, key)
        t[1:].copy_(t[:1].expand_as(t[1:]))
    lost, slip, rewards, passed, failed = [], [], [], [], []
    for i in range(b.horizon):
        a = b.nominal_actions()
        a[1].zero_()                  # stationary, 16 N
        a[4, 0::4].neg_()             # reverse horizontal travel
        a[5, 2::4].zero_()            # no lift
        if i >= 56:
            a[2, 3] = -1.0            # open left
            a[3, 3] = 0.5/16.0 - 1.0  # overload left
            a[6, 3::4] = -1.0         # drop both
            a[7, 7] = -1.0            # open right
        r, s, f = b.step(a)
        lost.append(b.released.clone())
        slip.append(b.slip.clone())
        rewards.append(r)
        passed.append(s)
        failed.append(f)
    lost = torch.stack(lost)
    slip = torch.stack(slip)
    flags = torch.stack(failed).any(dim=0)
    assert flags.tolist() == [False, False, True, True, False, False, True, True]
    assert lost[56, 2].tolist() == [1, 0] and lost[56, 7].tolist() == [0, 1]
    assert lost[56, 6].tolist() == [1, 1]
    assert not lost[56, 3, 0] and slip[56, 3, 0, 2] < -0.0001
    assert lost[-1, 3, 0] and not lost[-1, 3, 1]
    assert torch.count_nonzero(slip[:, 0]) == 0
    assert passed[-1][0] and not torch.stack(passed)[:, 1:].any()
    dx = b.fruit[:, :, 0].mean(dim=1) - b.start_x
    assert dx[0] > .185 and dx[4] < -.185 and dx[6].abs() < .1
    assert b.peak[0] > b.lift and b.peak[5] < .025 and b.peak[1] < .025
    assert torch.isfinite(b.observe()).all()
    assert torch.stack(rewards)[:, 0].sum() > torch.stack(rewards)[:, 1].sum()
    result = dict(transfer_m=dx.tolist(), clearance_m=b.peak.tolist(),
                  weak_slip_m=float(slip[56, 3, 0, 2]), weak_release_step=int(lost[:, 3, 0].argmax())+1)

    # Alter only the fruit inertia from the same loaded starting state.
    # Disable penalty contacts in a separate negative control. The hard
    # floor remains active, but the rising film cannot lift the fruit.
    loads = []
    gaps = []
    for factor in (0.5, 1.0, 1.5, None):
        b.reset()
        mass = torch.as_tensor(b.grid["mass"], device=b.device).clone()
        if factor is None:
            b.material.contact = 0.0
        else:
            mass[b.count:b.count+3].mul_(factor)
        b.material.mass = wp.from_torch(mass)
        held = []
        for i in range(54):
            b.step(b.nominal_actions())
            if 45 <= i < 51:
                held.append(b.demand.clone())
        loads.append(float(torch.stack(held).mean()))
        gaps.append(float(b._clearance().mean()))
    assert loads[0] < loads[1] < loads[2], loads
    assert gaps[0] > gaps[1] > gaps[2] > .085 and gaps[3] < .01, gaps
    result.update(held_demand_n=loads, suspended_gap_m=gaps)
    b.close()
    return result


@wp.kernel(enable_backward=False)
def _surface(q: wp.array2d(dtype=wp.vec3), triangles: wp.array(dtype=wp.vec3i),
             count: int, radii: wp.array(dtype=float), gap: wp.array(dtype=float)):
    """Check complete triangles against the analytic oblate skin."""
    e, i, f = wp.tid()
    abc = triangles[i]
    scale = wp.vec3(1., 1., 1./.94)
    a = wp.cw_mul(q[e, abc[0]], scale)
    b = wp.cw_mul(q[e, abc[1]], scale)
    c = wp.cw_mul(q[e, abc[2]], scale)
    p = wp.cw_mul(q[e, count+f], scale)
    point, barycentric, feature = triangle_closest_point(a, b, c, p)
    wp.atomic_min(gap, e, wp.length(point-p) - radii[f])


def verify(b, scale, endpoint):
    """Repeat the solve with all-frame geometric checks outside the timer."""
    g = b.grid
    n = b.num_envs
    b.reset()
    gap = torch.ones(n, device=b.device)
    tri = wp.array(g["triangles"], dtype=wp.vec3i, device=b._device)
    radius = wp.array(g["radii"], dtype=float, device=b._device)
    wp.synchronize_device(b._device)
    inputs = [wp.from_torch(b.q, dtype=wp.vec3), tri, b.count, radius, wp.from_torch(gap)]
    stream = wp.stream_from_torch(b.device)
    min_film, min_fruit = b.bottom.clone(), b._clearance()
    strain = b.strain.clone()
    bad = torch.zeros(n, dtype=torch.bool, device=b.device)
    complete = torch.zeros_like(bad)
    returns = torch.zeros(n, device=b.device)
    for i in range(b.horizon+1):
        if i:
            reward, complete, failed = b.step(b.nominal_actions()*scale)
            returns.add_(reward)
            bad |= failed | ~torch.isfinite(b.observe()).all(dim=1)
            min_film = torch.minimum(min_film, b.bottom)
            min_fruit = torch.minimum(min_fruit, b._clearance())
            strain = torch.maximum(strain, b.strain)
        wp.launch(_surface, dim=(n, len(tri), 3), inputs=inputs, stream=stream)
    assert torch.equal(endpoint, b.q)
    dx = b.fruit[:, :, 0].mean(dim=1) - b.start_x
    bad |= (~complete | (gap < 0.) | (min_film < -.0005) | (min_fruit < -.0005)
            | (strain > b.limit) | (b.peak < b.lift) | (dx < .75*b.travel)
            | ~torch.isfinite(returns))
    if n > 1:
        assert dx.max() - dx.min() > 1.e-4

    def extrema(t):
        return [float(t.min()), float(t.median()), float(t.max())]

    return dict(success=int(complete.sum()), failed_ids=bad.nonzero().flatten().tolist(),
                peak_clearance_m=extrema(b.peak), transfer_m=extrema(dx),
                suspended_distance_m=extrema(b.carried), final_bottom_m=extrema(b._clearance()),
                min_film_z_m=float(min_film.min()), min_fruit_z_m=float(min_fruit.min()),
                min_scaled_skin_gap_m=float(gap.min()), max_edge_strain=float(strain.max()),
                episode_return=extrema(returns), verified_frames=b.horizon+1)


def episode(device, n, report):
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    t = perf_counter()
    b = TrainingBatch(n, device)
    scale = torch.ones((n, 8), device=b.device)
    # Independent speed changes to the two x controls, world zero nominal.
    phase = torch.arange(n, device=b.device, dtype=torch.float32)/n
    scale[:, 0] -= .004 * phase
    scale[:, 4] += .004 * phase
    b.reset()
    torch.cuda.synchronize(device)
    setup_s = perf_counter()-t
    windows = []
    for steps in (23, 24, 24, 24, 24, 24):
        t = perf_counter()
        for _ in range(steps):
            b.step(b.nominal_actions()*scale)
            b.observe()
        torch.cuda.synchronize(device)
        windows.append(perf_counter()-t)
    wall = np.array(windows[1:])/24
    report.update(device=torch.cuda.get_device_name(device), torch=torch.__version__, warp=wp.__version__,
                  worlds=n, setup_including_preroll_s=setup_s, first_23_s=windows[0],
                  timed_24_s=windows[1:], wall_s_per_step=wall.tolist(), episode_s=sum(windows),
                  dt=b.dt, substeps=b.substeps, iterations=b.iterations,
                  peak_torch_bytes=torch.cuda.max_memory_allocated(device),
                  peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(device),
                  peak_warp_bytes=wp.get_mempool_used_mem_high(b._device))
    report["validation"] = verify(b, scale, b.q.clone())
    b.close()
    assert not report["validation"]["failed_ids"], "invalid episode, see report"
    report.update(world_steps_s=(n/wall).tolist(), median_world_steps_s=float(np.median(n/wall)),
                  median_batch_ms=float(1000*np.median(wall)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--episode", action="store_true")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = dict(passed=False)
    try:
        report["pattern"] = check_pattern()
        if args.episode:
            episode(args.device, args.num_envs, report)
        else:
            report["controls"] = check_controls(args.device)
        report["passed"] = True
    finally:
        text = json.dumps(report, indent=2, allow_nan=False)
        print(text)
        if args.output:
            args.output.write_text(text+"\n")


if __name__ == "__main__":
    main()
