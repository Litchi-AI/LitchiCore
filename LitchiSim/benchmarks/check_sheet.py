"""Benchmark simultaneous uncut coupons and audit a live contact response.

These columns share one material mesh. Cuts, hand controls and changes to
connectivity are exercised separately in the native scissors episode.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation
import torch
import yaml

from demos.industrial.scissors_cutting.sheet import ElasticSheet


def reference(sheet, x, v):
    """Independent CPU oracle used only after timing the CUDA trials."""
    weights = sheet.mass / sheet.mass.sum()
    center = weights @ x
    local = x - center
    predicted = local + sheet.h*v*np.exp(-sheet.h*sheet.cfg.get('velocity_damping_s', .5))
    predicted[:, 2] -= 9.81*sheet.h**2
    local[sheet.fixed] = sheet.rest_world(sheet.uv[sheet.fixed]) - center
    base = (sheet.inertial @ predicted)[sheet.free] - sheet.fixed_matrix @ local[sheet.fixed]
    factor = splu(sheet.free_matrix)
    for _ in range(int(sheet.cfg.get("elastic_iterations", 5))):
        d = local[sheet.edges[:, 1]] - local[sheet.edges[:, 0]]
        direction = d / np.linalg.norm(d, axis=1, keepdims=True).clip(min=1e-15)
        local[sheet.free] = factor.solve(base + (sheet.rhs_edges @ direction)[sheet.free])
    return local + center


def trial(sheet, n, repeats):
    op = sheet.state.op
    ids = torch.linspace(-1., 1., n, dtype=torch.float64, device=op.device)
    x = sheet.state.x[:, None].expand(-1, n, -1).contiguous()
    v = torch.zeros_like(x)
    v[op.free, :, 2] = ids[None, :] * .02
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        y = op.elastic(x, v)[0]
    torch.cuda.synchronize()
    windows = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(repeats):
            y = op.elastic(x, v)[0]
        torch.cuda.synchronize()
        windows.append(time.perf_counter() - start)
    peak = torch.cuda.max_memory_allocated()
    if not torch.isfinite(y).all() or not y.is_cuda:
        raise AssertionError("nonfinite or misplaced response")
    probe = y[int(sheet.free[0]), :, 2]
    if len(torch.unique(probe)) != n:
        raise AssertionError("world responses are not independent")
    worst = 0.
    for i in sorted({0, n//2, n-1}):
        ref = reference(sheet, x[:, i].cpu().numpy(), v[:, i].cpu().numpy())
        err = np.abs(y[:, i].cpu().numpy() - ref).max()
        worst = max(worst, float(err))
    if worst >= 2e-8:
        raise AssertionError(worst)
    result = dict(num_envs=n, vertices=len(sheet.uv), iterations=op.iterations, repeats=repeats,
                  windows_s=windows, median_env_steps_s=n*repeats / float(np.median(windows)),
                  peak_torch_bytes=peak, max_position_error_m=worst, independent=True)
    print(result)
    return result


def contacts(sheet):
    s = sheet.state
    op = s.op
    ids = op.free[::7]
    k = sheet.cfg["contact_stiffness_N_m"]
    goal = s.x.index_select(0, ids)[:, 2] + 1.e-5
    original = s.x.clone()
    s.project_floor(ids, goal, k)
    y = s.x.clone()
    s.x = original.clone()
    s.project_floor(ids, goal, k)
    torch.testing.assert_close(s.x, y, rtol=0., atol=1.e-12)
    s.x = original.clone()
    normal = torch.zeros((len(ids), 3), device=op.device, dtype=original.dtype)
    normal[:, 2] = 1.
    reaction = s.project_contacts(ids, normal, goal, k, ids)[:, 2]
    penalty = k * (goal - s.x[ids, 2]).clamp_min(0.)
    torch.testing.assert_close(reaction, penalty, rtol=0., atol=2.e-8)
    if int(s.status) or not (reaction > 0).any():
        raise AssertionError("missing or singular response")
    return float((reaction - penalty).abs().max())


def contact_sequence(sheet):
    """Exercise changes in membership and the empty-set retry on the same CUDA state."""
    state = sheet.state
    op = state.op
    k = sheet.cfg["contact_stiffness_N_m"]
    original = state.x.clone()
    ids = op.free[::13]
    keys = torch.arange(len(ids), device=op.device)
    normal = original.new_zeros(len(ids), 3)
    normal[:, 2] = 1.
    # Reversing the order tests key matching independently of rank.
    state.active_keys = None
    maximum = 0.
    for i in range(5):
        state.x = original.clone()
        q = ids.flip(0) if i % 2 else ids
        tags = keys.flip(0) if i % 2 else keys
        base = state.x.index_select(0, q)[:, 2]
        depths = torch.full_like(base, 1.e-5 if i != 1 else -2.e-5)
        if i >= 2:
            depths[tags % 3 == i - 2] = -2.e-5
        goal = base + depths
        f = state.project_contacts(q, normal, goal, k, tags)[:, 2]
        expected = k * (goal - state.x.index_select(0, q)[:, 2]).clamp_min(0.)
        error = float(torch.max(torch.abs(f - expected)))
        maximum = max(maximum, error)
        if int(state.status) or not torch.isfinite(f).all() or error > 2.e-8 or (f < 0.).any():
            raise AssertionError((i, error))
        if i == 1 and (f.any() or not torch.equal(state.x, original)):
            raise AssertionError("inactive constraints retained a reaction")
        if i != 1 and not (f > 0.).any():
            raise AssertionError("penetration did not produce a reaction")
    state.x = original
    state.active_keys = None
    return maximum


def check_support_levels(device):
    """Check double-precision contact decisions around both supporting surfaces."""
    import warp as wp
    from demos.industrial.scissors_cutting.device_contact import _floor_candidates

    # Include both edges and their adjacent float64 neighbours. Heights at
    # exact tangency must not generate a reaction.
    xs = [.11, .61, np.nextafter(.11, -np.inf), np.nextafter(.61, np.inf), .2]
    ys = [-.35, .35, np.nextafter(-.35, -np.inf), np.nextafter(.35, np.inf), .01]
    radius, skin = .0001, .000005
    points, dirs, expected = [], [], []
    for x in xs:
        for y in ys:
            for normal_z in (-1., 0., .5):
                level = .325 if .11 <= x <= .61 and abs(y) <= .35 else -.01
                level += radius * abs(normal_z)
                level += skin
                for z in (np.nextafter(level, -np.inf), level, np.nextafter(level, np.inf)):
                    points.append((x, y, z))
                    dirs.append((np.sqrt(1. - normal_z**2), 0., normal_z))
                    expected.append((level, z < level))
    wp.init()
    with wp.ScopedDevice(device), torch.cuda.stream(wp.stream_to_torch(wp.get_stream(device))):
        p = torch.as_tensor(points, device=str(device), dtype=torch.float64)
        n = torch.as_tensor(dirs, device=p.device, dtype=p.dtype)
        free = torch.arange(len(p)-1, -1, -1, device=p.device)
        levels, hit = _floor_candidates(p, n, free, radius, skin)
        np.testing.assert_array_equal(levels.cpu().numpy(), np.array(expected[::-1])[:, 0])
        np.testing.assert_array_equal(hit.cpu().numpy(), np.array(expected[::-1])[:, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--envs", type=int, nargs="+", default=[1, 64, 512, 4096])
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.envs) < 1 or args.repeats < 1:
        parser.error("positive sizes required")
    torch.cuda.set_device(args.device)
    cfg = yaml.safe_load(Path("configs/scissors_cutting.yaml").read_text())
    m = cfg["material"]
    center = np.array(cfg["scissors"]["pivot_position"]) + m["center_from_pivot_m"]
    orientation = Rotation.from_euler("xyz", m["euler_deg"], degrees=True).as_matrix()
    sheet = ElasticSheet(m, center, orientation, cfg["sim"]["dt"]/cfg["sim"]["substeps"], device=args.device)
    report = dict(scope="uncut five-iteration elastic response only", device=torch.cuda.get_device_name(),
                  results=[trial(sheet, n, args.repeats) for n in args.envs],
                  contact_error_N=contacts(sheet), sequence_error_N=contact_sequence(sheet))
    check_support_levels(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("PASS elastic and contact response")


if __name__ == "__main__":
    main()
