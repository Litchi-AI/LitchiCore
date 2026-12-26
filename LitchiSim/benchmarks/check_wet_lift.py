"""Check CUDA joint opening against the 12-DOF reference used by the original lift."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
import yaml

from benchmarks.check_reynolds import Reference, boards, make
from demos.industrial.glue_two_boards.device_film import StripSolver
from demos.industrial.glue_two_boards.device_lift import PairSolver
from litchisim.engine.backend.custom.device import cuda_device


def _skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _yield_velocity(system, rhs, rows, capacity, dt):
    """Backward-Euler positive-opening Bingham traction with a 10 µm/s regularization."""
    eps = 1e-5
    free = np.linalg.solve(system, rhs)
    v = free.copy()

    for _ in range(48):
        speed = rows@v
        opening = np.maximum(speed, 0.)
        traction = capacity*opening/(eps+opening)
        residual = system@(v-free) + dt*rows.T@traction
        if np.max(np.abs(residual)) < 1e-7:
            return v, traction
        slope = capacity*(speed > 0.)*eps/(eps+opening)**2
        dv = np.linalg.solve(system + dt*(rows.T*slope)@rows, residual)
        # The directional derivative is monotone along a Newton step. Locate
        # its zero directly to avoid subtracting almost equal energies.
        ds = rows@dv
        linear = dv@system@(v-free)
        curvature = dv@system@dv
        def derivative(step):
            positive = np.maximum(speed-step*ds, 0.)
            return linear-step*curvature+dt*(ds*capacity)@(positive/(eps+positive))
        step = 1.
        if derivative(step) < 0.:
            lo, hi = 0., 1.
            for _ in range(16):
                mid = (lo+hi)/2
                if derivative(mid) > 0.:
                    lo = mid
                else:
                    hi = mid
            step = (lo+hi)/2
        v -= step*dv
    raise RuntimeError(f"wet film yield impulse residual {np.max(np.abs(residual)):.3g}")


def reference(f, p, volume):
    a, b = (Rotation.from_quat(np.roll(p[k], -1)) for k in ("qa", "qb"))
    rot = a.as_matrix().T
    d = p["pb"]-p["pa"]
    j = np.zeros((6, 12))
    j[:3, :3], j[:3, 3:6], j[:3, 6:9] = -rot, rot@_skew(d), rot
    j[3:, 3:6], j[3:, 9:] = -rot, rot
    mass = np.zeros((12, 12))
    free = np.zeros(12)
    for i, (key, r) in enumerate((("a", a), ("b", b))):
        tr, ang = slice(6*i, 6*i+3), slice(6*i+3, 6*i+6)
        v = p["v"+key]
        free[tr], free[ang] = v[:3], r.apply(v[3:])
        mass[tr, tr] = np.eye(3)*p["m"+key]
        m = r.as_matrix()
        mass[ang, ang] = m@np.diag(p["i"+key])@m.T
    f.volume[:] = volume
    f.edge_flux.fill(0.)
    k = f.resistance(f.c+rot@d, a.inv()*b, j@free, opening_pressure_pa=p["opening"])
    if f.yield_rows is None:
        return p["va"].copy(), p["vb"].copy(), np.zeros(3)
    rows, capacity = f.yield_rows
    dt = p["dt"]
    system = mass+dt*j.T@k@j
    rhs = mass@free+dt*j.T@f.bridge_wrench
    solved, traction = _yield_velocity(system, rhs, rows@j, capacity, dt)
    relative = j@solved
    f.advance(relative, dt)
    wrench = f.bridge_wrench-k@relative-rows.T@traction
    return (np.r_[solved[:3], a.inv().apply(solved[3:6])],
            np.r_[solved[6:9], b.inv().apply(solved[9:])], -a.apply(wrench[:3]))


def seed(f, pair, cfg):
    n = pair.film.worlds
    p, a, v, volume = boards(f, n)
    rng = np.random.default_rng(611)
    data = pair.inputs
    ra = Rotation.from_rotvec(.35*rng.normal(size=(n, 3)))
    rb = ra*Rotation.from_matrix(a)
    data["ma"] = np.linspace(.16, .19, n)
    data["mb"] = .172
    data["ia"], data["ib"] = [.00125, .00016, .0016], [.0012, .00014, .0014]
    data["opening"] = cfg["lift"]["opening_pressure_pa"]
    data["dt"] = cfg["sim"]["mj_dt"]
    data["pa"] = f.c+.1*rng.normal(size=(n, 3))
    data["pb"] = data["pa"]+ra.apply(p-f.c)
    data["qa"] = np.roll(ra.as_quat(), 1, axis=1)
    data["qb"] = np.roll(rb.as_quat(), 1, axis=1)
    data["va"] = .008*rng.normal(size=(n, 6))
    data["vb"] = v
    data["vb"][:, :3] = ra.apply(v[:, :3])
    volume[::3] *= 6.
    pair.pairs.assign(data)
    pair.film.volume.assign(volume)
    return volume


def measure(cfg, n, device, control=False):
    f = make(cfg, Reference)
    s = StripSolver(f, n, device)
    pair = PairSolver(s)
    volume = seed(f, pair, cfg)
    if control:
        volume[0].fill(0.)
        pair.inputs["pb"][1, 0] += 1.
        for i in (2, 3):
            p = pair.inputs[i]
            p["qa"] = p["qb"] = [1., 0., 0., 0.]
            p["pb"] = p["pa"]+np.array([0., 0., f.ha[2]+f.hb[2]])
            p["va"] = 0.
            p["vb"] = [0., 0., .003 if i == 2 else -.003, 0., 0., 0.]
        pair.pairs.assign(pair.inputs)
        s.volume.assign(volume)
    pair.step()
    wp.synchronize_device(device)
    result = pair.measure().copy()
    flux = s.flux.numpy()
    if control:
        assert not np.any(result["active"][:2]) and np.all(result["active"][2:])
    else:
        assert result["active"].all()
    assert np.max(result["residual"]) < 1.e-7
    error = np.zeros(3)
    for i in (range(n) if control else sorted({0, n//3, n//2, n-1})):
        lower, upper, force = reference(f, pair.inputs[i], volume[i])
        expected = np.r_[lower, upper]
        actual = np.r_[result["lower"][i], result["upper"][i]]
        error = np.maximum(error, [abs(actual-expected).max(), abs(result["force"][i]-force).max(),
                                   abs(flux[i]-f.edge_flux).max()])
        np.testing.assert_allclose(actual, expected, atol=5.e-9, rtol=1.e-8)
        np.testing.assert_allclose(result["force"][i], force, atol=1.e-7, rtol=1.e-8)
        np.testing.assert_allclose(flux[i], f.edge_flux, atol=1.e-15, rtol=1.e-8)
    # Linear and angular momentum about the LOWER centre. Inertias
    # and angular speeds use each body's local frame.
    a, b = (Rotation.from_quat(np.roll(pair.inputs[k], -1, axis=1)) for k in ("qa", "qb"))
    da, db = result["lower"]-pair.inputs["va"], result["upper"]-pair.inputs["vb"]
    j = pair.inputs["mb"][:, None]*db[:, :3]
    dp = j+pair.inputs["ma"][:, None]*da[:, :3]
    dl = a.apply(da[:, 3:]*pair.inputs["ia"])+b.apply(db[:, 3:]*pair.inputs["ib"])
    dl += np.cross(pair.inputs["pb"]-pair.inputs["pa"], j)
    assert np.max(np.abs(dp)) < 1.e-12 and np.max(np.abs(dl)) < 1.e-12
    stats = dict(worlds=n, velocity_error=error[0], force_error=error[1], flux_error=error[2],
                 max_iterations=int(result["steps"].max()), momentum_error=float(abs(dp).max()),
                 angular_momentum_error=float(abs(dl).max()), residual=float(result["residual"].max()))
    if control:
        s.reset()
        pair.step()
        assert not np.any(pair.measure()["active"])
        np.testing.assert_array_equal(s.flux.numpy(), 0.)
        # Only this pair may respond after restoring its volume.
        volume[:5].fill(0.)
        volume[6:].fill(0.)
        s.volume.assign(volume)
        pair.step()
        restored = pair.measure()
        np.testing.assert_array_equal(np.flatnonzero(restored["active"]), [5])
        np.testing.assert_allclose(restored["lower"][5], result["lower"][5], atol=1.e-14, rtol=0.)
        return stats
    count = 32 if n < 512 else 8
    for _ in range(3):
        pair.step()
    wp.synchronize_device(device)
    windows = []
    for _ in range(5):
        begin = time.perf_counter()
        for _ in range(count):
            pair.step()
        wp.synchronize_device(device)
        windows.append(time.perf_counter()-begin)
    assert pair.measure()["active"].all()
    np.testing.assert_allclose(s.flux.numpy(), flux*(4+count*5), atol=1.e-15)
    return dict(**stats, strips=f.n, window=count, windows_s=windows,
                median_env_steps_s=n*count/np.median(windows), median_batch_ms=1.e3*np.median(windows)/count,
                peak_warp_pool_bytes=wp.get_mempool_used_mem_high(device))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/glue_two_boards.yaml").read_text())
    dev = cuda_device(options.device)
    with wp.ScopedDevice(dev):
        result = dict(device=dev.name, scope="Free wet pair at independent boundary states, including pressure, "
                      "nonlinear yield impulse and flux. Excludes robot contact and MPM.",
                      control=measure(cfg, 29, dev, control=True))
        print(result, flush=True)
        for n in (1, 64, 512, 4096):
            result[str(n)] = measure(cfg, n, dev)
            print(n, result[str(n)], flush=True)
    if options.output is not None:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("PASS free wet pair")
