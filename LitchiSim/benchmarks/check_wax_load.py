"""Verify measured wax-apple cutting reactions and the MuJoCo force path."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
import yaml

from demos.food.wax_apple_cut.cutting_load import CuttingLoad


def analytic(device):
    """Pure translation, withdrawal, co-motion, lateral slip, rotation and bounds."""
    n, dt, steps = 8, .005, 4
    m = SimpleNamespace(body_com=wp.zeros(2*n, dtype=wp.vec3, device=device),
                        body_inv_mass=wp.full(2*n, 10., dtype=float, device=device),
                        body_inv_inertia=wp.array(
                            np.tile(1000.*np.eye(3), (2*n, 1, 1)), dtype=wp.mat33, device=device))
    r = SimpleNamespace(n=n, device=device, model=m, stride=2, fruit=0, tool=1, dt=dt, steps=steps)
    grid = SimpleNamespace(spacing=.001, origin=wp.vec3(.01, 0., 0.))
    load = CuttingLoad(r, grid, wp.vec3d(), .0018, dict(cutting_energy_j_m2=8.))
    ids = wp.array(np.arange(n), dtype=wp.int64, device=device)
    load.reset(ids)
    c = load.state
    samples = np.zeros((n, 4), np.int32)
    samples[:, 0] = 60
    samples[6, 0] = 0
    c.removal.assign(samples)
    energy = np.full(n, 8., np.float32)
    energy[7] = 1.e6
    c.energy.assign(energy)
    edges = np.zeros((n, 2, 2, 3), np.float32)
    edges[:, :, :, 0] = .01
    edges[:, :, 1, 1] = .03
    edges[:, 0, :, 2] = -.001
    load.prepare(wp.array(edges, dtype=wp.vec3, device=device))
    pose = np.zeros((n*2, 7), np.float32)
    pose[:, 6] = 1.
    pose[1::2, 0] = .02
    v = np.zeros((n*2, 6), np.float32)
    v[:, 2] = .02
    v[1::2, 2] += [.2, -.2, 0., 0., 0., .2, .2, .2]
    v[7, 0] = .2
    v[9, 4] = 20.  # Pure angular approach at the offset contact.
    s = SimpleNamespace(body_q=wp.array(pose, dtype=wp.transform, device=device),
                        body_qd=wp.array(v, dtype=wp.spatial_vector, device=device),
                        body_f=wp.zeros(n*2, dtype=wp.spatial_vector, device=device))
    load.apply(s, wp.array(np.arange(n) == 5, dtype=int, device=device))
    w = s.body_f.numpy().reshape(n, 2, 6)
    force = 8.*60*.001**3 / (.0036*dt*np.hypot(.2, .002))
    cap = .2 / ((20. + 2.*.01**2*1000.) * dt/steps)
    expected = np.array([force, 0., 0., 0., force, 0., 0., cap])
    np.testing.assert_allclose(w[:, 0, 2], expected, rtol=2.e-6)
    np.testing.assert_array_equal(w[:, 0, :3], -w[:, 1, :3])
    np.testing.assert_allclose(w[:, :, 4], np.repeat(-.01*expected[:, None], 2, axis=1), rtol=2.e-6)
    np.testing.assert_array_equal(w[:, :, [0, 1, 3, 5]], 0.)
    np.testing.assert_allclose(c.work.numpy(), expected * .2 * dt/steps, rtol=2.e-6)
    load.reset(ids[:1])
    assert c.work.numpy()[0] == 0. and c.work.numpy()[4] > 0.
    print("PASS analytic work, effective mass, torque, rotation, miss and reset", flush=True)


def compare(out, device):
    """Identical solved pickup. Change only fracture energy in the paired cut."""
    from demos.food.wax_apple_cut.rl_backend import make_wax_apple_cut_backend

    cfg = yaml.safe_load(Path("configs/wax_apple_cut.yaml").read_text())
    cfg["contact"]["cache_dir"] = str(out.parent / "contact-cache")
    cfg_path = out.with_suffix(".yaml")
    cfg_path.write_text(yaml.safe_dump(cfg))
    b = make_wax_apple_cut_backend(cfg_path, device=device, num_envs=4)
    r, c = b.rigid, b.cutting.state
    # World 1 disables the reaction. World 2 repeats this reference to
    # measure numerical variability. World 3 retracts with normal material.
    energy = c.energy.numpy().copy()
    energy[1:3] = 0.
    c.energy.assign(energy)
    cmd = np.array([[-.0025, 0., -.087]]*3 + [[0., 0., .017]], np.float32)
    b.set_knife_velocity(cmd)
    initial = r.a.body_q.numpy().reshape(4, r.stride, 7)
    assert np.array_equal(initial, np.broadcast_to(initial[0], initial.shape))
    ids = np.arange(4)[:, None]*r.stride + np.array([r.fruit, r.tool])
    mapping = r.solver.mjc_body_to_newton.numpy()
    matches = mapping[:, None, :] == ids[:, :, None]
    assert (matches.sum(2) == 1).all()
    mjids = matches.argmax(2)
    com = r.model.body_com.numpy()[ids]
    previous = np.zeros(4, int)
    rows = []
    peaks = np.zeros(4)
    try:
        for step in range(254):
            point = c.point.numpy().copy()
            budget = c.power.numpy().copy() * b.physics_dt
            work = c.work.numpy().copy()
            b.step()
            wp.synchronize_device(device)
            # The last contact step consumed state b. Both state buffers
            # and the applied wrench remain observable until the next step.
            w = c.wrench.numpy()
            mj = r.solver.mjw_data.xfrc_applied.numpy()[np.arange(4)[:, None], mjids]
            np.testing.assert_array_equal(mj, w)
            np.testing.assert_array_equal(r.b.body_f.numpy()[ids], w)
            np.testing.assert_array_equal(w[:, 0, :3], -w[:, 1, :3])
            pre = r.b.body_q.numpy()[ids]
            rot = Rotation.from_quat(pre[:, :, 3:].reshape(-1, 4))
            x = pre[:, :, :3] + rot.apply(com.reshape(-1, 3)).reshape(4, 2, 3)
            p = pre[:, 0, :3] + Rotation.from_quat(pre[:, 0, 3:]).apply(point)
            tau = np.cross(p[:, None] - x, w[:, :, :3])
            np.testing.assert_allclose(w[:, :, 3:], tau, atol=1.e-7)
            error = np.linalg.norm((np.cross(x, w[:, :, :3]) + w[:, :, 3:]).sum(1), axis=1)
            power = np.sum(r.b.body_qd.numpy()[ids]*w, axis=(1, 2))
            delta = c.work.numpy() - work
            assert np.all(delta >= -1.e-8) and np.all(delta <= budget + 1.e-8)
            assert np.all(power <= 1.e-7)
            removed = b.sweeps.removed.numpy()
            np.testing.assert_array_equal(removed - previous, c.removal.numpy()[:, 0])
            previous = removed.copy()
            peaks = np.maximum(peaks, [error.max(), power.max(), np.linalg.norm(w[:, 1, 3:], axis=1).max(),
                                       np.linalg.norm(w[:, 1, :3], axis=1).max()])
            rows.append(dict(pose=r.a.body_q.numpy()[ids], wrench=w.copy(), signed_power_w=power,
                             measured_loads=r.loads.numpy().reshape(4, 12, 4).copy(),
                             budget_j=budget, work_j=c.work.numpy().copy(), removed=previous,
                             separation=b.m.separated.numpy().copy()))
            if np.all(rows[-1]["separation"][:3]):
                break
        data = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
        np.savez_compressed(out.with_suffix(".npz"), **data)
        signal = b.read_signals()
        poses = data["pose"][..., :3]
        def drift(a, ref):
            return (1.e3*np.linalg.norm(poses[:, a] - poses[:, ref], axis=-1)).max(axis=0).tolist()
        result = dict(
            worlds=["response", "zero", "repeat_zero", "withdrawal"], commands_m_s=cmd.tolist(),
            energy_j_m2=energy.tolist(), ticks=len(rows), removed=previous.tolist(),
            work_j=data["work_j"][-1].tolist(), available_j=data["budget_j"].sum(0).tolist(),
            peak_force_n=c.peak.numpy().tolist(), peak_knife_moment_nm=peaks[2],
            angular_residual_nm=peaks[0], max_positive_power_w=peaks[1],
            response_delta_fruit_knife_mm=drift(0, 1), repeat_delta_fruit_knife_mm=drift(2, 1),
            palm_force_peak_difference_n=float(np.max(np.linalg.norm(
                data["measured_loads"][:, 0, 10, :3] - data["measured_loads"][:, 1, 10, :3], axis=1))),
            first_cut=[np.flatnonzero(x > 0).tolist()[:1] for x in data["removed"].T],
            successful=signal["success"].tolist(), invalid=signal["invalid_physics"].tolist(),
            overflow=r.overflow.numpy().tolist(), warp_peak_bytes=wp.get_mempool_used_mem_high(device))
        out.write_text(json.dumps(result, indent=2))
        print(result, flush=True)
        assert peaks[2] > 0. and peaks[3] > 0. and peaks[0] < 1.e-6
        assert result["work_j"][0] > 0. and not any(result["work_j"][1:])
        assert not result["removed"][-1] and not any(result["invalid"])
        assert result["successful"] == [1., 1., 1., 0.]
        b.reset([1])
        assert c.work.numpy()[0] == result["work_j"][0]
        b.reset([0])
        assert c.work.numpy()[0] == 0. and c.power.numpy()[0] == 0. and c.peak.numpy()[0] == 0.
        assert not c.removal.numpy()[0].any() and not c.wrench.numpy()[0].any()
    finally:
        b.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    wp.init()
    analytic(args.device)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        compare(args.output.resolve(), args.device)
