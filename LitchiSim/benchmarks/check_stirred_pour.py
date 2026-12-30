"""Exercise the full CUDA stirred contact scene and its physical boundary."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from demos.laboratory.thermal_partial_pour.scene import build
from demos.laboratory.thermal_partial_pour.stirred import _impulses, _reaction


def check_wrench(device):
    """Two offset impulses, a static collider and a paddle in two overlapping worlds."""
    with wp.ScopedDevice(device):
        impulses = wp.array([(0., 0., -2.), (1., 0., 0.), (0., 0., 9.), (0., 0., 5.)], dtype=wp.vec3)
        points = wp.array([(1., 1., 0.), (1., 1., 0.), (0., 0., 0.), (0., 0., 0.)], dtype=wp.vec3)
        ids = wp.array([0, 1, 2, 3], dtype=int)
        bodies = wp.array([0, 2, -1, 1], dtype=int)
        com = wp.array(np.array([[[1., 0., 0.]], [[1., 0., 0.]]]), dtype=wp.vec3)
        linear = wp.zeros(2, dtype=wp.vec3d)
        moment = wp.zeros_like(linear)
        applied = wp.zeros((2, 1), dtype=wp.spatial_vector)
        result = wp.zeros(2, dtype=wp.spatial_vector)
        peak = wp.zeros(2, dtype=wp.vec2)
        wp.launch(_impulses, 4, inputs=[impulses, points, ids, bodies, 2, 0, com, 0, linear, moment])
        wp.launch(_reaction, 2, inputs=[linear, moment, .25, 0, applied, result, peak])
        reference = [[0., 0., -8., -8., 0., 0.], [4., 0., 0., 0., 0., -4.]]
        np.testing.assert_array_equal(result.numpy(), reference)
        np.testing.assert_array_equal(applied.numpy()[:, 0], reference)


_assign = wp.array.assign
_copy = wp.copy


def _device_assign(dst, src):
    # Native MPM uses assign for CUDA particle buffers, including self copies.
    if not isinstance(src, wp.array) or not src.device.is_cuda or not dst.device.is_cuda:
        raise AssertionError("host assignment during physics")
    return _assign(dst, src)


def _device_copy(dest, src, *args, **kwargs):
    if not dest.device.is_cuda or not src.device.is_cuda:
        raise AssertionError("host transfer during physics")
    return _copy(dest, src, *args, **kwargs)


def check_single_reset(runtime):
    """Catch lattice impulses and GIMP stress history surviving an episode."""
    p = runtime.readout
    state = p.solver._last_step_data
    fields = [f.dof_values for f in (state.ws_impulse_field, state.ws_stress_field) if f is not None]
    if getattr(state, "impulse_values", None) is not None:
        fields.append(state.impulse_values)
    if getattr(state, "gimp_stress", None) is not None:
        fields.append(state.gimp_stress[1])
    before = [value.numpy().copy() for value in fields]
    assert any(np.any(x) for x in before)
    mask = wp.zeros(1, dtype=bool, device=p.device)
    runtime.reset(mask)
    for value, old in zip(fields, before, strict=True):
        np.testing.assert_array_equal(value.numpy(), old)
    mask.fill_(True)
    with (
        patch.object(wp.array, "numpy", side_effect=AssertionError("host reset read")),
        patch.object(wp.array, "assign", _device_assign),
        patch.object(wp, "copy", _device_copy),
    ):
        runtime.reset(mask)
    for value in fields:
        np.testing.assert_array_equal(value.numpy(), 0.)
    np.testing.assert_array_equal(p.reaction.numpy(), 0.)
    np.testing.assert_array_equal(p.clock.numpy(), 0)


def check_selected(setup, peers):
    r = setup.runtime_backend
    p = r.readout
    h = p.hand_motion
    d = h.rigid.data
    a = r.device_accounting
    n = p.num_envs
    held_tick = h.tick.numpy()[0]
    selected = peers.numpy()
    entries = (
        h.tick, h.err, h.poses, h.stats, h.loads, h.override, d.qpos, d.qvel, d.ctrl, d.xfrc_applied,
        d.qacc_warmstart, p.reaction, p.clock, p.state().body_q, p.state().particle_q,
        p.state().particle_qd, p.state().mpm.particle_qd_grad, p.thermal_sensor.temperature,
        a.sums, a.since, a.history, a.camera,
    )
    before = [v.numpy().reshape(n, -1).copy() for v in entries]
    assert a.history.numpy()[0].max() > a.wall.ambient
    np.testing.assert_array_equal(a.wall.wall_device.numpy(), a.camera.numpy()[:2])
    np.testing.assert_array_equal(a.wall.wall, a.history.numpy()[:2])
    with (
        patch.object(wp.array, "numpy", side_effect=AssertionError("host reset read")),
        patch.object(wp.array, "assign", _device_assign),
        patch.object(wp, "copy", _device_copy),
    ):
        r.reset(peers)
    for old, field in zip(before, entries, strict=True):
        np.testing.assert_array_equal(old[~selected], field.numpy().reshape(n, -1)[~selected])
    for home, live, stride in r._reset_selected.rows:
        np.testing.assert_array_equal(
            home.numpy().reshape(n, -1)[selected], live.numpy().reshape(n, -1)[selected],
        )
    np.testing.assert_array_equal(d.xfrc_applied.numpy()[selected], 0.)
    np.testing.assert_array_equal(p.state().mpm.particle_qd_grad.numpy().reshape(n, -1)[selected], 0.)
    setup.step(r.time_s, {})
    np.testing.assert_array_equal(h.tick.numpy(), np.where(selected, 0, held_tick) + 16)
    assert np.isfinite(p.reaction.numpy()).all()
    # Reset the displayed world as a separate operation.
    r.reset(wp.array(~selected, dtype=bool, device=p.device))
    np.testing.assert_array_equal(h.tick.numpy(), np.where(selected, 16, 0))
    np.testing.assert_array_equal(a.wall.wall, a.wall.ambient)
    np.testing.assert_array_equal(h.history.numpy()[1:], 0.)
    p.parallel.validate()
    p.thermal_sensor.validate()
    h.rigid.validate()
    a.validate()


def run(args):
    config = yaml.safe_load(Path("configs/thermal_partial_pour_stirred.yaml").read_text())
    sim = config["sim"]
    n = args.num_envs
    sim.update(device=args.device, num_envs=n)
    if args.steps:
        sim["duration"] = args.steps * sim["dt"]
    steps = round(sim["duration"] / sim["dt"])
    start = perf_counter()
    setup = build(config)
    r = setup.runtime_backend
    p = r.readout
    h = p.hand_motion
    device = p.device
    wp.synchronize_device(device)
    report = dict(worlds=n, steps=steps, setup_s=perf_counter() - start, device=device.name,
                  particles_per_world=p.width, initial_source_kg=r.accounting.initial_source_mass)
    origin = np.asarray(config["motion"]["offset_zup"])
    goals = np.zeros((n, 5), dtype=np.float32)
    goals[:, :3] = origin + [0., 0., .129]
    goals[:, 0] += np.linspace(0., .004, n)
    action = wp.array(goals, device=device)
    peers = wp.array(np.arange(n) > 0, device=device)
    try:
        home = h.rigid.data.qpos.numpy().copy()
        initial = p.state().particle_q.numpy().copy()
        if args.control:
            assert steps < 8 * 60
            thermal_home = r.observe_device()["temperature_c"].numpy().copy()
            r.set_action(action, peers)
        samples = []
        for i in range(steps):
            # Instrument Python-visible transfers only in check mode. Keep
            # timing windows free from explicit state observations.
            if args.control and i in (0, 2):
                with (
                    patch.object(wp.array, "numpy", side_effect=AssertionError("host read")),
                    patch.object(wp.array, "assign", _device_assign),
                    patch.object(wp, "copy", _device_copy),
                    patch.object(wp, "synchronize_device", side_effect=AssertionError("device sync")),
                ):
                    setup.step(i * setup.dt, {})
            else:
                setup.step(i * setup.dt, {})
            if i < 2 or (i + 1) % args.every == 0 or i == steps - 1:
                wp.synchronize_device(device)
                wrench = p.reaction.numpy()
                q = h.rigid.data.qpos.numpy()
                poses = p.state().body_q.numpy().reshape(n, p.bodies, 7)[:, p.source_cup_body]
                np.testing.assert_allclose(poses[:, :3], q[:, :3], rtol=0., atol=2.e-6)
                np.testing.assert_allclose(abs(np.sum(poses[:, 3:] * q[:, [4, 5, 6, 3]], axis=1)),
                                           1., rtol=0., atol=2.e-6)
                np.testing.assert_array_equal(h.rigid.data.xfrc_applied.numpy()[:, h.b], wrench)
                if 6 <= i + 1 <= 12:
                    # The cup is seated. Its water load and handle offset
                    # must agree with the known hydrostatic limit after settling.
                    weight = r.accounting.initial_source_mass * 9.81
                    np.testing.assert_allclose(wrench[:, 2], -weight, rtol=.08)
                    arm = h.rigid.data.xipos.numpy()[:, h.b, 1] - poses[:, 1]
                    np.testing.assert_allclose(wrench[:, 3], weight * arm, rtol=.08)
                sample = dict(tick=i + 1, elapsed_s=perf_counter() - start,
                              xyz=poses[0, :3].tolist(), force_torque=wrench[0].tolist())
                samples.append(sample)
                print(sample, flush=True)
        report.update(
            samples=samples, physics=p.numerical_diagnostics(),
            measured_wall_s=perf_counter() - start - report["setup_s"],
            first_world=r.device_accounting.snapshots()[0],
            warp_peak_bytes=wp.get_mempool_used_mem_high(device),
        )
        np.testing.assert_array_equal(h.tick.numpy(), round(steps * setup.dt * 960))
        np.testing.assert_array_equal(p.clock.numpy(), steps * sim["substeps"])
        if steps >= 6:
            assert p.peak.numpy()[:, 0].min() > 0.
            assert p.peak.numpy()[:, 1].min() > 0.
        setup.verify()
        report["grip"] = h.report
        if args.control:
            if n == 1:
                check_single_reset(r)
            else:
                assert np.linalg.norm(q[0] - q[-1]) > 1.e-7
                check_selected(setup, peers)
            report["selected_reset"] = True
            with (
                patch.object(wp.array, "numpy", side_effect=AssertionError("host reset read")),
                patch.object(wp.array, "assign", _device_assign),
                patch.object(wp, "copy", _device_copy),
            ):
                r.reset()
            np.testing.assert_array_equal(h.rigid.data.qpos.numpy(), home)
            np.testing.assert_array_equal(p.state().particle_q.numpy(), initial)
            np.testing.assert_array_equal(p.reaction.numpy(), 0.)
            np.testing.assert_array_equal(p.clock.numpy(), 0)
            np.testing.assert_array_equal(h.override.numpy(), False)
            a = r.device_accounting
            np.testing.assert_array_equal(a.history.numpy(), a.wall.ambient)
            np.testing.assert_array_equal(a.camera.numpy(), np.float32(a.wall.ambient))
            np.testing.assert_array_equal(r.observe_device()["temperature_c"].numpy(), thermal_home)
            setup.step(0., {"action": action, "action_mask": peers})
            np.testing.assert_array_equal(p.clock.numpy(), sim["substeps"])
            np.testing.assert_array_equal(h.override.numpy(), np.arange(n) > 0)
            report["reset"] = True
        report["valid"] = True
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        if args.output:
            args.output.write_text(json.dumps(report, indent=2, default=float))
        setup.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=12, help="0 for a complete episode")
    parser.add_argument("--every", type=int, default=6)
    parser.add_argument("--control", action="store_true", help="check reset and use open-hand peers in batched runs")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--wrench-only", action="store_true")
    args = parser.parse_args()
    if min(args.num_envs, args.every) <= 0 or args.steps < 0:
        parser.error("invalid world, frame or recording count")
    wp.init()
    check_wrench(args.device)
    print("PASS impulse to COM force/torque", flush=True)
    if not args.wrench_only:
        print(run(args))


if __name__ == "__main__":
    main()
