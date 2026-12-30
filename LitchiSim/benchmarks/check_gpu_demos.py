"""Native GPU checks for isolation, passive brakes, droplet events and resets."""

import argparse
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import warp as wp
import yaml

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.custom.device import cuda_device


def build(name, device, n=2):
    cfg = yaml.safe_load(Path("configs", name.split(".")[-1] + ".yaml").read_text())
    cfg["device"] = cfg["sim"]["device"] = str(device)
    cfg["sim"]["num_envs"] = n
    return import_module(f"demos.{name}.scene").build(cfg)


def advance_resident(setup, k):
    if k >= 5:
        setup.step(k * setup.dt, {})
        return
    # Block accidental array readbacks during graph replay and eager kernels.
    with patch.object(wp.array, "numpy", side_effect=AssertionError("host read in physics step")):
        setup.step(k * setup.dt, {})


def strain(device):
    from litchisim.engine.backend.custom.strain import EdgeStrainLimiter
    from litchisim.engine.backend.custom.strain_batch import DeviceEdgeProjection

    rest = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
    triangles = np.array([[0, 1, 2], [1, 3, 2]])
    pinned = EdgeStrainLimiter(rest, triangles, [0], max_ratio=1.05, iterations=40)
    free = EdgeStrainLimiter(rest, triangles, [], max_ratio=1.05, iterations=40)
    x = np.tile(rest.astype(np.float32), (4096, 1, 1))
    x[:, 1:, :2] *= np.linspace(1., 2., len(x), dtype=np.float32)[:, None, None]
    data = wp.array(x.reshape(-1, 3), dtype=wp.vec3, device=device)
    v = wp.zeros_like(data)
    limiter = DeviceEdgeProjection(pinned, len(x), device=device)
    limiter.released.assign(np.arange(len(x), dtype=np.int32) % 2)
    dt = .004
    limiter.project(data, v, dt)
    result = data.numpy().reshape(x.shape)
    for i in (0, 45, 2400, 4094, 4095):
        ref = (pinned if i%2 == 0 else free).project(x[i])
        np.testing.assert_allclose(result[i], ref, atol=2.e-7)
    np.testing.assert_allclose(v.numpy().reshape(x.shape), (result-x)/dt, atol=5.e-5)
    np.testing.assert_array_equal(result[::2, 0], x[::2, 0])
    print("PASS mixed release and fixed-topology projection in 4096 independent worlds")


def cinch(device):
    from demos.laboratory.trash_bag.drawstring import LOAD_STIFFNESS

    s = build("laboratory.trash_bag", device)
    try:
        w = s.runtime_backend
        d = w.drawstring
        assert w.model.particle_count == 2*w.stride and w.model.body_count == 2
        assert w.self_excluded_from < w.stride and d.state.device == device
        masses = np.array([1., 1.1], dtype=np.float32) * w.spec.contents_mass_kg
        d.mass.assign(masses)
        d.friction.assign(np.array([1., .9], dtype=np.float32) * w.spec.grip_friction)

        copy, assign = wp.copy, wp.array.assign

        def device_copy(dest, src, *args, **kwargs):
            assert src.device == dest.device == device
            return copy(dest, src, *args, **kwargs)

        def device_assign(dest, src):
            assert isinstance(src, wp.array) and src.device == dest.device == device
            return assign(dest, src)

        def episode():
            with (patch.object(wp.array, "numpy", side_effect=AssertionError("host read in cinch step")),
                  patch.object(wp.array, "assign", device_assign), patch.object(wp, "copy", device_copy)):
                for _ in range(int(s.warmup_seconds/s.dt)):
                    s.warmup_step()
                for k in range(int(s.duration/s.dt)):
                    s.step(k*s.dt, {})
            return d.state.numpy().copy()

        nominal = episode()
        s.verify()
        assert all(r["maximum_inside"] == 0 and r["frames"] == 216 for r in w.results)
        assert nominal["contents"][0] > nominal["contents"][1] > 0.
        np.testing.assert_array_equal(nominal["support_n"], 0.)
        for world in range(2):
            assert w.trace(world)["contents_dz"][-1] == nominal["contents"][world]
        w.reset()
        assert w.recorded == 0
        np.testing.assert_array_equal(w.state[0].particle_q.numpy(), w.model.particle_q.numpy())
        for state in w.state:
            np.testing.assert_array_equal(state.body_q.numpy(), w.model.body_q.numpy())
            np.testing.assert_array_equal(state.body_qd.numpy(), w.model.body_qd.numpy())
        np.testing.assert_array_equal(d.state.numpy(), d.initial.numpy())

        # Reuse the captured graph. Both hands miss the loops in bin zero.
        # In bin one they stop with the load already suspended.
        hands = d.controls.numpy().copy()
        hands[0, :, :, 1] += .015
        hands[1, 181:] = hands[1, 180]
        d.controls.assign(hands)
        held = episode()
        miss, stopped = w.trace(0), w.trace(1)
        for key in ("grip_mask", "hem_lambda", "loop_lift_m", "contents_dz", "cord_pull_n", "sling_n"):
            np.testing.assert_array_equal(miss[key], 0.)
        np.testing.assert_allclose(miss["support_n"], masses[0]*9.81, atol=2.e-5)
        np.testing.assert_array_equal(np.ptp(w.samples(0)[:, d.pins.numpy()], axis=0), 0.)
        assert held["held"][1] == 3 and 0. < held["contents"][1] < nominal["contents"][1]
        np.testing.assert_allclose(stopped["contents_dz"][-6:], held["contents"][1], atol=2.e-5)
        weight = (d.cloth + masses[1]) * 9.81
        np.testing.assert_allclose(held["pull_n"][1], weight + LOAD_STIFFNESS*held["rise"][1], atol=.002)
        np.testing.assert_allclose(held["sling_n"][1], masses[1]*9.81, atol=.002)
        with np.testing.assert_raises(AssertionError):
            s.verify()
        assert set(w.failures) == {0} and "missed or lost a loop" in w.failures[0]
        print("PASS cinch, mass and friction variation, missed grip, static load balance and reset")
    finally:
        s.close()


def carrier(device):
    s = build("household.plastic_bag", device)
    try:
        w = s.runtime_backend
        for _ in range(int(s.warmup_seconds/s.dt)):
            s.warmup_step()
        for k in range(int(s.duration/s.dt)):
            advance_resident(s, k)
        s.verify()
        assert len(w.results) == 2 and w.recorded == len(w.rows) == 144
        assert w.model.particle_count == 2*w.stride
        assert not any(item["intersecting_frames"] for item in w.results)
        w.reset()
        assert w.recorded == 0 and not w.rows
        np.testing.assert_array_equal(w.state[0].particle_q.numpy(), w.model.particle_q.numpy())
        print("PASS VBD shopping bag, all recorded frames and reset")
    finally:
        s.close()


def tea(device):
    from demos.food.tea.gpu import _count

    s = build("food.tea", device)
    try:
        w = s.runtime_backend
        p = w.gpu.p
        assert w.model.particle_count == 2*w.stride
        assert w.model.device == device
        # Edge and face contacts only expose ids through soft_contact_indices.
        # A single-particle id of -1 must never be counted in world zero.
        k = w.stride
        ids = wp.array([[1, -1, -1], [k, k+1, -1], [k+1, k+2, k], [k+2, -1, -1]],
                       dtype=wp.vec3i, device=device)
        shapes = wp.array([0, 1, 1, 1], dtype=int, device=device)
        owners = wp.array([0, 1], dtype=int, device=device)
        total = wp.array([4], dtype=int, device=device)
        wp.launch(_count, 4, inputs=[p, total, ids, shapes, owners], device=device)
        np.testing.assert_array_equal(p.contacts.numpy(), [1, 3])
        assert not p.errors.numpy().any()
        ids.assign(np.array([[k-1, k, -1], [k, k+1, -1], [k+1, k+2, k], [k+2, -1, -1]], dtype=np.int32))
        wp.launch(_count, 4, inputs=[p, total, ids, shapes, owners], device=device)
        np.testing.assert_array_equal(p.errors.numpy(), [3, 0])
        w.reset()
        assert not p.contacts.numpy().any() and not p.errors.numpy().any()
        w.gpu.p.offset.assign(np.array([0., .001], dtype=np.float32))
        initial = p.mass.numpy().copy()
        with patch.object(wp.array, "numpy", side_effect=AssertionError("host read in tea step")):
            for k in range(w.gpu.p.release+2):
                s.step(k*s.dt, {})
        c = w.contacts
        m = int(c.soft_contact_count.numpy()[0])
        ids = c.soft_contact_indices[:m].numpy()
        np.testing.assert_array_equal(p.contacts.numpy(), np.bincount(ids[:, 0] // w.stride, minlength=2))
        usage = w.gpu.capacity(w)
        assert usage["soft_peak"] > 0 and usage["body_overflow"] == 0
        # The opening frames do not exercise a full strainer. Loaded
        # native runs reach about 12k records per world. Check both the
        # reservation and the guard against a transient saturated pool.
        assert usage["soft_capacity"] >= w.num_envs * 12000
        w.gpu.peak.assign(np.array([usage["soft_capacity"], 0, 0, 0], dtype=np.int32))
        with np.testing.assert_raises_regex(RuntimeError, "tea contact storage exhausted"):
            w.gpu.capacity(w)
        print("tea contact storage", usage)
        assert p.released.numpy().all()
        assert np.all(p.mass.numpy().reshape(2, -1)[:, w.pin_ids] > 0)
        w.reset()
        assert not w.gpu.peak.numpy().any()
        assert not p.released.numpy().any() and not p.emitted.numpy().any()
        np.testing.assert_array_equal(p.mass.numpy(), initial)
        np.testing.assert_array_equal(w.state_0.particle_q.numpy(), w.model.particle_q.numpy())
        advance_resident(s, 0)
        print("PASS tea cloth release and reset")
    finally:
        s.close()


def pump(device):
    s = build("household.balloon_pump", device)
    try:
        w = s.runtime_backend
        assert w.hose.model.device == w.states.device == device
        assert w.hose.model.body_count == 2*(len(w.hose.lengths)+2)
        w.efficiency.assign(np.array([1., .9]))
        initial = w.states.numpy().copy()
        for i in range(round(s.duration/s.dt)):
            advance_resident(s, i)
        s.verify()
        peaks = w.states.numpy()["peak_pressure"]
        assert peaks[0] > peaks[1] > 0.
        w.reset()
        assert w.steps == 0
        for field in initial.dtype.names:
            np.testing.assert_array_equal(w.states.numpy()[field], initial[field])
        advance_resident(s, 0)
        w.hose.verify()
        print("PASS independent pneumatic cycles and VBD hose reset")
    finally:
        s.close()


def noodle(device):
    from demos.food.noodle_pulling.control import Pulling
    s = build("food.noodle_pulling", device)
    try:
        w = s.runtime_backend
        assert w.batch.s.q.device == w.m.hands.device == device
        initial = w.batch.s.q.numpy().copy()
        w.batch.young_scale.assign(np.array([1., 1.00001]))
        ref = Pulling(w.cfg)
        for i in range(round(s.duration/s.dt)):
            advance_resident(s, i)
            if i < 24:
                ref.step()
            if i == 23:
                q = w.batch.s.q.numpy()
                np.testing.assert_allclose(q[0], ref.strand.q, rtol=0., atol=1.e-7)
                assert np.max(np.abs(q[0]-q[1])) > 1.e-10
        result = s.verify()
        assert result["midplane_strands"] == 16 and len(result["fold_events"]) == 4
        assert len(result["pull_samples"]) == 5
        assert w.diameters[0] != w.diameters[1]
        w.reset()
        assert w.steps == w.folds == 0 and not w.events and not w.samples
        np.testing.assert_array_equal(w.batch.s.q.numpy(), initial)
        assert not w.m.extent.numpy().any() and not w.batch.s.v.numpy().any()
        advance_resident(s, 0)
        print("PASS handoffs, implicit reference, self-contact and strand reset")
    finally:
        s.close()


def release_reference(w, data, step):
    """Independent host evaluation of the torque-limited Panda drives."""
    arm = w.release
    ref = arm.path[min(step, len(arm.path) - 1)]
    kp = np.array([4600]*3 + [3000] + [1100]*3 + [1350]*2)
    kd = np.array([135]*3 + [82] + [26]*3 + [20]*2)
    cap = np.array([87]*4 + [12]*3 + [20]*2)
    sl = slice(arm.offset, arm.offset + 9)
    torque = data.qfrc_bias[sl] + kp * (ref[:9] - data.qpos[sl]) + kd * (ref[9:] - data.qvel[sl])
    data.qfrc_applied[sl] = np.clip(torque, -cap, cap)


def release_check(s):
    """Check the robot intervention separately from the matched-start brake oracle."""
    w = s.runtime_backend
    r = w.rigid
    start = r.data.qpos.numpy().copy()
    n = w.release.offset
    ref = w.release.path
    # Counterfactual hold, on the same graph, beyond normal clearance time.
    w.release.ref.assign(np.repeat(ref[:1], len(ref), axis=0).astype(np.float32))
    for i in range(round(1.4 / s.dt)):
        advance_resident(s, i)
    s.verify()
    held = r.data.qpos.numpy()
    np.testing.assert_allclose(held[:, :n], start[:, :n], atol=.003, rtol=0.)
    assert not w.drag.work.numpy().any()
    assert np.all(w.first.numpy() < 0)

    w.reset()
    w.release.ref.assign(ref.astype(np.float32))
    for i in range(round(s.duration / s.dt)):
        advance_resident(s, i)
        if i == round(.4 / s.dt):
            np.testing.assert_allclose(r.data.qpos.numpy()[:, :n], start[:, :n], atol=.003, rtol=0.)
    s.verify()
    assert w.drag.work.numpy()[0] > 0 and w.drag.work.numpy()[1] == 0
    assert np.all(w.first.numpy() > 0)
    assert 0. < w.dock.numpy()[0] < w.dock.numpy()[1]
    w.reset()
    np.testing.assert_array_equal(r.data.qpos.numpy(),start)
    assert w.release.tick.numpy()[0]==0


def brakes(device):
    s = build("warehouse.tote_braking", device)
    try:
        w = s.runtime_backend
        r = w.rigid
        dt = s.dt
        damping = w.brake.damping_Ns_m
        w.drag.damping.assign(np.asarray([damping, 0.0]))
        release_check(s)
        # Park the arm to compare passive braking with identical initial states.
        initial = r.data.qpos.numpy().copy()
        start = initial.copy()
        start[:,w.release.offset:] = w.release.path[-1,:9]
        # Reset to recompute bias and all native kinematics at the parked joints.
        r.initial_q.assign(start)
        w.reset()
        r.initial_q.assign(initial)
        w.drag.damping.assign(np.asarray([damping, 0.0]))
        w.release.ref.assign(np.repeat(w.release.path[-1:], len(w.release.path), axis=0).astype(np.float32))
        d = mujoco.MjData(w.model)
        d.qpos[:] = start[0]
        mjcf.kinematics(w.model, d)
        energy = 0.0
        dock = None
        for i in range(round(s.duration / dt)):
            v = d.qvel[0]
            force = w.brake.force_N(d.qpos[0] + w.fin_offset, v)
            d.qfrc_applied[0] = force
            release_reference(w,d,len(w.release.path)-1)
            energy -= force * v * dt
            mjcf.advance(w.model, d)
            if dock is None and any(set(c.geom)=={w.nose,w.stop} for c in d.contact):
                dock = i
            advance_resident(s, i)
            if i % 20 == 0:
                np.testing.assert_allclose(r.data.qpos[:1].numpy()[0], d.qpos, atol=2.0e-5, rtol=0.0)
        s.verify()
        work = w.drag.work.numpy()
        np.testing.assert_allclose(work[0], energy, rtol=5.0e-5)
        assert work[1] == 0 and work[0] > 0
        assert w.first.numpy()[0] == dock
        assert w.dock.numpy()[0] < w.dock.numpy()[1]
        w.reset()
        np.testing.assert_array_equal(r.data.qpos.numpy(), initial)
        w.release.ref.assign(w.release.path.astype(np.float32))
        assert np.all(w.drag.work.numpy() == 0)
        w.step()
        assert r.steps == 1
        print("PASS tote braking, mixed brake coefficients, CPU reference, native reset")
    finally:
        s.close()


def pipette(device):
    from demos.laboratory.pipette_transfer.geometry import reservoir_height
    from demos.laboratory.pipette_transfer.physics import DropperHydraulics

    s = build("laboratory.pipette_transfer", device)
    try:
        w = s.runtime_backend
        f = w.flight
        scalar = DropperHydraulics(w.cfg["fluid"])
        f.scale.assign(np.array([1.0, 0.0]))
        source = w.initial_source
        expected = []
        for k in range(1, len(f.commands)):
            tip = f.tips[k] - w.source_pos
            height = reservoir_height(source)
            wet = np.linalg.norm(tip[:2]) < 0.008 and 0 < tip[2] < height
            flow = scalar.step(
                w.dt, f.commands[k], immersion_depth=height - tip[2] if wet else None, available=source
            )
            if wet:
                source -= flow
            while scalar.detach() is not None:
                expected.append(k)
            advance_resident(s, k - 1)
            if k % 32 == 0:
                a = f.states[:1].numpy()[0]
                np.testing.assert_allclose(
                    [a["liquid"], a["pendant"]], [scalar.liquid, scalar.pendant], atol=1.0e-16, rtol=1.0e-8
                )
                np.testing.assert_allclose(
                    a["pressure"], scalar.chamber.pressure_pa, atol=1.0e-6, rtol=1.0e-10
                )
        f.validate(w.cfg["verification"], False)
        counts = f.records.numpy()["emitted"]
        assert counts[0] == len(expected) and counts[1] == 0
        np.testing.assert_array_equal(f.released.numpy()[0, : len(expected)], expected)
        assert np.all(f.destinations.numpy()[0, : len(expected)] == 2)
        assert np.all(f.records.numpy()["spilled"] == 0)
        assert f.model.particle_grid is None
        w.reset()
        assert np.all(f.records.numpy()["emitted"] == 0)
        assert np.all(f.released.numpy() == 0)
        f.scale.fill_(1.0)
        for k in range(len(f.commands) - 1):
            s.step(k * w.dt, {})
        s.verify()
        np.testing.assert_array_equal(f.landed.numpy()[0], f.landed.numpy()[1])
        print("PASS pipette scalar hydraulics, event ticks, no squeeze, reset and full transfer")
    finally:
        s.close()


def cloth_loads(device):
    """A corner probe, interior probe, flat patch and dry world share no load."""
    from demos.household.mopping.gpu import _cloth_loads

    raw = np.zeros((4, 6, 16))
    raw[0, 0, 0] = 64
    raw[1, 2, 7] = 64
    raw[2] = 3.5
    f = wp.array(raw.reshape(4, -1), dtype=wp.float64, device=device)
    out = wp.empty_like(f)
    wp.launch(_cloth_loads, f.shape, inputs=[f, out, 6, 16], device=device)
    loads = out.numpy().reshape(raw.shape)
    np.testing.assert_array_equal(loads[0, :2, :2], [[49, 7], [7, 1]])
    np.testing.assert_array_equal(loads[1, 1:4, 6:9], [[1, 6, 1], [6, 36, 6], [1, 6, 1]])
    np.testing.assert_array_equal(loads[2:], raw[2:])
    np.testing.assert_array_equal(loads.sum((1, 2)), raw.sum((1, 2)))
    assert np.min(loads) >= 0


def mopping(device):
    cloth_loads(device)
    s = build("household.mopping", device)
    try:
        w = s.runtime_backend
        g = w.gpu
        initial = g.rigid.data.qpos.numpy().copy()
        assert g.rigid.model.pair_friction.shape[0] == 2
        for k in range(340):
            advance_resident(s, k)
        result = s.verify()
        assert result["contact_time_s"] > 0 and result["removed_fraction"] > 0
        assert np.all(g.film.fields.dirt_load.numpy().sum(axis=1) > 0)
        np.testing.assert_allclose(
            g.pad.forces.numpy().sum(axis=1), g.probes.numpy().sum(axis=1), rtol=1e-12, atol=1e-12
        )
        w.reset()
        np.testing.assert_array_equal(g.rigid.data.qpos.numpy(), initial)
        assert not g.film.fields.dirt_load.numpy().any()
        assert not g.film.validate().any()
        assert not g.probes.numpy().any() and not g.pad.forces.numpy().any()
        w.step()
        assert g.index.numpy()[0] == w.substeps
        print("PASS mopping robot contact, wet friction buffers, conservation and reset")
    finally:
        s.close()


def _check_heat_worlds(device, mode):
    from litchisim.engine.backend.custom.particle_thermal import ParticleThermalSolver

    dt = 1.0 / 600
    options = dict(device=device, smoothing_length=0.014, diffusivity=2.e-5,
                   ambient_temperature=12., cooling_rate=0.1, max_neighbors=32)
    rng = np.random.default_rng(89)
    xyz = rng.uniform(-0.008, 0.008, size=(24, 3)).astype(np.float32)
    t0 = rng.uniform(15., 85., size=(2, 24)).astype(np.float32)
    heat = rng.normal(size=(2, 24)).astype(np.float32)
    # Exactly overlapping point clouds, with independent thermal states.
    pos = wp.array(np.tile(xyz, (2, 1)), dtype=wp.vec3, device=device)
    s = ParticleThermalSolver(48, initial_temperature=t0, **{mode: 2}, **options)
    s.set_heat_rate(heat)
    addr = s.temperature.ptr
    s.step(pos, dt, substeps=2)
    with wp.ScopedCapture(device=device) as graph:
        s.step(pos, dt, substeps=2)
    with patch.object(wp.array, "numpy", side_effect=AssertionError("host thermal access")):
        for _ in range(9):
            wp.capture_launch(graph.graph)
    s.validate()
    assert s.temperature.ptr == addr
    values = s.temperature.numpy().reshape(2, 24)
    for i in range(2):
        ref = ParticleThermalSolver(24, initial_temperature=t0[i], **options)
        ref.set_heat_rate(heat[i])
        for _ in range(10):
            ref.step(pos[:24], dt, substeps=2)
        ref.validate()
        np.testing.assert_allclose(values[i], ref.temperature.numpy(), atol=3.e-5, rtol=0)
    s.set_temperature(t0)
    for _ in range(10):
        wp.capture_launch(graph.graph)
    np.testing.assert_array_equal(s.temperature.numpy().reshape(2, 24), values)
    s.set_temperature(t0 + [[0.], [10.]])
    for _ in range(10):
        wp.capture_launch(graph.graph)
    np.testing.assert_array_equal(s.temperature.numpy()[:24], values[0])
    # A replay must rebuild the spatial index using the moved particles.
    moved = np.tile(xyz, (2, 1))
    moved[:, 0] = np.tile(np.arange(24) * .04, 2)
    pos.assign(moved)
    s.set_temperature(t0)
    wp.capture_launch(graph.graph)
    expected = t0.copy()
    for _ in range(2):
        expected += (dt / 2) * (heat - .1 * (expected - 12.))
    np.testing.assert_allclose(s.temperature.numpy().reshape(2, 24), expected, atol=2.e-5, rtol=0)
    s.validate()
    with np.testing.assert_raises(ValueError):
        s.advance(pos, s.temperature, dt)
    with np.testing.assert_raises(ValueError):
        ParticleThermalSolver(47, **{mode: 2}, **options)
    with np.testing.assert_raises(ValueError):
        ParticleThermalSolver(48, **{mode: 2}, **{**options, "device": "cpu"})
    b = ParticleThermalSolver(48, **{mode: 2}, **{**options, "max_neighbors": 1})
    separated = np.arange(24, dtype=np.float32)[:, None] * np.ones((1, 3), np.float32)
    p = wp.array(np.vstack((separated, xyz)), dtype=wp.vec3, device=device)
    b.step(p, dt)
    with np.testing.assert_raises_regex(ValueError, "world 1: code 3"):
        b.validate()
    assert np.all(np.isfinite(b.temperature.numpy()[:24]))


def _check_point_transfers(device):
    from types import SimpleNamespace
    from demos.food.newton_mpm_pour._point_warmstart import PointTransferChecks

    def ints(values):
        return wp.array(values, dtype=int, device=device)

    pic = SimpleNamespace(cell_particle_offsets=ints([0, 2, 3]),
                          cell_particle_indices=ints([1, 0, -1]))
    src = wp.array([[3., 0., 1.], [1., 2., 3.]], dtype=wp.vec3, device=device)
    buf = wp.zeros(3, dtype=wp.vec3, device=device)
    dst = wp.zeros_like(src)
    checks = PointTransferChecks(2, device)
    with patch.object(wp.array, "numpy", side_effect=AssertionError("point transfer readback")):
        checks.prepare(pic)
        checks.transfer("gather", src, buf, pic.cell_particle_indices, 2, pic.cell_particle_offsets)
        checks.transfer("scatter", buf, dst, pic.cell_particle_indices, 2, pic.cell_particle_offsets)
    assert checks.validate() == 2
    np.testing.assert_array_equal(buf.numpy()[2], np.zeros(3))
    np.testing.assert_array_equal(dst.numpy(), src.numpy())
    overflow = PointTransferChecks(1, device)
    overflow.prepare(pic)
    with np.testing.assert_raises_regex(RuntimeError, "requires 2 slots"):
        overflow.validate()
    checks.transfer("gather", src, buf, ints([0, -2, 2]), 2, pic.cell_particle_offsets)
    with np.testing.assert_raises_regex(ValueError, "code 3"):
        checks.validate()


def thermal(device):
    _check_point_transfers(device)
    _check_heat_worlds(device, "dense_worlds")
    _check_heat_worlds(device, "stream_worlds")
    print("PASS thermal parity, reset, isolation and capacity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--case", choices=("thermal", "cinch", "strain", "carrier", "tea", "pump", "noodle", "brakes", "pipette", "mopping", "all"), default="all")
    args = parser.parse_args()
    dev = cuda_device(args.device)
    if args.case in ("thermal", "all"):
        thermal(dev)
    if args.case in ("strain", "all"):
        strain(dev)
    if args.case in ("cinch", "all"):
        cinch(dev)
    if args.case in ("carrier", "all"):
        carrier(dev)
    if args.case in ("tea", "all"):
        tea(dev)
    if args.case in ("pump", "all"):
        pump(dev)
    if args.case in ("noodle", "all"):
        noodle(dev)
    if args.case in ("brakes", "all"):
        brakes(dev)
    if args.case in ("pipette", "all"):
        pipette(dev)
    if args.case in ("mopping", "all"):
        mopping(dev)
