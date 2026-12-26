"""CUDA tests for liquid inlet metering and stable reservoir / wet-film exchange."""
import argparse
from unittest.mock import patch
from dataclasses import replace
import json
from pathlib import Path
import time
from types import SimpleNamespace

import newton
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
import yaml

from demos.industrial.glue_two_boards.device_transfer import FlowProgram, Reservoir
from demos.industrial.glue_two_boards.film import Film
from demos.industrial.glue_two_boards.glue import Glue, GlueSpec, glue_boundaries


def check_material_masks(cfg, spec):
    """Compare each CUDA mask with Newton's full material refresh."""
    spec = replace(spec, capacity=4096)
    fixed, boards = glue_boundaries(cfg["scene"])
    parts = dict(static_meshes=fixed, body_meshes=boards, body_mass=np.array([1.]),
                 body_inertia=[np.eye(3)], body_com=np.zeros((1, 3)))
    g = Glue(spec, dt=.002, park=np.array([0., 0., -.5]), **parts)

    def fields():
        data = g.solver._mpm_model
        return (data.particle_flags.numpy(), data.material_particle_flags.numpy(),
                data.material_particle_volume.numpy(), data.particle_density.numpy(),
                data.environment_max_particle_density.numpy(), data.has_compliant_particles.numpy())

    def verify(flags):
        g.active = int(flags.sum())
        g.model.particle_flags.assign(flags)
        with patch.object(wp.array, "numpy", side_effect=AssertionError("mask readback")):
            g._notify()
        actual = fields()
        for value in actual[:2]:
            np.testing.assert_array_equal(value, flags)
        assert np.count_nonzero(actual[2]) == g.active
        density = actual[3][flags != 0].max(initial=0.)
        np.testing.assert_array_equal(actual[4], [density])
        np.testing.assert_array_equal(actual[5], [0])
        g.solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
        for a, b in zip(actual, fields(), strict=True):
            np.testing.assert_array_equal(a, b)

    ids = np.arange(spec.capacity)
    for pattern in (ids < 0, ids == 35, ids % 3 == 0, ids >= 0, ids < 0):
        verify(pattern.astype(np.int32))
    g.set_colliders(**parts)
    verify((ids % 4 == 1).astype(np.int32))
    g.set_colliders(**parts)
    verify((ids % 7 == 3).astype(np.int32))


def check_reservoir(cfg, spec):
    # Small physical fixture with the production emitter, counters and paired
    # Newton particle buffers. No MPM solve in this transfer test.
    spec = replace(spec, capacity=1024)
    n = spec.capacity
    g = Glue.__new__(Glue)
    g.spec = spec
    g.model = SimpleNamespace(device=wp.get_device(), particle_flags=wp.zeros(n, dtype=int))
    g.park = np.array([0., 0., -.5])
    g._active_flag = 1
    g.allocated = g.emitted = g.active = 0
    g._notify = lambda: None
    g._program = None
    g._pending = g.requested_volume = g.emitted_volume = 0.
    g.dt = .002
    g._disk = np.array([[.0005, 0., 0.], [0., 0., 0.], [-.0005, 0., 0.]])
    g._slab_volume = len(g._disk)*spec.spacing**3
    g._slab_depth = g._slab_volume/(np.pi*spec.orifice_radius**2)
    g.reservoir = Reservoir(g, g._disk)

    for name in ("state_0", "state_1"):
        setattr(g, name, SimpleNamespace(
            particle_q=wp.array(np.tile(g.park, (n, 1)), dtype=wp.vec3), particle_qd=wp.zeros(n, dtype=wp.vec3)))
    tip = np.array([.34, .12, .28])
    vel = np.array([.1, .2, -.1])
    axis = np.array([0., 0., -1.])
    q = .75*g._slab_volume/g.dt
    assert not g.emit(tip, axis, vel, q)
    assert g.emit(tip, axis, vel, 2*q) == 6
    rng = np.random.default_rng(3)
    jitter = (rng.random((6, 3))-.5)*.2*spec.spacing
    expected = (np.tile(g._disk, (2, 1)) + jitter) @ np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
    expected += tip + np.repeat([.5, 1.5], 3)[:, None]*g._slab_depth*axis
    np.testing.assert_array_equal(g.positions(), expected.astype(np.float32))
    film = Film(cfg["scene"], spec.viscosity, spec.spacing, density=spec.density,
                yield_stress=spec.yield_stress, adhesion=spec.wood_adhesion, **cfg.get("wetting", {}))
    j, dv = 11, spec.spacing**3
    p = film.c + [0., 0., film.ha[2]+film.hb[2]+.001]
    ridge = [film.c[0]+film.ha[0]+.00002, film.y[j], film.top-.00001]
    # Three hits compete for the last two slots. One extra particle
    # intercepts the closing joint, one misses the upper board.
    film.edge[j, 1] = film.edge_capacity - 2.5*dv
    old = film.edge[j, 1]
    local = np.array([ridge, [film.c[0], film.y[j], film.top+.0012], ridge, ridge, [0., 0., 0.]])
    frame = Rotation.from_rotvec([.02, -.1, .08])
    pa = film.c + [.01, 0., .1]
    world = pa + frame.apply(local-film.c)
    g.inject_outlet(world, np.ones_like(world))
    film.bind(g.model.device)
    film.transfer(g, p, Rotation.identity(), g.dt, board_motion=(pa, frame, np.zeros(3), np.zeros(3)))
    film.observe()
    assert film.volume[j] == dv and film.edge[j, 1] == (old + dv) + dv
    assert g.active == 8 and g.allocated == 11 and film.captured == 3*dv
    ids = np.flatnonzero(g.model.particle_flags.numpy())
    np.testing.assert_array_equal(ids, [0, 1, 2, 3, 4, 5, 9, 10])
    np.testing.assert_array_equal(g.positions()[-2:], world[-2:].astype(np.float32))
    for state in (g.state_0, g.state_1):
        np.testing.assert_array_equal(state.particle_q.numpy()[6:9], np.tile(g.park, (3, 1)))
        np.testing.assert_array_equal(state.particle_qd.numpy()[6:9], np.zeros((3, 3)))
    try:
        g.inject_outlet(np.zeros((n, 3)), np.zeros((n, 3)))
    except RuntimeError:
        pass
    else:
        raise AssertionError("capacity exhaustion must fail")
    print("PASS paired reservoir states, volume counters, stable edge priorities, partial slabs")


def benchmark(cfg, spec, worlds):
    h = cfg["sim"]["mj_dt"]
    k = cfg["sim"]["mpm_every"]
    steps = round(cfg["shot"]["duration"] / h)
    time_s = np.r_[0., np.cumsum(np.full(steps - 1, h))][::k]
    t, p = np.transpose(cfg["shot"]["squeeze_kpa"])
    pressure = np.interp(time_s, t, p)*1.e3
    variants = np.arange(worlds) % 17
    multiplier = 1. + .0001*variants
    g = np.arange(-int(spec.orifice_radius/spec.spacing), int(spec.orifice_radius/spec.spacing)+1)*spec.spacing
    count = int(np.count_nonzero(g[:, None]**2 + g[None, :]**2 <= spec.orifice_radius**2))
    slab = count*spec.spacing**3
    drive = wp.array(multiplier[:, None]*pressure[None, :], dtype=wp.float64)
    program = FlowProgram(spec, slab, h*k, drive)
    for _ in range(3):
        program.integrate()
    wp.synchronize_device()
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        program.integrate()
        wp.synchronize_device()
        times.append(time.perf_counter()-t0)
    layers = program.layers.numpy()
    issued = layers.sum(axis=1) * slab
    requested = program.requested.numpy()
    for i in range(min(worlds, 17)):
        ref = SimpleNamespace(spec=spec)
        pending, expected = 0., []
        for dp in pressure*multiplier[i]:
            pending += Glue.flow_rate(ref, dp)*h*k
            n = int(pending/slab)
            pending -= n*slab
            expected.append(n)
        np.testing.assert_array_equal(layers[i::17], np.broadcast_to(expected, layers[i::17].shape))
    assert np.all((requested-issued >= -1.e-15) & (requested-issued < slab+1.e-15))
    return dict(num_envs=worlds, steps=len(time_s), window=len(time_s), windows_s=times,
                median_env_steps_s=float(worlds*len(time_s)/np.median(times)),
                median_batch_ms=float(np.median(times)*1000), peak_warp_pool_bytes=wp.get_mempool_used_mem_high(wp.get_device()),
                failure_count=0, particles=int(layers[0].sum())*count,
                peak_remainder_ml=float(np.max(requested-issued))*1.e6,
                scope="Inlet pressure history through quantized layers only. Batch time is for the full history.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/glue_two_boards.yaml").read_text())
    spec = GlueSpec(**cfg["glue"])
    wp.init()
    wp.set_device("cuda:0")
    check_reservoir(cfg, spec)
    check_material_masks(cfg, spec)
    results = []
    for n in (1, 64, 512, 4096):
        results.append(benchmark(cfg, spec, n))
        print(results[-1])
        if args.output:
            args.output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
