"""Test the CUDA inlet against the original pressure law, grip and native material refresh."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import newton
import numpy as np
import warp as wp
import yaml

from demos.food.dispense_soft_serve.device import _grip, _flow, Draw, Parameters
from demos.food.dispense_soft_serve.lever import rack_radius
from demos.food.dispense_soft_serve.physics import build_solver
from demos.food.dispense_soft_serve.tools.check import check_flow_law
from litchisim.engine.backend.custom.device import cuda_device


@wp.kernel(enable_backward=False)
def _sample(p: Parameters, lever: wp.array2d(dtype=wp.float64), table: wp.array(dtype=wp.float64),
            times: wp.array(dtype=wp.float64), inputs: wp.array(dtype=wp.float64),
            state: wp.array(dtype=Draw), rates: wp.array(dtype=wp.float64)):
    i = wp.tid()
    rates[i] = _flow(times[i], p, lever, table)
    state[i] = _grip(state[i], inputs[i], p)


def check(device):
    check_flow_law()
    cfg = yaml.safe_load(Path('configs/dispense_soft_serve.yaml').read_text())
    cfg['sim'].update(warmup_seconds=0., duration=.1)
    cfg['soft_serve']['capacity_ml'] = 5.
    cfg['solver']['max_active_cell_count'] = 16384
    theta = np.deg2rad(cfg['lever']['travel_deg'])
    dt = cfg['lever']['timestep']
    trace = np.zeros((257, 5))
    trace[:, 0] = dt * np.arange(len(trace))
    trace[:, 1] = np.r_[np.linspace(-.25, 1.1, 121), np.ones(136)] * theta
    lever = wp.array(trace, dtype=wp.float64, device=device)
    transform = np.eye(4)
    transform[:3, 3] = [.44, .04, .18]
    solver = build_solver(cfg, lever, lambda t: transform, device=device)
    m = solver.machine
    inlet = m.inlet
    times = np.linspace(-.02, .15, 4096)
    forces = np.linspace(-8., 8., len(times))
    state = wp.zeros(len(times), dtype=Draw, device=device)
    rates = wp.empty(len(times), dtype=wp.float64, device=device)
    wp.launch(_sample, len(times), inputs=[inlet.params, lever, inlet.law, wp.array(times, device=device),
              wp.array(forces, device=device), state, rates], device=device)
    opening = np.interp(times, trace[:, 0], np.maximum(0., trace[:, 1]) * rack_radius(cfg))
    np.testing.assert_allclose(rates.numpy(), np.interp(opening, m.law.table_s, m.law.table_q), atol=1.e-18)
    expected = m.dt * np.sign(forces) * np.maximum(abs(forces) - m.grip_capacity, 0.) / cfg['cup']['mass']
    np.testing.assert_allclose(state.numpy()['slip_v'], expected, atol=1.e-13)
    np.testing.assert_allclose(state.numpy()['slip'], expected * m.dt, atol=1.e-13)
    assert np.all((expected != 0.) == (abs(forces) > m.grip_capacity))

    # Prime a layer at full flow with a live deficit and room below the valve.
    start = m.initial
    m.time = .08
    n = len(m.layer)
    points = solver.state_0.particle_q
    q = points.numpy()
    q[start-n:start, 2] -= .002
    points.assign(q)
    d = Draw()
    d.emitted = start
    d.volume = n * m.spacing**3
    inlet.draw.assign(wp.array([d], dtype=Draw, device=device))
    with patch.object(wp.array, "numpy", side_effect=AssertionError("inlet host read")):
        inlet.advance(solver.state_0)
    m.observe()
    assert m.emitted == start+n
    z = min(m.origin[2] + m.flow.z_inlet - .5*m.spacing,
            q[start-n:start, 2].astype(float).mean() + m.spacing)
    rng = np.random.default_rng(cfg['solver'].get('seed', 7))
    xy = m.layer + (rng.random(m.layer.shape) - .5) * .5 * m.spacing + m.origin[:2]
    fresh = np.c_[xy, z + (rng.random(n) - .5) * .5 * m.spacing]
    np.testing.assert_array_equal(points.numpy()[start:start+n], fresh.astype(np.float32))
    data = m.mpm._mpm_model

    def masks():
        return [a.numpy().copy() for a in (data.particle_flags, data.material_particle_flags,
                                            data.material_particle_volume, data.particle_density)]

    before = masks()
    m.mpm.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
    for actual, reference in zip(before, masks(), strict=True):
        np.testing.assert_array_equal(actual, reference)
    with patch.object(wp.array, "numpy", side_effect=AssertionError("MPM host read")):
        for _ in range(3):
            solver.step()
        inlet.audit(solver.state_0, wall=True)
    assert m.observe()
    assert np.isfinite(solver.state_0.particle_q.numpy()[:m.emitted]).all()
    print("PASS 4096 pressure and grip samples, admission, native Newton masks, three MPM steps")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    wp.config.use_precompiled_headers = False
    check(cuda_device(parser.parse_args().device))
