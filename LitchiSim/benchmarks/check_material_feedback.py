"""Batched force, momentum and control regressions on the production CUDA kernels."""

import argparse
from types import SimpleNamespace

import numpy as np
import warp as wp

from demos.household.shovel_snow.drive import PathDrive
from demos.household.shovel_snow.physics import SinterBondDamage
from demos.laboratory.granular_bag.grain_contacts import GrainNormalContacts
from litchisim.engine.backend.custom.device import cuda_device
from litchisim.engine.backend.custom.strain import EdgeStrainLimiter
from litchisim.engine.backend.custom.strain_batch import DeviceEdgeProjection


def grains(n, device):
    ids = np.arange(n*2, dtype=np.int32).reshape(n, 2)
    x = np.zeros((n, 2, 3), np.float32)
    x[:, 1, 0] = np.linspace(.003, .007, n)
    flags = np.ones((n, 2), np.int32)
    flags[1::4, 1] = 0
    active = wp.array(flags.ravel(), dtype=int)
    a = SimpleNamespace(particle_q=wp.array(x.reshape(-1, 3), dtype=wp.vec3))
    b = SimpleNamespace(particle_q=wp.empty_like(a.particle_q), particle_qd=wp.zeros_like(a.particle_q))
    # All worlds overlap in physical space. Ignoring owner ids breaks this test.
    dt, mass, diameter = 1.e-4, .00015, .0054
    pairs = GrainNormalContacts(ids, mass, diameter/2, 100., .01, 1, dt, device)
    def step():
        b.particle_qd.zero_()
        pairs.integrate(a, b, active, 1, dt)
    step()
    reference = np.maximum(0., (diameter-x[:, 1, 0])*100.) * flags[:, 1]
    v = b.particle_qd.numpy().reshape(x.shape)
    np.testing.assert_allclose(v[:, 1, 0], reference*dt/mass, atol=2.e-7)
    np.testing.assert_allclose(v.sum(axis=1), 0., atol=1.e-8)
    np.testing.assert_allclose(b.particle_q.numpy().reshape(x.shape), x+v*dt, atol=1.e-8)
    return step


def strain(n, device):
    rest = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
    limiter = EdgeStrainLimiter(rest, [[0, 1, 2], [1, 3, 2]], [], max_ratio=1.05, iterations=40)
    x = np.tile(rest, (n, 1, 1)).astype(np.float32)
    x[:, 1, :2] *= 1.3
    x[:, 2, :2] *= 1.45
    x[:, 3, :2] *= 1.7
    mass = np.array([1., 3., 5., 2.])
    inv = np.tile(1./mass, (n, 1))
    inv[1::2, 0] = 0.
    inverse = wp.array(inv.ravel(), dtype=float)
    a = wp.array(x.reshape(-1, 3), dtype=wp.vec3)
    q = wp.empty_like(a)
    v = wp.zeros_like(q)
    batch = DeviceEdgeProjection(limiter, n, device=device, inverse_mass=inverse)
    def step():
        wp.copy(q, a)
        v.zero_()
        batch.project(q, v, .004)
    step()
    y = q.numpy().reshape(x.shape)
    np.testing.assert_array_equal(y[1::2, 0], x[1::2, 0])
    linear = ((y-x) * mass[None, :, None]).sum(axis=1)
    np.testing.assert_allclose(linear[::2], 0., atol=1.e-6)
    for row in y[:2]:
        assert limiter.ratios(row).max() < 1.05001
    return step


def snow(n, device):
    params = dict(stall_force_n=100., time_constant_s=.04, rotation_radius_m=.2, sample_hz=100.)
    drive = PathDrive(lambda t: (np.array([t, 2., 0.]), np.eye(3)), 1., params, device, n)
    a, b = [SimpleNamespace(body_q=wp.empty(n, dtype=wp.transform),
                            body_qd=wp.empty(n, dtype=wp.spatial_vector)) for _ in range(2)]
    dt = .001
    j = np.zeros((n, 3), dtype=np.float32)
    j[:, 0] = -np.resize([0., .05, .12], n)
    linear = wp.array(j, dtype=wp.vec3)
    angular = wp.array(np.cross([0., 2., 0.], j), dtype=wp.vec3)
    m = SimpleNamespace(**{key: wp.ones(4*n, dtype=float) for key in
                           ("yield_pressure", "yield_stress", "tensile_yield_ratio", "hardening")})
    state = SimpleNamespace(mpm=SimpleNamespace(particle_Jp=wp.array(np.tile([.98, .99, .97, .981], n), dtype=float)))
    damage = SinterBondDamage(.003, .98, 12.)
    damage.bind(SimpleNamespace(mpm=m, device=device, particle_count=4*n), state, None)
    def step():
        drive.advance(dt, False, linear, angular, 0, a, b)
        damage.before_substep(state, dt)
    step()
    np.testing.assert_allclose(drive.rate.numpy(), np.resize([1./41, .5/41, 0.], n), atol=2.e-7)
    np.testing.assert_array_equal(damage.broken.numpy(), np.tile([0, 1, 1, 0], n))
    np.testing.assert_array_equal(m.yield_stress.numpy(), 1.-damage.broken.numpy())
    state.mpm.particle_Jp.fill_(.98)
    step()
    np.testing.assert_array_equal(damage.broken.numpy(), np.tile([0, 1, 1, 0], n))
    drive.reset()
    drive.command.zero_()
    step()
    assert not drive.phase.numpy().any()
    assist = np.zeros_like(j)
    assist[:, 0] = np.resize([.05, .12], n)
    linear.assign(assist)
    angular.assign(np.cross([0., 2., 0.], assist))
    step()
    np.testing.assert_allclose(drive.rate.numpy(), np.resize([0., .005], n), atol=2.e-7)
    drive.reset()
    return step


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worlds", type=int, default=4096)
    args = parser.parse_args()
    dev = cuda_device(args.device)
    with wp.ScopedDevice(dev):
        for test in (grains, strain, snow):
            test(args.worlds, dev)
            print("PASS", test.__name__, args.worlds)
