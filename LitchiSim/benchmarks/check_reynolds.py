"""Check the GPU strip response against the original wet and dry board laws."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
import yaml

from demos.industrial.glue_two_boards.device_film import StripSolver
from demos.industrial.glue_two_boards.film import Film
from litchisim.engine.backend.custom.device import cuda_device


def viscous_velocity(free_velocity, mass, inertia_world, resistance, dt, wrench=0.0):
    """Backward Euler momentum balance; positive resistance dissipates energy."""
    M = np.zeros((6, 6))
    M[:3, :3] = np.eye(3)*mass
    M[3:, 3:] = inertia_world
    return np.linalg.solve(M+dt*resistance, M@free_velocity + dt*wrench)


class Reference(Film):
    """Offline NumPy pressure and flux integrals from the original shot."""

    def resistance(self, p, r, velocity, *, opening_pressure_pa=0.):
        """Reynolds resistance from minimum viscous dissipation.

        With atmospheric edge pressures, q=q0-integral(hdot dx), and
        integral((q-U*h/2)/h^3 dx)=0 determines q0. Integrating viscous
        dissipation gives the symmetric force/torque resistance, including
        transverse wedge pressure and Couette shear. Gaussian quadrature
        resolves the actual linear gap across each strip.
        """
        self._flow = None
        self.yield_rows = None
        self.bridge_wrench[:] = 0.
        if not np.any(self.volume):
            return np.zeros((6, 6))
        h, width, points = self.geometry(p, r)
        active = (self.volume > 0) & (width > 0)
        if not np.any(active):
            return np.zeros((6, 6))
        gap = h[active]
        if opening_pressure_pa:
            gap = np.maximum(gap, self.spacing/5)
        elif np.any(gap <= 0):
            raise RuntimeError("wet film collapsed: nonpositive physical gap")
        wet = np.minimum(width[active], self.volume[active]/(gap*self.dy))
        normal = r.as_matrix()[:, 2]
        # Young-Laplace slit pressure over the wetted footprint. As the liquid
        # neck narrows to the gap height, air enters and the bridge loses traction.
        bridge = np.clip(wet/gap-1., 0., 1.)
        pressure = np.minimum(2*self.gamma_cos/np.maximum(gap, self.spacing), self.adhesion)
        force = -(pressure*bridge*wet*self.dy/normal[2])[:, None]*normal
        self.bridge_wrench[:] = np.r_[force.sum(axis=0), np.cross(points[active]-p, force).sum(axis=0)]
        slope = -normal[:2]/normal[2]
        nodes, weights = self.quadrature
        x = wet[:, None]*nodes[None, :]/2
        hg = gap[:, None]+slope[0]*x
        if opening_pressure_pa:
            hg = np.maximum(hg, self.spacing/5)
        elif np.any(hg <= 0):
            raise RuntimeError("wet film collapsed at a transverse edge")
        arm = np.broadcast_to((points[active]-p)[:, None, :], (*x.shape, 3)).copy()
        arm[:, :, 0] += x
        arm[:, :, 2] += slope[0]*x
        jac = []
        for axis in range(3):
            e = np.broadcast_to(np.eye(3)[axis], arm.shape)
            jac.append(np.concatenate([e, np.cross(arm, e)], axis=2))
        H = jac[2]-slope[0]*jac[0]-slope[1]*jac[1]
        # H is affine across x; integrate exactly from the left wet edge.
        Hs = (H[:, -1]-H[:, 0])/(x[:, -1]-x[:, 0])[:, None]
        Hc = H[:, 0]-x[:, 0, None]*Hs
        S = ((x+wet[:, None]/2)[:, :, None]*Hc[:, None, :]
             + .5*(x*x-wet[:, None]**2/4)[:, :, None]*Hs[:, None, :])
        G = S+hg[:, :, None]*jac[0]/2
        quadrature = wet[:, None]/2*weights[None, :]
        a = quadrature*12*self.mu/hg**3
        mean = np.sum(a[:, :, None]*G, axis=1)/np.sum(a, axis=1)[:, None]
        residual = G-mean[:, None, :]
        pressure_blocks = np.einsum('ni,nij,nik->njk', a*self.dy, residual, residual)
        # During deposition the ends vent to air. For the seated pull test a
        # connected wet strip can sustain a bounded viscous pressure deficit.
        normal_force = -np.einsum('ni,i->n', pressure_blocks[:, 2, :], velocity)
        closing = normal_force >= 0
        if opening_pressure_pa > 0:
            # At incipient Bingham flow |dp/dx| = 2*tau_y/h. Integrating
            # the triangular underpressure over a strip gives its yield load.
            available = np.maximum(opening_pressure_pa-pressure, 0.)
            yield_pressure = np.minimum(self.yield_stress*wet/(2*gap), available)
            self.yield_rows = (Hc, bridge*yield_pressure*wet*self.dy)
            scale = np.ones(len(wet))
            capacity = (available-yield_pressure)*wet*self.dy
            scale[~closing] = bridge[~closing]*np.minimum(1., capacity[~closing]/(-normal_force[~closing]))
            K = np.einsum("n,nij->ij", scale, pressure_blocks)
        else:
            K = pressure_blocks[closing].sum(axis=0)
        shear = quadrature*self.mu/hg*self.dy
        for J in jac[:2]:
            K += np.einsum('ni,nij,nik->jk', shear, J, J)
        q0 = mean @ velocity
        qend = q0-wet*(Hc @ velocity)
        rates = np.c_[np.maximum(-q0, 0), np.maximum(qend, 0)]
        total = rates.sum(axis=1)
        self.split[active] = np.divide(rates, total[:, None], out=np.full_like(rates,.5),
                                      where=total[:, None]>1e-20)
        self._flow = (active, mean, Hc, wet)
        return K

    def advance(self, velocity, dt):
        """Accumulate the edge fluxes of the solved (post-impulse) velocity."""
        if self._flow is None:
            return
        active, mean, Hc, wet = self._flow
        q0 = mean @ velocity
        qend = q0-wet*(Hc @ velocity)
        self.edge_flux[active] += np.c_[np.maximum(-q0, 0), np.maximum(qend, 0)]*dt

def make(cfg, kind):
    spec = cfg["glue"]
    return kind(cfg["scene"], spec["viscosity"], spec["spacing"], density=spec["density"],
                yield_stress=spec["yield_stress"], adhesion=spec["wood_adhesion"],
                **cfg.get("wetting", {}))


def boards(f, n):
    rot = np.linspace(-.001, .001, n)
    angles = np.stack((rot, 3*rot, -8*rot), axis=-1)
    rotation = Rotation.from_rotvec(angles).as_matrix()
    position = np.empty((n, 3))
    position[:, :2] = f.c[:2]
    position[:, 0] += rot
    position[:, 2] = f.top+f.hb[2]+.00048+rot*.12
    free = np.random.default_rng(133).normal(size=(n, 6))*.02
    free[:, 2] = np.linspace(-.02, .01, n)
    volumes = (1.+np.cos(np.arange(f.n)[None, :]*.2+rot[:, None]*1.e3))*1.e-9
    volumes[:, ::6] = 0.
    return position, rotation, free, volumes


def references(cfg, device):
    ref = make(cfg, Reference)
    f = make(cfg, Film)
    f.bind(device)
    assert f.n == 300
    dt = cfg['sim']['mj_dt']
    mass = .172
    inertia = np.diag([.0012, .00014, .0014])
    pos, rot, free, volumes = boards(f, 17)
    largest = np.zeros(4)
    for i in range(len(pos)):
        p, a, v = pos[i], rot[i], free[i]
        r = Rotation.from_matrix(a)
        if i == 0:
            volumes[i].fill(0.)
        if i == 1:
            p[0] += 1.
        if i == 2:
            a = np.eye(3)
            r = Rotation.identity()
        if i == 3:
            p[2] = f.top+f.hb[2]
        f.volume[:] = ref.volume[:] = volumes[i]
        f.solver.volume.assign(f.volume[None])
        f.exchange.wet = bool(f.volume.any())
        opening = cfg["lift"]["opening_pressure_pa"] if i % 2 else 0.
        m = a@inertia@a.T
        k = ref.resistance(p, r, v, opening_pressure_pa=opening)
        if opening:
            solved = f.solver.couple(p, a, v, dt, opening=opening)
            f.bridge_wrench[:] = solved['bridge']
            ans = bool(solved['active'])
            if ans:
                values = f.solver.profiles.numpy()[0]
                active = values['width'] > 0.
                h = f.solver.total.numpy()[0, :36].reshape(6, 6)
                rows, capacity = values['h'][active], values['limit'][active]
                np.testing.assert_allclose(h, k, atol=2.e-7, rtol=5.e-8)
                np.testing.assert_allclose(rows, ref.yield_rows[0], atol=1.e-10)
                np.testing.assert_allclose(capacity, ref.yield_rows[1], atol=2.e-9)
                solved['velocity'] = v/2
                f.solver.result.assign(np.asarray([solved]))
                f.solver._flux()
                ref.advance(v/2, dt)
        else:
            ans = f.press(p, a, v, mass, m, dt)
            if ans:
                expected = viscous_velocity(v, mass, m, k, dt, ref.bridge_wrench)
                np.testing.assert_allclose(ans[0], expected, atol=5.e-9, rtol=1.e-8)
                np.testing.assert_allclose(ans[1], ref.bridge_wrench-k@expected, atol=5.e-7)
                ref.advance(expected, dt)
        assert bool(ans) == bool(np.any(k))
        if ans:
            tensor = f.solver.total.numpy()[0, :36].reshape(6, 6)
            np.testing.assert_allclose(tensor, k, rtol=5.e-8, atol=2.e-7)
            assert np.min(np.linalg.eigvalsh(tensor)) > -1.e-9
            np.testing.assert_allclose(f.bridge_wrench, ref.bridge_wrench, atol=1.e-10)
            q = f.solver.flux.numpy()[0]
            np.testing.assert_allclose(q, ref.edge_flux, atol=1.e-15)
            split = f.solver.split.numpy()[0]
            np.testing.assert_allclose(split, ref.split, atol=1.e-8)
            largest = np.maximum(largest, [np.max(abs(tensor-k)), np.max(abs(f.bridge_wrench-ref.bridge_wrench)),
                                            np.max(abs(q-ref.edge_flux)), np.max(abs(split-ref.split))])
    p[2] -= .01
    try:
        f.press(p, a, v, mass, m, dt)
    except RuntimeError as exc:
        assert "collapsed" in str(exc)
    else:
        raise AssertionError("a negative gap in a closed, wet joint must fail")
    f.solver.reset()
    f.solver.step()
    assert not f.solver.measure()[0]["active"]
    np.testing.assert_array_equal(f.solver.flux.numpy(), 0.)
    return dict(matrix=float(largest[0]), traction=float(largest[1]),
                flux=float(largest[2]), split=float(largest[3]))


def measure(cfg, n, device):
    f = make(cfg, Reference)
    s = StripSolver(f, n, device)
    p, a, v, volume = boards(f, n)
    dt = cfg['sim']['mj_dt']
    data = s.input
    data["position"], data["rotation"], data["free"] = p, a, v
    data["mass"], data["dt"] = .172, dt
    data["inertia"] = np.diag([.0012, .00014, .0014])
    s.boards.assign(data)
    s.volume.assign(volume)
    for _ in range(5):
        s.step()
    wp.synchronize_device(device)
    times = []
    count = 64 if n < 4096 else 10
    for _ in range(5):
        begin = time.perf_counter()
        for _ in range(count):
            s.step()
        wp.synchronize_device(device)
        times.append(time.perf_counter()-begin)
    result = s.measure()
    assert result["active"].all() and np.isfinite(result["velocity"]).all()
    for i in {0, n//2, n-1}:
        f.volume[:] = volume[i]
        k = f.resistance(p[i], Rotation.from_matrix(a[i]), v[i])
        expected = viscous_velocity(v[i], .172, data["inertia"][i], k, dt, f.bridge_wrench)
        np.testing.assert_allclose(result["velocity"][i], expected, rtol=1.e-8, atol=5.e-9)
    return dict(worlds=n, strips=f.n, nodes=len(f.quadrature[0]), window=count, windows_s=times,
                median_env_steps_s=n*count/np.median(times), median_batch_ms=np.median(times)*1.e3/count,
                peak_warp_pool_bytes=wp.get_mempool_used_mem_high(device))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/glue_two_boards.yaml").read_text())
    dev = cuda_device(options.device)
    with wp.ScopedDevice(dev):
        results = dict(device=dev.name, scope="Wet press resistance, implicit board impulse and outgoing flux "
                       "at independent prescribed states. Excludes rigid contact, lift and MPM.", errors=references(cfg, dev))
        print(results)
        for n in (1, 64, 512, 4096):
            results[str(n)] = measure(cfg, n, dev)
            print(n, results[str(n)])
    if options.output is not None:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print("PASS Reynolds strips")
