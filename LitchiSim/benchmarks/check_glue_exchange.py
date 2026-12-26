"""Check the CUDA wet-edge exchange against offline volume and outlet balances."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
import yaml

from benchmarks.check_reynolds import make
from demos.industrial.glue_two_boards.device_exchange import StripExchange
from demos.industrial.glue_two_boards.device_film import StripSolver
from demos.industrial.glue_two_boards.film import Film
from litchisim.engine.backend.custom.device import cuda_device


def reference(self, p, r, dt, board_motion):
    """The original finite-volume outlet in strip, side and particle order."""
    h, width, points = self.geometry(p, r)
    capacity = np.maximum(h, 0)*width*self.dy
    out = np.maximum(self.volume-capacity, 0)
    self.volume -= out
    total_flux = self.edge_flux.sum(axis=1, keepdims=True)
    split = np.divide(self.edge_flux, total_flux, out=self.split.copy(), where=total_flux > 0)
    outlet = points[:, 0, None] + width[:, None]*np.array([-.5, .5])
    corner = self.c[0] + self.ha[0]*np.array([-1., 1.])
    on_face = (width[:, None] > 0) & (np.abs(outlet-corner) <= self.spacing/2)
    discharge = out[:, None]*split
    held = np.minimum(discharge, np.maximum(self.edge_capacity-self.edge, 0))*on_face
    self.edge += held
    self.pending += discharge-held
    dv = self.spacing**3
    positions, velocities = [], []
    for j, side in np.argwhere(self.pending >= dv):
        n = int(self.pending[j, side]/dv)
        self.pending[j, side] -= n*dv
        self.released += n*dv
        index = self.out_count[j, side]+np.arange(n)
        self.out_count[j, side] += n
        sign = 2*side-1
        # A finite-volume outlet at the real edge. One half particle of
        # quadrature support lies outside the wall; no display bead added.
        xedge = points[j, 0]+sign*width[j]/2
        yy = self.y[j]+((index % 4+0.5)/4-0.5)*self.dy
        normal = r.as_matrix()[:, 2]
        gap = max(h[j]-(xedge-points[j,0])*normal[0]/normal[2], 0.0)
        zz = self.top+gap*((index*0.61803398875) % 1)
        # Launch only the actual discharged volume through an MPM-resolvable
        # section. A saturated face sheds from the lower contact line at rest.
        speed = n*dv/(dt*self.dy*max(gap, self.spacing))
        if on_face[j, side] and self.edge[j, side] > 0:
            radius = np.sqrt(4*self.edge[j, side]/(np.pi*self.dy))
            xedge = corner[side]
            zz = np.full(n, self.top-radius)
            speed = 0.
        xx = np.full(n, xedge+sign*self.spacing/2)
        positions.append(np.c_[xx, yy, zz])
        velocities.append(np.tile([sign*speed, 0., 0.], (n, 1)))
    self.edge_flux[:] = 0.0
    if positions:
        pos, vel = np.concatenate(positions), np.concatenate(velocities)
        if board_motion is not None:
            pa, ra, va, wa = board_motion
            arm = ra.apply(pos-self.c)
            pos, vel = pa+arm, va+np.cross(wa, arm)+ra.apply(vel)
        return pos, vel
    return np.empty((0, 3)), np.empty((0, 3))


def compare(cfg, dev, moving):
    n = 12000
    g = SimpleNamespace(
        active=0, allocated=0, _active_flag=1, _notify=lambda: None,
        spec=SimpleNamespace(capacity=n),
        model=SimpleNamespace(device=dev, particle_flags=wp.zeros(n, dtype=int)),
        state_0=SimpleNamespace(particle_q=wp.empty(n, dtype=wp.vec3), particle_qd=wp.empty(n, dtype=wp.vec3)),
    )
    f, expected = make(cfg, Film), make(cfg, Film)
    p = f.c+[.001, .0001, f.ha[2]+f.hb[2]+.00035]
    r = Rotation.from_rotvec([.0003, -.0005, -.005])
    motion = None
    if moving:
        motion = (f.c+[.1, -.05, .03], Rotation.from_rotvec([.15, -.23, .04]),
                  np.array([.031, .02, .01]), np.array([.2, .3, .1]))
    dt = cfg["sim"]["mpm_every"]*cfg["sim"]["mj_dt"]
    h, width, _ = f.geometry(p, r)
    dv = f.spacing**3
    for film in (f, expected):
        film.volume[:] = h*width*f.dy + dv*10.137
        film.edge[::2] = f.edge_capacity-dv*1.366
        film.pending[:, 1] = dv*.29
        film.out_count[:, 0] = np.arange(f.n)+5
        film.edge_flux[::2] = [4.e-8, 9.e-8]
        film.split[1::2] = [.42, .58]
        film.captured = float(film.volume.sum()+film.edge.sum()+film.pending.sum())
    f.bind(dev)
    f.solver.flux.assign(f.edge_flux[None])
    f.solver.split.assign(f.split[None])
    pos, vel = reference(expected, p, r, dt, motion)
    f.exchange.update(f, g, p, r, dt, motion, False)
    f.observe()
    assert len(pos) == g.active == g.allocated and g.active > f.n
    for field in ("pending", "volume", "edge", "out_count"):
        np.testing.assert_allclose(getattr(f, field), getattr(expected, field), atol=5.e-20, rtol=1.e-11)
    observed = g.state_0.particle_q.numpy()[:g.active]
    speed = g.state_0.particle_qd.numpy()[:g.active]
    np.testing.assert_allclose(observed, pos.astype(np.float32), atol=2.e-8, rtol=2.e-7)
    np.testing.assert_allclose(speed, vel.astype(np.float32), atol=2.e-8, rtol=2.e-7)
    assert f.max_balance_error < 1.e-16
    np.testing.assert_array_equal(g.model.particle_flags.numpy(), np.arange(n) < g.active)
    np.testing.assert_array_equal(f.solver.flux.numpy(), 0.)
    assert abs(f.released-g.active*dv) < 1.e-16
    f.exchange.reset()
    f.observe()
    assert not f.wet and not f.edge.any() and not f.pending.any() and not f.volume.any()
    return dict(outlets=g.active, position_error_m=float(np.max(abs(observed-pos))),
                velocity_error_m_s=float(np.max(abs(speed-vel))))


def measure(cfg, n, dev):
    f = make(cfg, Film)
    solver = StripSolver(f, n, dev)
    transfer = StripExchange(f, solver)
    s = transfer.s
    sizes = np.zeros((n, f.n, 7), dtype=np.float64)
    sizes[:, :, 0] = np.linspace(.0003, .0005, n)[:, None]
    sizes[:, :, 1] = .008
    sizes[:, :, 6] = f.c[0]
    s.limits.assign(sizes)
    hits = np.zeros((n, f.n, 3), dtype=np.int32)
    hits[:, :, 0] = 8
    hits[np.arange(n), np.arange(n)%f.n, 0] += np.arange(n)%7
    s.admissions.assign(hits)
    with wp.ScopedCapture(device=dev) as graph:
        transfer.transport()
    times = []
    count = 48
    for k in range(6):
        start = time.perf_counter()
        for _ in range(count):
            wp.capture_launch(graph.graph)
        wp.synchronize_device(dev)
        if k:
            times.append(time.perf_counter()-start)
    change = s.change.numpy()
    np.testing.assert_array_equal(change[:, 0], hits[:, :, 0].sum(axis=1))
    totals = s.amounts.numpy()
    np.testing.assert_allclose(totals[:, 0], change[:, 0]*count*6*f.spacing**3, rtol=1.e-11)
    assert np.all(totals[:, 1] > 0.) and np.max(totals[:, 2]) < 1.e-16
    assert np.all(s.pending.numpy() < f.spacing**3)
    return dict(worlds=n, window=count, windows_s=times, strips=f.n, max_error_m3=float(totals[:, 2].max()),
                median_env_steps_s=n*count/np.median(times), median_batch_ms=np.median(times)*1.e3/count,
                peak_warp_pool_bytes=wp.get_mempool_used_mem_high(dev))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/glue_two_boards.yaml").read_text())
    dev = cuda_device(options.device)
    with wp.ScopedDevice(dev):
        out = dict(device=dev.name, scope="Strip balance, partition and stable discharge offsets at prescribed "
                   "admission counts. Excludes MPM, particle classification and rigid integration.",
                   stationary=compare(cfg, dev, False), moving=compare(cfg, dev, True))
        print(out, flush=True)
        for n in (1, 64, 512, 4096):
            out[str(n)] = measure(cfg, n, dev)
            print(n, out[str(n)], flush=True)
    if options.output:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    print("PASS volume and outlet transfer")
