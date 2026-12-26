"""Task-local incompressible Reynolds squeeze film between the two pine edges.

The joint is split into 1 mm longitudinal strips, each holding a liquid volume with a centred, partially filled
wet width. For a parallel strip, atmospheric pressure at both wet edges gives
F = -mu * width**3 * dy / h**3 * dh/dt. Its rotational counterpart follows by integrating the same
parabolic/cubic pressure solution over the actual tilted gap; Couette drag is integrated over the wet area. The
resulting positive resistance matrix is applied as a passive implicit impulse after native MuJoCo rigid contact
(``Cell.step``).

Liquid leaving the joint can wet the lower pine edge. Its weight is supported by contact-line pinning
and wall shear up to yield. Overflow returns to MPM. The wet gap also exerts finite capillary traction
on the movable board. These strip approximations concern uncured glue.
"""
from __future__ import annotations

import numpy as np


class Film:
    def __init__(self, scene, viscosity, spacing, strip_size=0.001, *, density=1100., yield_stress=0.,
                 adhesion=0., surface_tension=0., contact_angle_deg=60., pinning_delta_cos=0.):
        a = scene["board_a"]
        self.c = np.asarray(a["center"], float)
        self.ha = np.asarray(a["size"], float) / 2
        self.hb = np.asarray(scene["board_b"]["size"], float) / 2
        self.top = self.c[2] + self.ha[2]
        self.mu, self.spacing = float(viscosity), float(spacing)
        self.n = int(round(2 * self.ha[1] / strip_size))
        self.dy = 2 * self.ha[1] / self.n
        self.y = self.c[1] - self.ha[1] + (np.arange(self.n) + 0.5) * self.dy
        self.volume = np.zeros(self.n)
        self.edge = np.zeros((self.n, 2))  # A's material frame, columns -X and +X
        self.bridge_wrench = np.zeros(6)
        self.adhesion = adhesion
        self.yield_stress = yield_stress
        self.gamma_cos = surface_tension*np.cos(np.deg2rad(contact_angle_deg))
        # Quarter-round wet ridge: rho*g*pi*r^2/4 = wall shear*r + gamma*delta_cos,
        # per metre along the contact line. Both yield and wall slip limit the shear.
        weight = density*9.81*np.pi/4
        shear = min(yield_stress, adhesion)
        limit_r = (shear + np.sqrt(shear**2 + 4*weight*surface_tension*pinning_delta_cos))/(2*weight)
        self.edge_capacity = np.pi/4*limit_r**2*self.dy
        self.pending = np.zeros((self.n, 2))
        self.out_count = np.zeros((self.n, 2), np.int64)
        self.captured = 0.0
        self.released = 0.0
        self.max_balance_error = 0.0
        self.quadrature = np.polynomial.legendre.leggauss(12)
        self.split = np.full((self.n, 2), .5)
        # Reynolds edge flux integrated over the solved board velocity since
        # the last drain (m^3 per unit strip length).
        self.edge_flux = np.zeros((self.n, 2))
        self.solver = self.exchange = None

    def geometry(self, p, r):
        normal = r.as_matrix()[:, 2]
        if normal[2] < 0.98:
            raise ValueError("Reynolds film requires an upright, nearly parallel board")
        # Intersect each world-Y strip with the actual rotated bottom face.
        # A small yaw matters for a long, narrow edge joint.
        left = np.full(self.n, self.c[0]-self.ha[0])
        right = np.full(self.n, self.c[0]+self.ha[0])
        matrix = r.as_matrix()
        dy = self.y-p[1]
        for axis in (0, 1):
            slope = matrix[0, axis]-matrix[2, axis]*normal[0]/normal[2]
            intercept = matrix[1, axis]*dy+matrix[2, axis]*(-self.hb[2]-normal[1]*dy)/normal[2]
            if abs(slope) < 1e-12:
                right = np.where(np.abs(intercept) <= self.hb[axis], right, left)
            else:
                lo = p[0]+(-self.hb[axis]-intercept)/slope
                hi = p[0]+(self.hb[axis]-intercept)/slope
                left = np.maximum(left, np.minimum(lo, hi))
                right = np.minimum(right, np.maximum(lo, hi))
        x = (left+right)/2
        z = p[2] + (-self.hb[2] - (x - p[0])*normal[0]
                    - (self.y - p[1])*normal[1]) / normal[2]
        points = np.c_[x, self.y, z]
        width = np.maximum(right-left, 0.0)
        return z-self.top, width, points

    @property
    def wet(self):
        if self.exchange is not None:
            return self.exchange.wet
        return bool(np.any(self.volume))

    def transfer(self, glue, p, r, dt, *, board_motion=None):
        """Couple at the MPM rate. Dry and distant boards have no inlet."""
        if self.exchange is None:
            raise RuntimeError("wet strips require the device of the liquid solver")
        extent = np.abs(r.as_matrix()) @ self.hb
        near = bool(glue.active and p[2]-extent[2] <= self.top+.0035
                    and abs(p[0]-self.c[0]) <= extent[0]+self.ha[0]
                    and abs(p[1]-self.c[1]) <= extent[1]+self.ha[1])
        if near or self.wet:
            self.exchange.update(self, glue, p, r, dt, board_motion, near)

    def observe(self):
        """Refresh recorded volumes only at the native frame boundary."""
        if self.exchange is not None:
            self.exchange.observe(self)

    def bind(self, device):
        from .device_exchange import StripExchange
        from .device_film import StripSolver

        self.solver = StripSolver(self, 1, device)
        self.exchange = StripExchange(self, self.solver)
        self.solver.volume.assign(self.volume[None, :])
        self.exchange.s.edge.assign(self.edge[None])
        self.exchange.s.pending.assign(self.pending[None])
        self.exchange.s.serial.assign(self.out_count[None].astype(np.int32))
        self.exchange.s.amounts.assign(np.array([[self.captured, self.released, self.max_balance_error]]))
        self.exchange.wet = bool(self.volume.any())

    def press(self, p, rotation, free, mass, inertia, dt):
        """Return the solved velocity and film wrench for the movable board."""
        if not self.wet:
            self.bridge_wrench.fill(0.)
            return None
        if self.solver is None:
            raise RuntimeError("wet strips require the device of the liquid solver")
        answer = self.solver.couple(p, rotation, free, dt, mass=mass, inertia=inertia)
        self.bridge_wrench[:] = answer['bridge']
        if not answer['active']:
            return None
        return answer['velocity'].copy(), answer['wrench'].copy()

    def report(self):
        return dict(film_volume_ml=float(self.volume.sum()*1e6),
                    wet_edge_ml=float(self.edge.sum()*1e6),
                    film_pending_ml=float(self.pending.sum()*1e6),
                    film_captured_ml=float(self.captured*1e6),
                    film_released_ml=float(self.released*1e6),
                    film_balance_error_ml=float(self.max_balance_error*1e6))
