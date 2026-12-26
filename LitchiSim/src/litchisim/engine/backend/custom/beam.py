"""Small-displacement Timoshenko equilibrium and vibration of a prismatic beam."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class BeamEquilibrium:
    deflection_m: np.ndarray
    rotation_rad: np.ndarray
    support_reactions_n: np.ndarray
    constraint_force_n: float


def _stations(stations_m):
    x = np.array(stations_m, dtype=float, copy=True)
    if x.ndim != 1 or len(x) < 3 or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        raise ValueError("stations_m must be at least three strictly increasing finite coordinates")
    return x


def _beam_stiffness(x, bending_rigidity_nm2, shear_rigidity_n):
    ei, kga = float(bending_rigidity_nm2), float(shear_rigidity_n)
    if not np.isfinite([ei, kga]).all() or min(ei, kga) <= 0:
        raise ValueError("bending and shear rigidities must be finite and positive")

    lengths = np.diff(x)
    bend = np.tile([0., -1., 0., 1.], (len(lengths), 1))
    shear = np.tile([-1., 0., 1., 0.], (len(lengths), 1))
    shear[:, 1::2] = -.5 * lengths[:, None]
    # Midpoint integration of shear avoids artificial stiffness in slender beams.
    local = (ei * bend[:, :, None] * bend[:, None, :]
             + kga * shear[:, :, None] * shear[:, None, :]) / lengths[:, None, None]
    dofs = 2 * np.arange(len(lengths))[:, None] + np.arange(4)
    rows = np.broadcast_to(dofs[:, :, None], local.shape)
    cols = np.broadcast_to(dofs[:, None, :], local.shape)
    return coo_matrix((local.ravel(), (rows.ravel(), cols.ravel())),
                      shape=(2 * len(x), 2 * len(x))).tocsc()


@dataclass(frozen=True)
class BeamModes:
    frequencies_hz: np.ndarray
    transverse_shapes: np.ndarray


def free_bending_modes(stations_m, *, bending_rigidity_nm2, shear_rigidity_n,
                       line_mass_kg_m, rotary_inertia_kg_m, count=3):
    """Mass-normalized modes of a free prismatic bar on the same Timoshenko mesh.

    The translational line mass is rho*A (kg/m) and the rotary inertia per unit
    length is rho*I (kg*m). The two zero-frequency rigid modes are discarded.
    """
    from scipy.linalg import eigh

    x = _stations(stations_m)
    if isinstance(count, bool) or not isinstance(count, Integral) or not 1 <= count <= 2*len(x)-2:
        raise ValueError("count exceeds the available elastic modes")
    if not np.isfinite([line_mass_kg_m, rotary_inertia_kg_m]).all() or min(line_mass_kg_m, rotary_inertia_kg_m) <= 0:
        raise ValueError("line mass and rotary inertia must be finite and positive")
    stiffness = _beam_stiffness(x, bending_rigidity_nm2, shear_rigidity_n)
    lengths = np.diff(x)
    weights = np.zeros(len(x))
    weights[:-1] += .5*lengths
    weights[1:] += .5*lengths
    mass = (weights[:,None]*[line_mass_kg_m, rotary_inertia_kg_m]).ravel()
    values, modes = eigh(stiffness.toarray(), np.diag(mass), subset_by_index=(2,1+count))
    return BeamModes(np.sqrt(values)/(2*np.pi), modes[::2])


class SupportedBeam:
    """Two freely rotating vertical supports. Deflection and applied loads are positive down.

    Stations are longitudinal coordinates in metres. Each station has a transverse
    displacement and an independent section rotation. Support reactions are positive up.
    """

    def __init__(self, stations_m, supports, *, bending_rigidity_nm2, shear_rigidity_n):
        x = _stations(stations_m)
        supports = tuple(supports)
        if (len(supports) != 2 or any(isinstance(i, bool) or not isinstance(i, Integral) for i in supports)
                or not 0 <= supports[0] < supports[1] < len(x)):
            raise ValueError("supports must be two distinct, ordered station indices")
        self.stations_m = x
        self.support_dofs = 2 * np.asarray(supports, dtype=int)
        self.stiffness = _beam_stiffness(x, bending_rigidity_nm2, shear_rigidity_n)
        self.free = np.ones(2 * len(x), dtype=bool)
        self.free[self.support_dofs] = False
        self._factor = None

    @property
    def factor(self):
        # Only the sparse CPU reference needs a host factorization.
        if self._factor is None:
            self._factor = splu(self.stiffness[self.free][:, self.free])
        return self._factor

    def uniform_load(self, newtons_per_metre):
        """Consistent nodal forces from a uniform transverse line load."""
        if not np.isfinite(newtons_per_metre):
            raise ValueError("line load must be finite")
        half = 0.5 * np.diff(self.stations_m) * newtons_per_metre
        loads = np.zeros(len(self.stations_m))
        loads[:-1] += half
        loads[1:] += half
        return loads

    def solve(self, nodal_loads_n, *, prescribed=None):
        """Solve equilibrium, optionally imposing (station index, deflection in metres).

        The additional constraint returns its signed force. A caller can use the sign
        and the free solution to implement separation at a unilateral loading nose.
        """
        loads = np.asarray(nodal_loads_n, dtype=float)
        if loads.shape != self.stations_m.shape or not np.isfinite(loads).all():
            raise ValueError("provide one finite transverse force per station")
        force = np.zeros(2 * len(loads))
        force[::2] = loads
        u = np.zeros_like(force)
        u[self.free] = self.factor.solve(force[self.free])
        constraint_force = 0.0
        if prescribed is not None:
            index, depth = prescribed
            if (isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(loads)
                    or not self.free[2 * index] or not np.isfinite(depth)):
                raise ValueError("prescribed displacement requires a free station and a finite depth")
            dof = 2 * index
            unit = np.zeros_like(force)
            unit[dof] = 1.
            compliance = np.zeros_like(u)
            compliance[self.free] = self.factor.solve(unit[self.free])
            constraint_force = float((depth - u[dof]) / compliance[dof])
            u += constraint_force * compliance
            force[dof] += constraint_force

        reactions = (force - self.stiffness @ u)[self.support_dofs]
        return BeamEquilibrium(u[::2], u[1::2], reactions, constraint_force)

    def point_load_response(self, nodal_loads_n, station, *, device=None):
        """Factor a fixed tare and a variable point load into two equilibria.

        Rebuild after changing the stiffness, supports, tare or loading station.
        The general sparse solve remains available for changing load patterns.
        """
        if (
            isinstance(station, bool)
            or not isinstance(station, Integral)
            or not 0 <= station < len(self.stations_m)
            or not self.free[2 * station]
        ):
            raise ValueError("the load station must be a free transverse DOF")
        if device is not None:
            from .beam_batch import cuda_response

            return cuda_response(self, nodal_loads_n, int(station), device)
        tare = self.solve(nodal_loads_n)
        load = np.zeros_like(self.stations_m)
        load[station] = 1.0
        return PointLoadResponse(int(station), tare, self.solve(load), float(np.sum(nodal_loads_n)))


@dataclass(frozen=True)
class PointLoadResponse:
    """Affine response of an elastic beam to a single free actuator."""

    station: int
    tare: BeamEquilibrium
    unit: BeamEquilibrium
    weight_n: float

    @property
    def compliance(self):
        return float(self.unit.deflection_m[self.station])

    def at_force(self, force_n, *, constrained=False):
        force = float(force_n)
        if not np.isfinite(force):
            raise ValueError("point force must be finite")
        a, b = self.tare, self.unit
        return BeamEquilibrium(
            a.deflection_m + force * b.deflection_m,
            a.rotation_rad + force * b.rotation_rad,
            a.support_reactions_n + force * b.support_reactions_n,
            force if constrained else 0.0,
        )

    def at_depth(self, depth_m, *, unilateral=False):
        """Impose a deflection. An optional unilateral nose can push but cannot pull."""
        depth = float(depth_m)
        if not np.isfinite(depth):
            raise ValueError("prescribed depth must be finite")
        force = (depth - self.tare.deflection_m[self.station]) / self.compliance
        if unilateral and force <= 0.0:
            return self.tare
        return self.at_force(force, constrained=True)

    def batch(self, amplitudes, *, device, displacement=False, offset=0.0):
        """Create independent Warp worlds with shared stiffness and support geometry."""
        from .beam_batch import PointLoadBatch

        return PointLoadBatch(self, amplitudes, device=device, displacement=displacement, offset=offset)
