"""PVA wood glue as a Newton implicit-MPM viscoplastic fluid, fed through a squeeze-bottle nozzle.

The glue particles live in one Newton model. Rigid colliders (the boards, the vise jaws, the supports and the
bench) are Warp meshes given to ``SolverImplicitMPM.setup_collider``. Board B is a dynamic collider: the MPM solve
sees its mass and inertia, and ``body_wrenches`` returns the glue's force and torque on it for the rigid solver
(Newton's upstream ``example_mpm_twoway_coupling`` recipe). Wet-glue adhesion and friction on wood are the
collider's native ``collider_adhesion`` (Pa) and ``collider_friction``.

The bottle's contents are not simulated. Reservoir particles start inactive, and the nozzle exit activates them
slab by slab at the volumetric flow Q, with the exit velocity Q / A_orifice along the nozzle axis plus the nozzle's
own velocity (an inflow boundary condition). Q follows from the squeeze overpressure and the shared Poiseuille
``tube_resistance`` of the nozzle.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp
import trimesh

from litchisim.engine.backend.custom.hydraulics import tube_resistance

from .device_transfer import FlowProgram, Reservoir


def _box_mesh(lo, hi):
    m = trimesh.creation.box(extents=np.subtract(hi, lo))
    m.apply_translation(np.add(lo, hi) / 2)
    return np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32)


def glue_boundaries(sc, *, released=False):
    a, v, b = sc["board_a"], sc["vise"], sc["bench"]
    ca, sa = np.asarray(a["center"], float), np.asarray(a["size"], float)
    L, t, hj, z = v["jaw_length"], v["jaw_thickness"], v["jaw_height"], v["base_z"]
    ax0, ax1 = ca[0] - sa[0] / 2, ca[0] + sa[0] / 2
    rear = _box_mesh([ax0 - t, -L / 2, z], [ax0, L / 2, z + hj])
    front = _box_mesh([ax1, -L / 2, z], [ax1 + t, L / 2, z + hj])
    supports = [_box_mesh([b["x"][0], b["y"][0], -0.04], [b["x"][1], b["y"][1], 0.0])]
    for fixture in sc["guides"]:
        c, s = np.asarray(fixture["center"]), np.asarray(fixture["size"]) / 2
        supports.append(_box_mesh(c - s, c + s))
    size_b = np.asarray(sc["board_b"]["size"], float)
    upper = _box_mesh(-size_b/2, size_b/2)
    if released:
        # The translating jaw retains its original world-aligned material coordinates.
        return [rear, *supports], [_box_mesh(-sa/2, sa/2), upper, front]
    return [_box_mesh(ca-sa/2, ca+sa/2), rear, front, *supports], [upper]


@dataclass(frozen=True)
class GlueSpec:
    density: float            # kg/m3
    viscosity: float          # Pa s
    yield_stress: float       # Pa, shear yield stress
    tensile_strength: float   # Pa
    wood_adhesion: float      # Pa, wet tack on planed wood
    wood_friction: float
    voxel: float              # m, MPM grid
    spacing: float            # m, particle lattice at the orifice
    capacity: int             # reservoir particles (MPM inflow and film outflow)
    orifice_radius: float     # m
    nozzle_length: float      # m, effective Poiseuille length of the conical spout
    max_iterations: int
    yield_pressure: float = 1.0e8   # Pa, compressive cap (liquid: effectively none)
    tolerance: float = 1.0e-6

    def resistance(self) -> float:
        return tube_resistance(self.viscosity, self.nozzle_length, self.orifice_radius)


@wp.kernel
def _body_wrenches(
    dt: float,
    collider_ids: wp.array(dtype=int),
    impulses: wp.array(dtype=wp.vec3),
    positions: wp.array(dtype=wp.vec3),
    collider_body: wp.array(dtype=int),
    com_world: wp.array(dtype=wp.vec3),
    out_f: wp.array(dtype=wp.vec3),
    out_t: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    cid = collider_ids[i]
    if cid < 0 or cid >= collider_body.shape[0]:
        return
    b = collider_body[cid]
    if b < 0:
        return
    f = impulses[i] / dt
    wp.atomic_add(out_f, b, f)
    wp.atomic_add(out_t, b, wp.cross(positions[i] - com_world[b], f))


class Glue:
    """The glue particles, their wood colliders and the nozzle inflow."""

    def __init__(self, spec: GlueSpec, *, dt: float, park: np.ndarray, static_meshes, body_meshes,
                 body_mass: np.ndarray, body_inertia, body_com: np.ndarray, device=None):
        """``static_meshes``: [(vertices_world, faces)], one static collider; ``body_meshes``: [(vertices_local,
        faces)], one per dynamic body, with its mass, inertia and centre of mass in the body frame."""
        import newton
        from newton.solvers import SolverImplicitMPM

        self.spec, self.dt = spec, float(dt)
        builder = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)
        s = spec.spacing
        n = int(spec.capacity)
        self.park = np.asarray(park, float).copy()   # where inactive reservoir slots wait
        builder.add_particles(pos=np.tile(self.park, (n, 1)).tolist(), vel=np.zeros((n, 3)).tolist(),
                              mass=[spec.density * s ** 3] * n, radius=[0.5 * s] * n)
        model = builder.finalize(device=device)
        model.set_gravity(wp.vec3(0.0, 0.0, -9.81))
        model.mpm.young_modulus.fill_(1.0e15)
        model.mpm.poisson_ratio.fill_(0.3)
        model.mpm.friction.fill_(0.0)
        model.mpm.viscosity.fill_(spec.viscosity)
        # Newton yields on the Frobenius norm of the deviatoric stress; simple
        # shear tau gives sqrt(2)*tau, so the shear yield stress maps to sqrt(2)*tau_y.
        model.mpm.yield_stress.fill_(np.sqrt(2.0) * spec.yield_stress)
        model.mpm.yield_pressure.fill_(spec.yield_pressure)
        model.mpm.tensile_yield_ratio.fill_(spec.tensile_strength / spec.yield_pressure)
        if not model.device.is_cuda:
            raise ValueError("the native glue solve requires CUDA")
        self.active = 0
        self.model = model
        self._active_flag = int(newton.ParticleFlags.ACTIVE)

        cfg = SolverImplicitMPM.Config()
        # All glue particles stay above Newton's 1e12 Pa compliance cutoff.
        # Skip the unused elasticity system and its per-step host flag read.
        cfg.enable_compliance = False
        cfg.voxel_size = spec.voxel
        cfg.grid_type = "sparse"
        cfg.max_iterations = spec.max_iterations
        cfg.tolerance = spec.tolerance
        cfg.strain_basis = "P0"
        cfg.velocity_basis = "Q1"
        cfg.collider_basis = "S2"
        cfg.transfer_scheme = "apic"
        cfg.critical_fraction = 0.0
        self.solver = SolverImplicitMPM(model, cfg)

        self.state_0, self.state_1 = model.state(), model.state()
        self.set_colliders(static_meshes, body_meshes, body_mass, body_inertia, body_com)

        # inflow lattice: one slab of the orifice disk, in the nozzle frame (axis +z)
        r = spec.orifice_radius
        g = np.arange(-int(r / s), int(r / s) + 1) * s
        gx, gy = np.meshgrid(g, g)
        keep = gx ** 2 + gy ** 2 <= r ** 2
        self._disk = np.c_[gx[keep], gy[keep], np.zeros(keep.sum())]
        self._slab_volume = len(self._disk) * s ** 3
        self._slab_depth = self._slab_volume / (np.pi * r ** 2)
        self.emitted = 0            # particles from the nozzle
        self.allocated = 0          # reservoir slots used (nozzle and film outlets)
        self.emitted_volume = 0.0
        self.requested_volume = 0.0
        self._pending = 0.0
        if self._active_flag != 1:
            raise RuntimeError("packed observations require binary active flags")
        self.reservoir = Reservoir(self, self._disk)
        self._program = None
        self._tick = 0
        self.flow = 0.0

    def set_colliders(self, static_meshes, body_meshes, body_mass, body_inertia, body_com):
        """Rebind moving workpieces while retaining all native particle state."""
        import newton
        model, spec = self.model, self.spec
        self.n_bodies = len(body_meshes)
        # Body-backed colliders are read from a model's shapes: one body per board, the static set as body -1.
        cb = newton.ModelBuilder()
        for v, f in body_meshes:
            body = cb.add_body(xform=wp.transform_identity())
            cb.add_shape_mesh(body, mesh=newton.Mesh(np.asarray(v, np.float32), np.asarray(f, np.int32).ravel()))
        for v, f in static_meshes:
            cb.add_shape_mesh(-1, mesh=newton.Mesh(np.asarray(v, np.float32), np.asarray(f, np.int32).ravel()))
        self.collider_model = cb.finalize(device=model.device)
        ids = list(range(self.n_bodies)) + [-1]
        self.body_q = wp.zeros(self.n_bodies, dtype=wp.transform, device=model.device)
        self.body_qd = wp.zeros(self.n_bodies, dtype=wp.spatial_vector, device=model.device)
        self.body_com = wp.array(np.asarray(body_com, np.float32).reshape(-1, 3), dtype=wp.vec3, device=model.device)
        inv_i = [np.linalg.inv(I) if m else np.zeros((3, 3)) for I, m in zip(body_inertia, body_mass)]
        self.collider_mass = wp.array(np.asarray(body_mass, np.float32), dtype=float, device=model.device)
        self.collider_inv_i = wp.array(np.asarray(inv_i, np.float32), dtype=wp.mat33, device=model.device)
        self.solver.setup_collider(
            model=self.collider_model, collider_body_ids=ids, collider_margins=[0.0] * len(ids),
            collider_friction=[spec.wood_friction] * len(ids), collider_adhesion=[spec.wood_adhesion] * len(ids),
            body_com=self.body_com, body_mass=self.collider_mass, body_inv_inertia=self.collider_inv_i,
            body_q=self.body_q)
        material = self.solver._mpm_model
        ids = getattr(material.collider, "collider_particle_ids", None)
        if ids is not None and ids.size:
            raise ValueError("the glue reservoir supports only mesh colliders")
        if not self.active:
            model.particle_flags.zero_()
            self._notify()
        for st in (self.state_0, self.state_1):
            st.body_q, st.body_qd = self.body_q, self.body_qd
        self._com_world = wp.zeros(self.n_bodies, dtype=wp.vec3, device=model.device)
        self._f = wp.zeros(self.n_bodies, dtype=wp.vec3, device=model.device)
        self._t = wp.zeros(self.n_bodies, dtype=wp.vec3, device=model.device)

    # ------------------------------------------------------------------ inflow
    def flow_rate(self, overpressure: float) -> float:
        """Volumetric outflow (m3/s) for a squeeze overpressure (Pa).

        Poiseuille flow through the nozzle once the pressure exceeds the Bingham plug threshold 2 L tau_y / r.
        The head of the inverted bottle is balanced by the expanded air pocket in the sealed bottle (why an inverted
        bottle does not pour by itself), so only the squeeze drives the flow."""
        s = self.spec
        threshold = 2.0 * s.nozzle_length * s.yield_stress / s.orifice_radius
        return max(overpressure - threshold, 0.0) / s.resistance()

    def program_pressure(self, pressure_pa):
        """Prepare the prescribed pressure history independently of measured tip motion."""
        history = np.ascontiguousarray(pressure_pa, dtype=np.float64)
        if (history.ndim != 1 or not history.size or not np.isfinite(history).all()
                or self.allocated or self._tick):
            raise ValueError("need a finite pressure history before emission")
        pressure = wp.array(history[None], dtype=wp.float64, device=self.model.device)
        program = FlowProgram(self.spec, self._slab_volume, self.dt, pressure)
        program.integrate()
        # Only the input schedule is read at setup, never current MPM state.
        self._program = program.rates.numpy()[0], program.layers.numpy()[0]
        if int(np.sum(self._program[1])) * len(self._disk) > self.spec.capacity:
            raise RuntimeError("inlet exceeds the configured particle capacity")

    def meter(self, flow=None):
        """Number and speed of new particles from the inlet pressure schedule."""
        if flow is None:
            if self._program is None or self._tick >= len(self._program[0]):
                raise RuntimeError("missing or exhausted pressure program")
            flow, slabs = (x[self._tick] for x in self._program)
            self._tick += 1
        elif self._program is not None:
            raise ValueError("cannot combine live and prescribed inflow")
        else:
            self._pending += max(0., flow) * self.dt
            slabs = int(self._pending / self._slab_volume)
            self._pending -= slabs * self._slab_volume
        self.flow = float(flow)
        self.requested_volume += max(0., self.flow) * self.dt
        n = int(slabs)*len(self._disk)
        speed = self.flow / (np.pi * self.spec.orifice_radius**2)
        return n, speed

    def emit(self, tip, axis, tip_velocity, flow=None):
        """Release new slots at the moving tip. Retain any remainder for the next release."""
        n, speed = self.meter(flow)
        if not n:
            return 0
        if self.allocated + n > self.spec.capacity:
            raise RuntimeError("glue reservoir exhausted; raise glue.capacity")
        self.reservoir.emit(self, tip, axis, tip_velocity, n, speed)
        self._notify()
        self.emitted += n
        self.allocated += n
        self.active += n
        self.emitted_volume += n*self.spec.spacing**3
        return n

    def inject_outlet(self, positions, velocities):
        """Activate pristine slots for conserved Reynolds-to-MPM outflow."""
        n = len(positions)
        if not n:
            return
        if self.allocated + n > self.spec.capacity:
            raise RuntimeError("glue outlet capacity exhausted")
        self.reservoir.inject(self, positions, velocities)
        self._notify()
        self.allocated += n
        self.active += n

    def _notify(self):
        # Only active bits changed. Newton refreshes the masks, live volumes
        # and per-world density bound together, including empty reservoirs.
        self.solver._mpm_model.refresh_particle_flags()

    # ------------------------------------------------------------------ coupling and stepping
    def set_bodies(self, pos: np.ndarray, quat_xyzw: np.ndarray, lin_vel: np.ndarray, ang_vel: np.ndarray,
                   com_world: np.ndarray) -> None:
        """Body frames (origin, xyzw), COM linear and world angular velocities, from the rigid solver."""
        q = np.c_[np.asarray(pos, np.float32), np.asarray(quat_xyzw, np.float32)]
        qd = np.c_[np.asarray(lin_vel, np.float32), np.asarray(ang_vel, np.float32)]
        self.body_q.assign(q)
        self.body_qd.assign(qd)
        self._com_world.assign(np.asarray(com_world, np.float32))

    def step(self) -> None:
        if not self.active:
            return
        self.advance()

    def advance(self):
        self.solver.step(self.state_0, self.state_1, None, None, self.dt)
        self.state_0, self.state_1 = self.state_1, self.state_0
        for st in (self.state_0, self.state_1):
            st.body_q, st.body_qd = self.body_q, self.body_qd

    def project_contacts(self, lin_vel: np.ndarray, ang_vel: np.ndarray) -> None:
        """Native liquid boundary correction using impulse-resolved body velocities.

        The two-way solve receives free velocities with the previous fluid
        impulse removed. Its particle projection must instead extrapolate
        the collider with the newly solved reaction included.
        """
        self.body_qd.assign(np.c_[lin_vel, ang_vel].astype(np.float32))
        if self.active:
            self.project()

    def project(self):
        # Query beyond the tolerated rigid-contact overlap. This is a
        # search distance, not a collider inflation or a particle offset.
        self.solver.project_outside(self.state_0, self.state_0, self.dt,
                                    gap=max(0.002, 4 * self.spec.voxel))

    def body_wrenches(self) -> tuple[np.ndarray, np.ndarray]:
        """Force and torque (about the COM, world frame) the glue applied to each body over the last step."""
        if not self.active:
            return np.zeros((self.n_bodies, 3)), np.zeros((self.n_bodies, 3))
        self.collect()
        return self._f.numpy().astype(float), self._t.numpy().astype(float)

    def collect(self):
        imp, pos, cid = self.solver.collect_collider_impulses(self.state_0)
        self._f.zero_()
        self._t.zero_()
        wp.launch(_body_wrenches, dim=cid.shape[0],
                  inputs=[self.dt, cid, imp, pos, self.solver.collider_body_index, self._com_world],
                  outputs=[self._f, self._t], device=self.model.device)

    def positions(self) -> np.ndarray:
        """World positions of the active glue (nozzle and film outflow)."""
        return self.reservoir.positions(self)
