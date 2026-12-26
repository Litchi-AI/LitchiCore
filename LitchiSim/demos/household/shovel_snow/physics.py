"""Snow patch and shovel boundary on the shared Newton implicit-MPM solver.

``SnowPatchSolver`` is ``NewtonMPMSolver`` with a task-specific particle volume: a snow slab sampled
under a gently undulating height field, with strength and density scattered on one smooth log-normal
field. Newton's snow rheology (Drucker-Prager yield with cohesion and tensile cut-off, scaled by
plastic compaction through ``hardening``) comes from the shared ``MPMMaterialSpec``; the initial
plastic compaction ``Jp`` is set on both states before the first step, as in Newton's snow example.
The paving is the solver's closed ground box (top at z = 0) with Coulomb friction plus adhesion.

``ShovelBoundary`` is an ``MPMModelExtension``: one kinematic body carrying the closed blade/rim/
lower-shaft solid as a mesh collider (Coulomb friction ``shovel_friction``). Before every substep
it sets the body pose at the substep start and matching rigid velocity in both buffers;
Newton's ``project_outside`` extrapolates that pose to the substep end,
so the solver sees the true wall velocity.

``SinterBondDamage`` is a second extension: brittle, irreversible bond breakage. Particles whose
plastic volume strain passes the fracture strain become cohesionless frictional snow.
"""
from __future__ import annotations

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.newton_mpm import MPMMaterialSpec, NewtonMPMSolver, ParticleVolumeSpec

from .shovel import ShovelSpec, collider_mesh
from .snowpack import cover_height, in_patch, in_pile

_MATERIAL_KEYS = ("young_modulus", "poisson_ratio", "yield_stress", "yield_pressure", "tensile_yield_ratio",
                  "viscosity", "friction", "hardening", "dilatancy", "damping")


class SnowPatchSolver(NewtonMPMSolver):
    """The shared solver with the snow slab as its particle volume.

    The patch is the part of the driveway's snow cover (``snowpack.cover_height``) inside its x/y
    ranges, given in a local frame at ``origin`` (x, y on the paving) turned by ``yaw_deg`` about z:
    the shovel's start frame. Beyond the far and side edges the same cover continues as static,
    render-only snow, so those edges are never free surfaces in the picture.
    """

    def __init__(self, snow_cfg: dict, origin, yaw_deg: float, **kwargs):
        # Newton's averaged-normal sign can misclassify the thin wear-strip
        # junction. Select its existing closed-mesh sign query before compiling
        # any MPM kernels. This private switch is process-wide: run this demo in
        # its own process, as the CLI does. No vendor kernel is replaced.
        from newton._src.solvers.implicit_mpm import rasterized_collisions

        if not hasattr(rasterized_collisions, "_SDF_SIGN_FROM_AVERAGE_NORMAL"):
            raise RuntimeError("shovel_snow requires Newton's closed-mesh SDF sign option")
        rasterized_collisions._SDF_SIGN_FROM_AVERAGE_NORMAL = False
        # Warp resolves wp.static at decoration time, before the switch above.
        # Rebuild this function's compiler representation from its unchanged
        # upstream source, then invalidate the module's compiled hash.
        query = rasterized_collisions._query_collider_sdf
        query.adj = type(query.adj)(query.func, is_user_function=True)
        query.module.mark_modified()
        if query.adj.resolved_static_expressions.get("_SDF_SIGN_FROM_AVERAGE_NORMAL") is not False:
            raise RuntimeError("Newton closed-mesh SDF sign was not selected by Warp")
        self._snow_cfg = snow_cfg
        self._origin = np.array([float(origin[0]), float(origin[1]), 0.0])
        self._frame = Rotation.from_euler("z", float(yaw_deg), degrees=True)
        volume = ParticleVolumeSpec(center=tuple(self._origin), radius_xy=1.0,
                                    half_height=0.5 * snow_cfg["depth"], density=float(snow_cfg["density"]))
        material = MPMMaterialSpec(**{k: float(snow_cfg[k]) for k in _MATERIAL_KEYS})
        super().__init__(volume, material, None, ground_box_extents=(10.0, 10.0, 0.2), **kwargs)
        # Newton discovers the colliders as [static shapes (the paving), each body with shapes (the shovel)].
        # Re-register them with the snow/paving bond: a cohesive interface (adhesion, Pa) under Coulomb friction.
        if self.model.body_count != 1:
            raise ValueError("shovel_snow: expected exactly one kinematic body (the shovel)")
        self.solver.setup_collider(
            collider_adhesion=[float(snow_cfg["ground_adhesion"]), float(snow_cfg["shovel_adhesion"])],
            # One-millimetre projection clearance covers the linearized moving
            # boundary error, without changing the physical 5 mm blade geometry.
            collider_projection_threshold=[0.0, -0.001],
            body_mass=wp.zeros_like(self.model.body_mass), body_q=self.state_0.body_q)
        jp0 = float(snow_cfg["initial_jp"])
        self.state_0.mpm.particle_Jp.fill_(jp0)
        self.state_1.mpm.particle_Jp.fill_(jp0)
        self._vary_strength(float(snow_cfg["strength_cov"]), float(snow_cfg["strength_length"]))

    def out_of_grid_count(self, positions: np.ndarray) -> int:
        """Newton leaves particles outside the fixed grid unbinned on subsequent steps."""
        grid = self.solver._scratchpad.grid
        outside = (positions < np.asarray(grid.bounds_lo)) | (positions > np.asarray(grid.bounds_hi))
        return int(np.count_nonzero(np.any(outside, axis=1)))

    def _vary_strength(self, cov: float, length: float) -> None:
        """Scale each particle's yield pressure and cohesion by the smooth log-normal ``_field``.

        Field snow strength scatters with a coefficient of variation ``cov`` (Jamieson & Johnston:
        15-20 %) over a correlation length of a few crystal-cluster sizes; the mean is unchanged.
        """
        factor = _field(self.particles_np().astype(np.float64), cov, length)
        for name in ("yield_pressure", "yield_stress"):
            values = getattr(self.model.mpm, name)
            values.assign((values.numpy() * factor).astype(np.float32))

    def emit_volume(self, builder, spec, *, voxel_size, particles_per_cell, seed):
        cfg, pile = self._snow_cfg, self._snow_cfg["pile"]
        h = voxel_size / float(particles_per_cell)
        (x0, x1), (y0, y1) = cfg["x_range"], cfg["y_range"]
        top = max(float(cfg["depth"]) + float(cfg["surface_noise"]) * 2.5, 1.2 * float(pile["height"]))
        axes = [np.arange(a + 0.5 * h, b, h) for a, b in ((x0, x1), (y0, y1), (0.0, top))]
        pts = np.stack(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).T
        rng = np.random.default_rng(seed)
        pts += (rng.random(pts.shape) - 0.5) * float(cfg["jitter"]) * h
        pts[:, 2] = np.maximum(pts[:, 2], 0.5 * h)
        keep = in_patch(cfg, pts[:, 0], pts[:, 1]) & (pts[:, 2] < cover_height(cfg, pts[:, 0], pts[:, 1]))
        keep |= in_pile(pile, pts[:, 0], pts[:, 1], pts[:, 2])
        pts = self._frame.apply(pts[keep]) + self._origin
        if len(pts) == 0:
            raise ValueError("shovel_snow: the snow patch contains no particles")
        # Density scatters with the strength field (same positions and seed), mean unchanged.
        mass = h ** 3 * spec.density * np.ones(len(pts))
        mass *= _field(pts, float(cfg["density_cov"]), float(cfg["strength_length"]))
        builder.add_particles(pos=pts.tolist(), vel=np.zeros_like(pts).tolist(),
                              mass=mass.tolist(), radius=[0.5 * h] * len(pts))
        return int(len(pts))


def _field(x: np.ndarray, cov: float, length: float, seed: int = 5) -> np.ndarray:
    """Smooth log-normal factor (mean 1, coefficient of variation ``cov``) at points ``x``."""
    rng = np.random.default_rng(seed)
    n = np.zeros(len(x))
    for _ in range(24):
        k = rng.normal(size=3)
        k *= rng.uniform(0.6, 1.6) * 2.0 * np.pi / length / np.linalg.norm(k)
        n += np.cos(x @ k + rng.uniform(0.0, 2.0 * np.pi))
    n /= n.std()
    sigma = np.sqrt(np.log(1.0 + cov * cov))
    return np.exp(sigma * n - 0.5 * sigma * sigma)


@wp.kernel
def _break_bonds(jp: wp.array(dtype=float), log_jp0: float, strain: float, cap_scale: float,
                 broken: wp.array(dtype=wp.int32), yield_pressure: wp.array(dtype=float),
                 yield_stress: wp.array(dtype=float), tensile_ratio: wp.array(dtype=float),
                 hardening: wp.array(dtype=float)):
    i = wp.tid()
    if broken[i] != 0:
        return
    if wp.abs(wp.log(jp[i]) - log_jp0) > strain:
        broken[i] = 1
        # Friction-only granular snow: cohesion and tensile cut-off gone, pressure cap
        # frozen at the intact value so the Drucker-Prager friction cone stays in force.
        yield_pressure[i] = yield_pressure[i] * cap_scale
        yield_stress[i] = 0.0
        tensile_ratio[i] = 0.0
        hardening[i] = 0.0


class SinterBondDamage:
    """Irreversible loss of the snow's sinter bonds (``MPMModelExtension``).

    Cold dry snow is ice grains joined by sintered necks. Once a particle's plastic volume
    strain ``|ln(Jp / Jp0)|`` passes ``fracture_strain`` (tensile or shear dilation, or crushing),
    its necks are broken and do not regrow on the time scale of a shovel stroke: the particle
    keeps its friction angle but loses cohesion and tensile strength for good, so broken pieces
    no longer bond again when they touch or are re-compacted (Newton's hardening law alone would
    restore strength under re-compaction). Runs before every substep on the solver's own arrays.
    """

    def __init__(self, fracture_strain: float, initial_jp: float, hardening: float):
        if fracture_strain <= 0.0:
            raise ValueError("shovel_snow: fracture_strain must be positive")
        self.strain = float(fracture_strain)
        self.log_jp0 = float(np.log(initial_jp))
        self.cap_scale = float(np.sinh(-hardening * self.log_jp0)) if hardening > 0.0 else 1.0

    def add_to_builder(self, builder, newton) -> None:
        pass

    def bind(self, model, state_0, state_1) -> None:
        self.mpm = model.mpm
        self.broken = wp.zeros(model.particle_count, dtype=wp.int32, device=model.device)

    def before_substep(self, state, dt: float) -> None:
        m = self.mpm
        wp.launch(_break_bonds, dim=self.broken.shape[0],
                  inputs=[state.mpm.particle_Jp, self.log_jp0, self.strain, self.cap_scale, self.broken,
                          m.yield_pressure, m.yield_stress, m.tensile_yield_ratio, m.hardening],
                  device=self.broken.device)

    def break_where(self, mask: np.ndarray) -> None:
        """Start ``mask`` particles bond-free (a cohesionless basal layer of faceted grains)."""
        m = self.mpm
        broken = self.broken.numpy()
        new = np.asarray(mask, bool) & (broken == 0)
        for name, scale in (("yield_pressure", self.cap_scale), ("yield_stress", 0.0),
                            ("tensile_yield_ratio", 0.0), ("hardening", 0.0)):
            values = getattr(m, name).numpy()
            values[new] *= scale
            getattr(m, name).assign(values)
        broken[new] = 1
        self.broken.assign(broken)

    def broken_fraction(self) -> float:
        return float(self.broken.numpy().mean())


class ShovelBoundary:
    """Kinematic shovel solid driven by ``pose_fn(t) -> (position, rotation matrix)``."""

    def __init__(self, spec: ShovelSpec, pose_fn, *, friction: float, sub_dt: float):
        self.spec = spec
        self.pose_fn = pose_fn
        self.friction = float(friction)
        self.sub_dt = float(sub_dt)
        self.time = 0.0
        self.frozen = True        # warm-up: the shovel rests at its start pose
        self.body = None
        self.mesh = collider_mesh(spec)

    def add_to_builder(self, builder, newton) -> None:
        p, R = self.pose_fn(0.0)
        q = Rotation.from_matrix(R).as_quat()
        self.body = int(builder.add_body(xform=wp.transform(wp.vec3(*p), wp.quat(*q)), label="shovel"))
        mesh = newton.Mesh(np.asarray(self.mesh.vertices, np.float32), np.asarray(self.mesh.faces, np.int32).ravel(),
                           compute_inertia=False)
        builder.add_shape_mesh(body=self.body, mesh=mesh,
                               cfg=newton.ModelBuilder.ShapeConfig(mu=self.friction, density=0.0, margin=0.0))

    def bind(self, model, state_0, state_1) -> None:
        self.states = (state_0, state_1)
        self.n_bodies = int(model.body_count)

    def _xform(self, p, R):
        row = np.zeros((self.n_bodies, 7), np.float32)
        row[:, 6] = 1.0
        row[self.body, :3] = p
        row[self.body, 3:] = Rotation.from_matrix(R).as_quat()
        return row

    def before_substep(self, state, dt: float) -> None:
        t0 = self.time
        t1 = t0 if self.frozen else t0 + dt
        p0, R0 = self.pose_fn(t0)
        p1, R1 = self.pose_fn(t1)
        other = self.states[1] if state is self.states[0] else self.states[0]
        state.body_q.assign(self._xform(p0, R0))
        # Newton project_outside extrapolates from this pose by velocity * dt.
        # Giving it the end pose would advance the contact boundary twice.
        other.body_q.assign(self._xform(p0, R0))
        qd = np.zeros((self.n_bodies, 6), np.float32)
        qd[self.body, :3] = (p1 - p0) / dt
        qd[self.body, 3:] = Rotation.from_matrix(R1 @ R0.T).as_rotvec() / dt
        state.body_qd.assign(qd)
        other.body_qd.assign(qd)
        self.time = t1


__all__ = ["ShovelBoundary", "SinterBondDamage", "SnowPatchSolver"]
