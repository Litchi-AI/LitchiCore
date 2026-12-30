"""Reusable Newton implicit-MPM solver for one sampled particle volume.

This module owns Newton model/state construction and the integration loop.  It
does not know whether the particles represent dough, cake, cream, or another
task object.  Demos translate their own configuration into the generic volume,
material, and collider specifications below.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import warp as wp


@dataclass(frozen=True)
class ParticleVolumeSpec:
    """Jittered ellipsoid or cylinder sampled into MPM particles."""

    center: tuple[float, float, float]
    radius_xy: float
    half_height: float
    shape: str = "ellipsoid"
    density: float = 1000.0


@dataclass(frozen=True)
class MPMMaterialSpec:
    """Homogeneous Newton implicit-MPM constitutive parameters.

    ``friction`` (Drucker-Prager slope), ``hardening`` (yield scaling with plastic
    compaction), ``dilatancy`` and ``damping`` default to Newton's own defaults.
    """

    young_modulus: float = 2.5e4
    poisson_ratio: float = 0.40
    yield_stress: float = 250.0
    yield_pressure: float = 5.0e9
    tensile_yield_ratio: float = 1.0
    viscosity: float = 40.0
    friction: float = 0.5
    hardening: float = 0.0
    dilatancy: float = 0.0
    damping: float = 0.0


@dataclass(frozen=True)
class CylinderColliderSpec:
    """Generic kinematic cylinder collider; Newton's local axis is +Z."""

    radius: float
    length: float
    init_pos: tuple[float, float, float]
    init_quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    friction: float = 0.3
    label: str = "cylinder_collider"


class MPMModelExtension(Protocol):
    """Optional reusable or demo-local contribution to an MPM model."""

    def add_to_builder(self, builder, newton) -> None:
        """Add collider bodies/shapes before the model is finalized."""

    def bind(self, model, state_0, state_1) -> None:
        """Bind finalized model/state handles before the first step."""

    def before_substep(self, state, dt: float) -> None:
        """Update kinematic state immediately before an inner solve."""


class NewtonMPMSolver:
    """Advance one homogeneous particle volume with Newton implicit MPM.

    ``step()`` advances one public ``dt`` and may run several internal Newton
    substeps.  Optional cylinder control is exposed through generic body-pose
    methods rather than task names such as pin or nozzle.
    ``projection_gap`` sets the closest-point search distance in metres for
    each contact projection. None uses Newton's default voxel diagonal.
    """

    def __init__(
        self,
        volume: ParticleVolumeSpec,
        material: MPMMaterialSpec,
        collider: CylinderColliderSpec | None = None,
        *,
        dt: float = 1.0 / 60.0,
        substeps: int = 4,
        voxel_size: float = 0.005,
        particles_per_cell: float = 3.0,
        max_iterations: int = 50,
        tolerance: float = 1.0e-6,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
        ground_friction: float = 0.5,
        extensions: tuple[MPMModelExtension, ...] = (),
        use_capture: bool = True,
        seed: int = 7,
        solver_options: dict | None = None,
        grid_padding: int = 50,
        max_active_cell_count: int = 1 << 16,
        projection_iterations: int = 1,
        projection_gap: float | None = None,
        ground_box_extents: tuple[float, float, float] | None = None,
        num_envs: int = 1,
    ):
        import newton
        from newton.solvers import SolverImplicitMPM

        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("expected a positive integer num_envs")
        if num_envs > 1 and collider is not None:
            raise ValueError("the cylinder pose API controls one body")
        self.num_envs = num_envs
        if substeps <= 0:
            raise ValueError("substeps must be positive")
        if projection_iterations < 1:
            raise ValueError("projection_iterations must be positive")
        if projection_gap is not None and not 0 < projection_gap < np.inf:
            raise ValueError("projection_gap must be finite and positive")
        self.projection_iterations = int(projection_iterations)
        self.projection_gap = projection_gap
        self.dt = float(dt)
        self.substeps = int(substeps)
        self._sub_dt = self.dt / self.substeps
        self.extensions = tuple(extensions)

        builder = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)

        for extension in self.extensions:
            extension.add_to_builder(builder, newton)

        if collider is not None:
            self.collider_body = int(builder.add_body(
                xform=wp.transform(
                    p=wp.vec3(*[float(value) for value in collider.init_pos]),
                    q=wp.quat(*[float(value) for value in collider.init_quat_xyzw]),
                ),
                label=str(collider.label),
            ))
            builder.add_shape_cylinder(
                body=self.collider_body,
                radius=float(collider.radius),
                half_height=0.5 * float(collider.length),
                cfg=newton.ModelBuilder.ShapeConfig(mu=float(collider.friction)),
            )
        else:
            self.collider_body = None

        self._n_particles = self.emit_volume(
            builder,
            volume,
            voxel_size=float(voxel_size),
            particles_per_cell=float(particles_per_cell),
            seed=int(seed),
        )
        ground_cfg = newton.ModelBuilder.ShapeConfig(mu=float(ground_friction))
        if ground_box_extents is None:
            builder.add_ground_plane(cfg=ground_cfg)
        else:
            extents = np.asarray(ground_box_extents, dtype=float)
            if extents.shape != (3,) or not np.isfinite(extents).all() or np.any(extents <= 0):
                raise ValueError("ground_box_extents must contain three finite positive lengths")
            # Closed ground for mesh sign queries; its upper surface remains z=0.
            builder.add_shape_box(body=-1,
                                  xform=wp.transform(wp.vec3(0, 0, -0.5 * extents[2]), wp.quat_identity()),
                                  hx=0.5 * extents[0], hy=0.5 * extents[1], hz=0.5 * extents[2], cfg=ground_cfg)

        if num_envs > 1:
            batch = newton.ModelBuilder()
            SolverImplicitMPM.register_custom_attributes(batch)
            batch.replicate(builder, num_envs)
            builder = batch
            self._n_particles *= num_envs
        self.model = builder.finalize()
        self.model.set_gravity(wp.vec3(*gravity))
        self.apply_material(self.model, material)

        config = SolverImplicitMPM.Config()
        config.voxel_size = float(voxel_size)
        config.grid_type = "fixed"
        config.grid_padding = int(grid_padding)
        config.max_active_cell_count = int(max_active_cell_count)
        config.strain_basis = "P0"
        config.collider_basis = "S2"
        config.max_iterations = int(max_iterations)
        config.tolerance = float(tolerance)
        # Further SolverImplicitMPM.Config fields by name, e.g. collider_velocity_mode.
        for name, value in (solver_options or {}).items():
            if not hasattr(config, name):
                raise ValueError(f"unknown SolverImplicitMPM.Config option: {name!r}")
            setattr(config, name, value)

        if num_envs > 1:
            config.separate_worlds = True
        self.solver = self.make_solver(self.model, config)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        for extension in self.extensions:
            extension.bind(self.model, self.state_0, self.state_1)
        # The shared adapter currently treats every body as a kinematic MPM
        # boundary. Dynamic rigid/MPM coupling belongs in a composed scene.
        self.solver.setup_collider(
            body_mass=wp.zeros_like(self.model.body_mass),
            body_q=self.state_0.body_q,
        )

        self._body_xform_host = wp.zeros(1, dtype=wp.transform)
        self._init_particles = self.particles_np().copy()

        self._graph = None
        self._graphs = None
        self._graph_index = 0
        if use_capture and self.extensions:
            raise ValueError("CUDA graph capture is incompatible with host-updated MPM extensions")
        if use_capture and self.model.device.is_cuda:
            state_a, state_b = self.state_0, self.state_1
            with wp.ScopedCapture(device=self.model.device) as capture:
                self._inner_step_loop()
            first_graph = capture.graph
            if self.substeps % 2:
                with wp.ScopedCapture(device=self.model.device) as capture:
                    self._inner_step_loop()
                second_graph = capture.graph
            else:
                second_graph = first_graph
            self.state_0, self.state_1 = state_a, state_b
            self._graphs = (first_graph, second_graph)
            self._graph = first_graph

    @staticmethod
    def make_solver(model, config):
        from newton.solvers import SolverImplicitMPM

        return SolverImplicitMPM(model, config)

    @staticmethod
    def make_compliant_solver(model, config):
        """Opt in only if active non-proxy material remains present for every step."""
        import newton
        from newton._src.solvers.implicit_mpm.implicit_mpm_model import _INFINITY
        from newton.solvers import SolverImplicitMPM

        if not config.enable_compliance:
            return SolverImplicitMPM(model, config)

        # Newton 1.9 tests young_modulus < _INFINITY on active material.
        # Validate the invariant once, before the first solver step.
        modulus = model.mpm.young_modulus.numpy()
        flags = model.particle_flags.numpy()
        active = (flags & int(newton.ParticleFlags.ACTIVE)) != 0
        active &= (flags & int(newton.ParticleFlags.PROXY)) == 0
        if not active.any() or not np.all((modulus > 0) & (modulus < float(_INFINITY))):
            raise ValueError("expected active material with a positive compliant Young's modulus")

        class CompliantMPM(SolverImplicitMPM):
            def _build_elasticity_system(self, state_in, dt, pic, scratch, inv_cell_volume):
                # Same assembly as Newton's compliant branch. Avoid reading
                # has_compliant_particles to the host in each eager substep.
                self._has_compliance = True
                self._assemble_elasticity_system(state_in.mpm.particle_elastic_strain, dt,
                                                 pic, scratch, inv_cell_volume)

        return CompliantMPM(model, config)

    @staticmethod
    def apply_material(model, material: MPMMaterialSpec) -> None:
        """Apply a homogeneous material to every particle in ``model``."""

        for name in (
            "young_modulus",
            "poisson_ratio",
            "yield_stress",
            "yield_pressure",
            "tensile_yield_ratio",
            "viscosity",
            "friction",
            "hardening",
            "dilatancy",
            "damping",
        ):
            getattr(model.mpm, name).fill_(float(getattr(material, name)))

    @staticmethod
    def emit_volume(
        builder,
        spec: ParticleVolumeSpec,
        *,
        voxel_size: float,
        particles_per_cell: float,
        seed: int,
    ) -> int:
        """Sample ``spec`` and add the resulting particles to ``builder``."""

        if spec.shape not in {"ellipsoid", "cylinder"}:
            raise ValueError(f"unknown particle volume shape: {spec.shape!r}")
        radius = float(spec.radius_xy)
        half_height = float(spec.half_height)
        if radius <= 0.0 or half_height <= 0.0:
            raise ValueError("particle volume radii must be positive")

        center = np.asarray(spec.center, dtype=np.float64)
        lo = center - np.asarray((radius, radius, half_height))
        hi = center + np.asarray((radius, radius, half_height))
        resolution = np.asarray(
            np.ceil(float(particles_per_cell) * (hi - lo) / voxel_size),
            dtype=int,
        )
        resolution = np.maximum(resolution, 1)
        cell = (hi - lo) / resolution
        cell_volume = float(np.prod(cell))
        particle_radius = float(np.max(cell) * 0.5)
        particle_mass = cell_volume * float(spec.density)

        axes = [np.arange(count + 1) * step for count, step in zip(resolution, cell)]
        points = np.stack(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).T
        rng = np.random.default_rng(seed)
        points += (rng.random(points.shape) - 0.5) * (2.0 * np.max(cell))
        points += lo

        margin = float(voxel_size)
        dx = (points[:, 0] - center[0]) / max(radius - margin, 1.0e-4)
        dy = (points[:, 1] - center[1]) / max(radius - margin, 1.0e-4)
        dz = (points[:, 2] - center[2]) / max(half_height - margin, 1.0e-4)
        keep = dx * dx + dy * dy < 1.0
        if spec.shape == "cylinder":
            keep &= np.abs(dz) < 1.0
        else:
            keep &= dz * dz + dx * dx + dy * dy < 1.0
        points = points[keep]

        if len(points) == 0:
            raise ValueError("MPM volume contains no particles; increase its size or reduce voxel_size")
        builder.add_particles(
            pos=points.tolist(),
            vel=np.zeros_like(points).tolist(),
            mass=[particle_mass] * points.shape[0],
            radius=[particle_radius] * points.shape[0],
        )
        return int(points.shape[0])

    def _inner_step_loop(self) -> None:
        for _ in range(self.substeps):
            for extension in self.extensions:
                extension.before_substep(self.state_0, self._sub_dt)
            self.state_0.clear_forces()
            self.solver.step(
                self.state_0,
                self.state_1,
                control=None,
                contacts=None,
                dt=self._sub_dt,
            )
            # A projection against one nearest face can enter another face at
            # a corner. Reuse Newton's contact response to converge that case.
            for _ in range(self.projection_iterations):
                self.solver.project_outside(
                    self.state_1, self.state_1, self._sub_dt, gap=self.projection_gap
                )
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self) -> None:
        if self._graphs is not None:
            wp.capture_launch(self._graphs[self._graph_index])
            if self.substeps % 2:
                self.state_0, self.state_1 = self.state_1, self.state_0
                self._graph_index = 1 - self._graph_index
        else:
            self._inner_step_loop()

    def substep(self) -> None:
        """Compatibility alias for :meth:`step`; prefer ``step``."""

        self.step()

    @property
    def n_particles(self) -> int:
        return self._n_particles

    @property
    def has_collider(self) -> bool:
        return self.collider_body is not None

    def particles_np(self) -> np.ndarray:
        return self.state_0.particle_q.numpy()

    def initial_particles_np(self) -> np.ndarray:
        return self._init_particles

    def snapshot_initial(self) -> None:
        self._init_particles = self.particles_np().copy()

    def particle_radius(self) -> float:
        return float(self.model.particle_radius.numpy()[0])

    def _require_collider(self) -> int:
        if self.collider_body is None:
            raise RuntimeError("this MPM scene has no kinematic collider")
        return self.collider_body

    def collider_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the optional cylinder pose as ``(position, quaternion_xyzw)``."""

        index = self._require_collider()
        row = np.asarray(self.state_0.body_q.numpy()[index], dtype=np.float32)
        return row[:3].copy(), row[3:7].copy()

    def set_collider_pose(
        self, position: np.ndarray, quaternion_xyzw: np.ndarray
    ) -> None:
        """Set the optional kinematic cylinder's world pose."""

        index = self._require_collider()
        position = np.asarray(position, dtype=np.float32).reshape(3)
        quaternion = np.asarray(quaternion_xyzw, dtype=np.float32).reshape(4)
        norm = float(np.linalg.norm(quaternion))
        if not np.isfinite(position).all() or not np.isfinite(quaternion).all():
            raise ValueError("collider pose must contain only finite values")
        if norm <= 1.0e-12:
            raise ValueError("collider quaternion must be nonzero")
        x, y, z, w = quaternion / norm
        transform = wp.transform(
            wp.vec3(*[float(value) for value in position]),
            wp.quat(float(x), float(y), float(z), float(w)),
        )
        self._body_xform_host.fill_(transform)
        wp.copy(
            self.state_0.body_q,
            self._body_xform_host,
            dest_offset=index,
            count=1,
        )


__all__ = [
    "CylinderColliderSpec",
    "MPMMaterialSpec",
    "MPMModelExtension",
    "NewtonMPMSolver",
    "ParticleVolumeSpec",
]
