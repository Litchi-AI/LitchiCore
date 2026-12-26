"""Weakly-compressible SPH on Warp, with a moving rigid-mesh boundary."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import warp as wp
from loguru import logger

from ..contact import ParticleBoundaryContactBatch
from ..scene import MeshInstance
from ..transforms import quat_to_mat3


# ---------- Warp kernels ----------

@wp.func
def _poly6(r2: float, h2: float) -> float:
    d = h2 - r2
    if d > 0.0:
        return d * d * d
    return 0.0


@wp.kernel
def _k_density(
    grid_id: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=float),
    h: float,
    mass_x_norm: float,
):
    i = wp.tid()
    xi = x[i]
    h2 = h * h
    s = float(0.0)
    nbrs = wp.hash_grid_query(grid_id, xi, h)
    for j in nbrs:
        rij = xi - x[j]
        r2 = wp.dot(rij, rij)
        s += _poly6(r2, h2)
    rho[i] = mass_x_norm * s + 1.0e-6


@wp.kernel
def _k_accel(
    grid_id: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=float),
    a: wp.array(dtype=wp.vec3),
    h: float,
    rho_0: float,
    k: float,
    p_norm: float,
    v_norm: float,
    g: wp.vec3,
):
    i = wp.tid()
    xi = x[i]
    vi = v[i]
    rho_i = rho[i]
    p_i = wp.max(0.0, k * (rho_i - rho_0))
    f_p = wp.vec3(0.0, 0.0, 0.0)
    f_v = wp.vec3(0.0, 0.0, 0.0)
    nbrs = wp.hash_grid_query(grid_id, xi, h)
    for j in nbrs:
        if j == i:
            continue
        rij = xi - x[j]
        r = wp.length(rij)
        if r > 0.0 and r < h:
            rho_j = rho[j]
            p_j = wp.max(0.0, k * (rho_j - rho_0))
            inv_rho_j = 1.0 / rho_j
            n_hat = rij / r
            hr = h - r
            f_p -= n_hat * (p_i + p_j) * 0.5 * inv_rho_j * (hr * hr)
            f_v += (v[j] - vi) * inv_rho_j * hr
    a[i] = (f_p * p_norm + f_v * v_norm) / rho_i + g


@wp.kernel
def _k_clear_boundary_contacts(
    impulse_world_ns: wp.array(dtype=wp.vec3),
    position_world_m: wp.array(dtype=wp.vec3),
    normal_world: wp.array(dtype=wp.vec3),
    boundary_ids: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    impulse_world_ns[i] = wp.vec3(0.0, 0.0, 0.0)
    position_world_m[i] = wp.vec3(0.0, 0.0, 0.0)
    normal_world[i] = wp.vec3(0.0, 0.0, 0.0)
    boundary_ids[i] = -1


@wp.kernel
def _k_apply_boundary(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    mesh_id: wp.uint64,
    margin: float,
    max_dist: float,
    k_rep: float,
    restitution: float,
    particle_mass: float,
    dt: float,
    face_boundary_index: wp.array(dtype=wp.int32),
    impulse_world_ns: wp.array(dtype=wp.vec3),
    position_world_m: wp.array(dtype=wp.vec3),
    normal_world: wp.array(dtype=wp.vec3),
    boundary_ids: wp.array(dtype=wp.int32),
):
    """For a SOLID-frustum mesh: sign<0 = inside cup (liquid OK), sign>0 = outside (push back).

    SDF d = sign * |delta|. Penetration = d + margin (>0 means too close to / outside wall).
    Outward normal = sign * normalize(delta) (points away from cup interior).
    """
    i = wp.tid()
    xi = x[i]
    q = wp.mesh_query_point_sign_normal(mesh_id, xi, max_dist)
    if q.result:
        p = wp.mesh_eval_position(mesh_id, q.face, q.u, q.v)
        delta = xi - p
        dist = wp.length(delta)
        d_signed = q.sign * dist
        penetration = d_signed + margin
        if penetration > 0.0 and dist > 1.0e-8:
            n_out = (delta / dist) * q.sign
            acceleration_delta = -n_out * (k_rep * penetration)
            a[i] = a[i] + acceleration_delta
            velocity_delta = wp.vec3(0.0, 0.0, 0.0)
            vn = wp.dot(v[i], n_out)
            if vn > 0.0:
                velocity_delta = -n_out * ((1.0 + restitution) * vn)
                v[i] = v[i] + velocity_delta
            reaction_impulse = -particle_mass * (
                acceleration_delta * dt + velocity_delta
            )
            impulse_world_ns[i] = reaction_impulse
            position_world_m[i] = p
            if wp.length(reaction_impulse) > 1.0e-12:
                normal_world[i] = wp.normalize(reaction_impulse)
            boundary_ids[i] = face_boundary_index[q.face]


@wp.kernel
def _k_integrate(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    dt: float,
):
    i = wp.tid()
    v[i] = v[i] + a[i] * dt
    x[i] = x[i] + v[i] * dt


@wp.kernel
def _k_clamp_inside(
    x: wp.array(dtype=wp.vec3),
    mesh_id: wp.uint64,
    margin: float,
    max_dist: float,
):
    """Hard projection: any particle outside the cup gets snapped back to (surface − margin)."""
    i = wp.tid()
    xi = x[i]
    q = wp.mesh_query_point_sign_normal(mesh_id, xi, max_dist)
    if q.result:
        p = wp.mesh_eval_position(mesh_id, q.face, q.u, q.v)
        delta = xi - p
        dist = wp.length(delta)
        d_signed = q.sign * dist
        penetration = d_signed + margin
        if penetration > 0.0 and dist > 1.0e-8:
            n_out = (delta / dist) * q.sign
            x[i] = xi - n_out * penetration


@wp.kernel
def _k_transform_multi(
    rest: wp.array(dtype=wp.vec3),
    eff_idx: wp.array(dtype=wp.int32),
    Rs: wp.array(dtype=wp.mat33),
    ts: wp.array(dtype=wp.vec3),
    out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    e = eff_idx[i]
    out[i] = Rs[e] * rest[i] + ts[e]


@wp.kernel
def _k_apply_boundary_thick(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    mesh_id: wp.uint64,
    margin: float,
    max_dist: float,
    k_rep: float,
    restitution: float,
    particle_mass: float,
    dt: float,
    face_boundary_index: wp.array(dtype=wp.int32),
    impulse_world_ns: wp.array(dtype=wp.vec3),
    position_world_m: wp.array(dtype=wp.vec3),
    normal_world: wp.array(dtype=wp.vec3),
    boundary_ids: wp.array(dtype=wp.int32),
):
    """Thick-wall hollow cup: water lives OUTSIDE the (closed) wall-material mesh.

    Two-tier response:
      1. If particle is CLOSE to the wall from OUTSIDE (sign>0, dist<margin): soft repulsive
         force away from the surface. This is the normal contact case for water sitting
         against a cup wall — acts preemptively so particles rarely ever enter the wall.
      2. If particle is INSIDE the wall (sign<0): strong push toward the nearest surface
         PLUS aggressive velocity damping (0.3× per substep). Even if the "nearest surface"
         happens to be the outer side (the well-known clamp-flip problem for thick shells),
         the damping prevents the particle from rocketing off — it just ends up parked
         near the mesh, to be pulled back by gravity.
    """
    i = wp.tid()
    xi = x[i]
    q = wp.mesh_query_point_sign_normal(mesh_id, xi, max_dist)
    if q.result:
        p = wp.mesh_eval_position(mesh_id, q.face, q.u, q.v)
        delta = xi - p
        dist = wp.length(delta)
        if dist > 1.0e-8:
            velocity_before = v[i]
            acceleration_delta = wp.vec3(0.0, 0.0, 0.0)
            in_contact = 0
            if q.sign < 0.0:
                # Inside the wall material — strong corrective push + damp velocity hard.
                n_out = -(delta / dist)                       # toward nearest surface
                acceleration_delta = n_out * (k_rep * (dist + margin))
                a[i] = a[i] + acceleration_delta
                v[i] = v[i] * 0.1                             # very aggressive damping
                in_contact = 1
            elif dist < margin:
                # Outside the wall but too close — preemptive soft repulsion.
                n_out = delta / dist                           # away from surface
                acceleration_delta = n_out * (k_rep * (margin - dist))
                a[i] = a[i] + acceleration_delta
                vn = wp.dot(v[i], -n_out)                     # speed going toward wall
                if vn > 0.0:
                    v[i] = v[i] + n_out * ((1.0 + restitution) * vn)
                # Mild tangential friction: damp the component of velocity parallel
                # to the surface so water doesn't slide forever on a flat floor.
                # Keep this small so water can still flow along a tilted cup wall.
                v_par = v[i] - n_out * wp.dot(v[i], n_out)
                v[i] = v[i] - v_par * 0.03
                in_contact = 1
            if in_contact != 0:
                velocity_delta = v[i] - velocity_before
                reaction_impulse = -particle_mass * (
                    acceleration_delta * dt + velocity_delta
                )
                impulse_world_ns[i] = reaction_impulse
                position_world_m[i] = p
                if wp.length(reaction_impulse) > 1.0e-12:
                    normal_world[i] = wp.normalize(reaction_impulse)
                boundary_ids[i] = face_boundary_index[q.face]


@wp.kernel
def _k_clamp_thick(
    x: wp.array(dtype=wp.vec3),
    mesh_id: wp.uint64,
    max_dist: float,
):
    """Hard projection for thick-wall: if a particle is inside the wall, snap it to the surface."""
    i = wp.tid()
    xi = x[i]
    q = wp.mesh_query_point_sign_normal(mesh_id, xi, max_dist)
    if q.result and q.sign < 0.0:
        p = wp.mesh_eval_position(mesh_id, q.face, q.u, q.v)
        delta = xi - p
        dist = wp.length(delta)
        if dist > 1.0e-8:
            n_out = -(delta / dist)
            x[i] = xi + n_out * dist


@wp.kernel
def _k_sum_y(x: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    i = wp.tid()
    wp.atomic_add(out, 0, x[i][1])


# ---------- main solver ----------

class SPHSolver:
    """Müller-style weakly-compressible SPH; rigid mesh = moving boundary."""

    def __init__(
        self,
        fluid_cfg: dict,
        sim_cfg: dict,
        boundaries: Sequence[MeshInstance],
        device: str = "cuda",
    ):
        self.device = device
        self.dt = float(sim_cfg["dt"])
        self.fluid_cfg = fluid_cfg
        self.boundaries = tuple(boundaries)

        r = float(fluid_cfg["particle_radius"])
        self.h = 4.0 * r
        self.rho_0 = float(fluid_cfg["rest_density"])
        self.viscosity = float(fluid_cfg["viscosity"])
        self.k = float(fluid_cfg.get("gas_constant", 200.0))
        self.restitution = float(fluid_cfg.get("restitution", 0.3))
        self.k_rep = float(fluid_cfg.get("boundary_stiffness", 5000.0))
        self.margin = 1.5 * r
        # Maximum mesh-query reach: catch particles that escape (max one substep of fast motion).
        self._max_query_dist = float(fluid_cfg.get("boundary_max_query", 0.10))
        # "cavity": water INSIDE the (closed solid) mesh — default; used by shaker.
        # "thick_wall": water OUTSIDE a (closed) wall-material mesh — used for open-top cups.
        self.boundary_mode = str(fluid_cfg.get("boundary_mode", "cavity"))
        if self.boundary_mode not in {"cavity", "thick_wall"}:
            raise ValueError(f"unknown boundary_mode: {self.boundary_mode}")
        # Bind kernel dispatch once: step() then launches without branching.
        if self.boundary_mode == "cavity":
            self._boundary_kernel = _k_apply_boundary
            self._clamp_kernel = _k_clamp_inside
        else:  # thick_wall
            self._boundary_kernel = _k_apply_boundary_thick
            self._clamp_kernel = _k_clamp_thick
        gvec = np.asarray(fluid_cfg["gravity"], dtype=np.float32)
        self._g_vec3 = wp.vec3(float(gvec[0]), float(gvec[1]), float(gvec[2]))

        x_init = self._sample_init_positions()
        self.n = len(x_init)

        # mass: chosen so that uniform packing in init_box gives rho ≈ rho_0
        lo = np.asarray(fluid_cfg["init_box"]["min"], dtype=np.float32)
        hi = np.asarray(fluid_cfg["init_box"]["max"], dtype=np.float32)
        volume = float(np.prod(hi - lo))
        self.mass = self.rho_0 * volume / self.n
        h = self.h
        self._density_norm = self.mass * 315.0 / (64.0 * math.pi * h**9)
        self._pressure_norm = -45.0 * self.mass / (math.pi * h**6)
        self._viscous_norm = 45.0 * self.viscosity * self.mass / (math.pi * h**6)

        self.x = wp.array(x_init, dtype=wp.vec3, device=device, requires_grad=True)
        self.v = wp.zeros(self.n, dtype=wp.vec3, device=device, requires_grad=True)
        self.rho = wp.zeros(self.n, dtype=float, device=device, requires_grad=True)
        self.a = wp.zeros(self.n, dtype=wp.vec3, device=device, requires_grad=True)
        self._contact_impulse_world_ns = wp.zeros(
            self.n, dtype=wp.vec3, device=device
        )
        self._contact_position_world_m = wp.zeros(
            self.n, dtype=wp.vec3, device=device
        )
        self._contact_normal_world = wp.zeros(
            self.n, dtype=wp.vec3, device=device
        )
        self._contact_boundary_ids = wp.zeros(
            self.n, dtype=wp.int32, device=device
        )

        bbox = float(fluid_cfg.get("grid_bbox", 2.0))
        grid_dim = max(8, int(bbox / (4.0 * h)))
        self.grid = wp.HashGrid(grid_dim, grid_dim, grid_dim, device=device)

        self._setup_mesh()
        wp.launch(
            _k_clear_boundary_contacts,
            dim=self.n,
            inputs=[],
            outputs=[
                self._contact_impulse_world_ns,
                self._contact_position_world_m,
                self._contact_normal_world,
                self._contact_boundary_ids,
            ],
            device=self.device,
        )

        self.t = 0.0
        logger.info(
            "SPHSolver: n={} h={:.4f} dt={:.5f} mass={:.3e} grid_dim={}",
            self.n, h, self.dt, self.mass, grid_dim,
        )

    def _sample_init_positions(self) -> np.ndarray:
        cfg = self.fluid_cfg
        n_target = int(cfg["particle_count"])
        lo = np.asarray(cfg["init_box"]["min"], dtype=np.float32)
        hi = np.asarray(cfg["init_box"]["max"], dtype=np.float32)
        rng = np.random.default_rng(0)
        side = max(1, int(round(n_target ** (1.0 / 3.0))))
        u = (np.arange(side) + 0.5) / side
        gx, gy, gz = np.meshgrid(u, u, u, indexing="ij")
        pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
        cell = (hi - lo) / side
        pts = lo + pts * (hi - lo)
        pts += rng.uniform(-0.5, 0.5, pts.shape).astype(np.float32) * cell * 0.3
        return pts.astype(np.float32)

    def _setup_mesh(self):
        """Concatenate all rigid boundary meshes into one ``wp.Mesh``.

        A per-vertex boundary index selects the matching transform during each
        update.
        """
        effs = self.boundaries
        if len(effs) == 0:
            raise ValueError("SPH requires at least one rigid boundary mesh")
        verts_list, faces_list, idx_list, face_boundary_list = [], [], [], []
        offsets = [0]
        for i, e in enumerate(effs):
            v = e.vertices_local.astype(np.float32)
            f = (e.faces.astype(np.int32) + offsets[-1]).reshape(-1, 3)
            verts_list.append(v)
            faces_list.append(f)
            idx_list.append(np.full(len(v), i, dtype=np.int32))
            face_boundary_list.append(np.full(len(f), i, dtype=np.int32))
            offsets.append(offsets[-1] + len(v))
        self.vertex_offsets = offsets
        rest_v = np.concatenate(verts_list, axis=0)
        idx = np.concatenate(faces_list, axis=0).flatten()
        boundary_idx = np.concatenate(idx_list, axis=0)
        face_boundary_idx = np.concatenate(face_boundary_list, axis=0)
        world_v = np.concatenate([e.world_vertices().astype(np.float32) for e in effs], axis=0)

        self._rest_points = wp.array(rest_v, dtype=wp.vec3, device=self.device)
        self._mesh_indices = wp.array(idx, dtype=wp.int32, device=self.device)
        self._boundary_idx = wp.array(
            boundary_idx, dtype=wp.int32, device=self.device
        )
        self._face_boundary_index = wp.array(
            face_boundary_idx, dtype=wp.int32, device=self.device
        )
        self.mesh = wp.Mesh(points=wp.array(world_v, dtype=wp.vec3, device=self.device),
                            indices=self._mesh_indices)
        self._n_boundaries = len(effs)
        self.boundary_body_index = wp.array(
            np.arange(self._n_boundaries, dtype=np.int32),
            dtype=wp.int32,
            device=self.device,
        )
        self.boundary_q = wp.zeros(
            self._n_boundaries, dtype=wp.transform, device=self.device
        )
        self._R_buf = wp.zeros(
            self._n_boundaries, dtype=wp.mat33, device=self.device
        )
        self._t_buf = wp.zeros(
            self._n_boundaries, dtype=wp.vec3, device=self.device
        )
        logger.info(
            "mesh: {} boundaries, {} verts, {} tris",
            len(effs), len(rest_v), len(idx) // 3,
        )

    def _update_boundary_mesh(self):
        effs = self.boundaries
        Rs = np.empty((len(effs), 3, 3), dtype=np.float32)
        ts = np.empty((len(effs), 3), dtype=np.float32)
        poses = np.empty((len(effs), 7), dtype=np.float32)
        for i, e in enumerate(effs):
            Rs[i] = quat_to_mat3(e.quat)
            ts[i] = np.asarray(e.pos, dtype=np.float32)
            poses[i, :3] = ts[i]
            poses[i, 3:] = np.asarray(e.quat, dtype=np.float32)
        self._R_buf.assign(Rs)
        self._t_buf.assign(ts)
        self.boundary_q.assign(poses)
        wp.launch(_k_transform_multi, dim=len(self._rest_points),
                  inputs=[self._rest_points, self._boundary_idx, self._R_buf, self._t_buf],
                  outputs=[self.mesh.points], device=self.device)
        self.mesh.refit()

    def step(self) -> None:
        """Advance one outer physics step of ``dt`` seconds."""
        self._update_boundary_mesh()
        self.grid.build(self.x, self.h)
        wp.launch(_k_density, dim=self.n,
                  inputs=[self.grid.id, self.x, self.rho, self.h, self._density_norm],
                  device=self.device)
        wp.launch(_k_accel, dim=self.n,
                  inputs=[self.grid.id, self.x, self.v, self.rho, self.a,
                          self.h, self.rho_0, self.k, self._pressure_norm,
                          self._viscous_norm, self._g_vec3],
                  device=self.device)
        wp.launch(
            _k_clear_boundary_contacts,
            dim=self.n,
            inputs=[],
            outputs=[
                self._contact_impulse_world_ns,
                self._contact_position_world_m,
                self._contact_normal_world,
                self._contact_boundary_ids,
            ],
            device=self.device,
        )
        wp.launch(self._boundary_kernel, dim=self.n,
                  inputs=[self.x, self.v, self.a, self.mesh.id, self.margin,
                          self._max_query_dist, self.k_rep, self.restitution,
                          self.mass, self.dt, self._face_boundary_index],
                  outputs=[self._contact_impulse_world_ns,
                           self._contact_position_world_m,
                           self._contact_normal_world,
                           self._contact_boundary_ids],
                  device=self.device)
        wp.launch(_k_integrate, dim=self.n,
                  inputs=[self.x, self.v, self.a, self.dt],
                  device=self.device)
        self._clamp_boundary()
        self.t += self.dt

    def substep(self) -> None:
        """Compatibility alias for :meth:`step`.

        Historically this method was called ``substep`` even though it advances
        the public, outer ``dt``.  New scene code should call ``step``.
        """
        self.step()

    def _clamp_boundary(self):
        # Clamp kernels have different signatures (cavity needs margin, thick_wall doesn't).
        if self.boundary_mode == "cavity":
            wp.launch(self._clamp_kernel, dim=self.n,
                      inputs=[self.x, self.mesh.id, self.margin, self._max_query_dist],
                      device=self.device)
        else:
            wp.launch(self._clamp_kernel, dim=self.n,
                      inputs=[self.x, self.mesh.id, self._max_query_dist],
                      device=self.device)

    def particles_np(self) -> np.ndarray:
        return self.x.numpy()

    def mesh_vertices_np(self) -> np.ndarray:
        return self.mesh.points.numpy()

    def collect_boundary_contacts(
        self,
        _state=None,
    ) -> ParticleBoundaryContactBatch:
        """Return the last step's fixed-capacity boundary reaction batch."""

        return ParticleBoundaryContactBatch(
            impulse_world_ns=self._contact_impulse_world_ns,
            position_world_m=self._contact_position_world_m,
            boundary_ids=self._contact_boundary_ids,
            boundary_body_index=self.boundary_body_index,
            normal_world=self._contact_normal_world,
        )

    def loss_sum_y(self) -> wp.array:
        """Differentiable scalar: sum of particle y-coordinates. For diff smoke test."""
        loss = wp.zeros(1, dtype=float, device=self.device, requires_grad=True)
        wp.launch(_k_sum_y, dim=self.n, inputs=[self.x], outputs=[loss], device=self.device)
        return loss
