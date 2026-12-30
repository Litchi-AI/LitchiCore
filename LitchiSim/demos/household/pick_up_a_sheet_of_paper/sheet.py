"""One A4 sheet of 80 g/m2 copy paper on a desk, as a Newton 1.7 VBD shell touched by kinematic hand solids.

The sheet reuses the trash bag's and the courier bag's film construction (``demos/laboratory/trash_bag``,
``demos/household/courier_bag/bag.py``): a spring on every mesh edge carries the tensile stiffness E h (soft in
compression, ``thin_film_vbd.membrane``), the neo-Hookean membrane is negligible and has the true out-of-plane
Hessian, every interior edge is a dihedral hinge with the plate's bending stiffness D L / A times the calibrated
discrete constant (``hinge_scale``), air drags each vertex along its normal (``thin_film_vbd.adaptive``), and the
hands are kinematic SDF bodies posed every substep (``courier_bag.bag.drive_shot_bodies``).

Paper is orthotropic: the machine direction (MD) runs along the sheet's 297 mm side (long grain A4). A spring's
stiffness interpolates between the tensile stiffnesses by its direction (cos^2 / sin^2), and a hinge bends with the
plate stiffness of the curvature direction normal to it, D(phi) = D_MD c^4 + 2 H c^2 s^2 + D_CD s^4 with Huber's
H = sqrt(D_MD D_CD).

Nothing holds the sheet but contact: the desk top is a static box (Coulomb friction), the fingers are the Sharpa
collision meshes with an elastomer skin margin. Sheet frame: u along the 297 mm side (MD), v along the 210 mm side
(CD), origin at its centre.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import warp as wp

SECTIONS = ("paper", "contact", "solver")


@dataclass(frozen=True)
class PaperSpec:
    """The config's ``paper``, ``contact`` and ``solver`` sections (values and sources: the config and the README),
    plus fixed solver constants."""
    # paper
    length_m: float                      # along u, the machine direction
    width_m: float                       # along v, the cross direction
    cell_m: float                        # physics mesh
    fine_box: tuple                      # (u0, u1, v0, v1) of the fine patch, sheet frame (m); () none
    fine_cell_m: float
    areal_density_kg_m2: float
    caliper_m: float
    tensile_md_n_m: float                # tensile stiffness E h (numerical approximation, see the README)
    tensile_cd_n_m: float
    bending_md_n_m: float                # bending stiffness D (N m)
    bending_cd_n_m: float
    hinge_scale: float                   # discrete hinge constant over D L / A (tools/cantilever.py)
    compression: float                   # springs this much as stiff in compression: the sheet buckles out of plane
    air_drag_kg_m3: float                # 0.5 rho C_d: quadratic normal drag
    air_drag_linear_n_s_m3: float        # linear normal drag per area
    bending_kd_s: float                  # hinge Kelvin-Voigt damping over stiffness (s)
    # contact
    contact_radius_m: float
    contact_ke: float
    desk_friction: float
    hand_friction: float
    hand_margin_m: float                 # the Sharpa pads' elastomer skin
    # solver
    fps: float
    substeps: int
    iterations: int
    # fixed
    spring_kd_s: float = 2.0e-6          # spring damping over stiffness (s)
    triangle_kd: float = 1.0e-4
    contact_kd: float = 1.0e-3
    soft_contact_gap_m: float = 0.002
    friction_eps_m_s: float = 1.0e-4
    sdf_resolution: int = 64

    @classmethod
    def from_config(cls, cfg: dict) -> "PaperSpec":
        values = {}
        for section in SECTIONS:
            for key, value in (cfg.get(section) or {}).items():
                if key in values:
                    raise ValueError(f"{section}.{key} repeats a key")
                values[key] = value
        types = {f.name: f.type for f in fields(cls)}
        unknown = sorted(set(values) - set(types))
        if unknown:
            raise ValueError(f"unknown paper settings: {unknown}")
        # YAML 1.1 reads "2e4" as a string: cast every number to its field's type
        cast = {"float": float, "int": int, "tuple": lambda v: tuple(float(x) for x in v)}
        spec = cls(**{k: cast[types[k]](v) for k, v in values.items()})
        if spec.substeps < 2 or spec.substeps % 2:
            raise ValueError("substeps must be even (a captured frame swaps two states)")
        return spec

    def plate(self, phi):
        """Bending stiffness (N m) for curvature at angle phi to the machine direction."""
        c2, s2 = np.cos(phi) ** 2, np.sin(phi) ** 2
        H = np.sqrt(self.bending_md_n_m * self.bending_cd_n_m)
        return self.bending_md_n_m * c2 * c2 + 2.0 * H * c2 * s2 + self.bending_cd_n_m * s2 * s2

    def tensile(self, phi):
        return self.tensile_md_n_m * np.cos(phi) ** 2 + self.tensile_cd_n_m * np.sin(phi) ** 2


def _grid(u0, u1, v0, v1, cell):
    u = np.linspace(u0, u1, max(1, int(round((u1 - u0) / cell))) + 1)
    v = np.linspace(v0, v1, max(1, int(round((v1 - v0) / cell))) + 1)
    return np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)


def sheet_mesh(spec: PaperSpec):
    """The sheet's flat mesh in the sheet frame (u, v): (uv (N, 2), triangles (T, 3), counter-clockwise).

    A ``cell_m`` grid, and inside ``fine_box`` (u0, u1, v0, v1) a ``fine_cell_m`` grid: the patch the fingertips
    press and the pinch closes on. Rigid-soft friction acts through the sheet's vertices, so a curved fingertip
    between coarse vertices barely holds the sheet; the coarse rest keeps the bending solve converging
    (tools/cantilever.py). Delaunay triangulation of both point sets."""
    from scipy.spatial import Delaunay

    L, W = 0.5 * spec.length_m, 0.5 * spec.width_m
    uv = _grid(-L, L, -W, W, spec.cell_m)
    if spec.fine_box:
        u0, u1, v0, v1 = spec.fine_box
        pad = 0.6 * spec.cell_m
        keep = ~((uv[:, 0] > u0 - pad) & (uv[:, 0] < u1 + pad) & (uv[:, 1] > v0 - pad) & (uv[:, 1] < v1 + pad))
        uv = np.concatenate([uv[keep], _grid(u0, u1, v0, v1, spec.fine_cell_m)])
        uv = np.unique(np.round(uv, 9), axis=0)
    tris = Delaunay(uv).simplices.astype(np.int64)
    a = np.cross(uv[tris[:, 1]] - uv[tris[:, 0]], uv[tris[:, 2]] - uv[tris[:, 0]])
    tris[a < 0] = tris[a < 0][:, ::-1]
    return uv, tris[np.abs(a) > 1e-12]


@dataclass
class Placement:
    """Where the sheet lies: its centre (x, y) on the desk and the yaw of its u axis (rad)."""
    centre: tuple
    yaw: float

    def world(self, uv, z):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        x = self.centre[0] + c * uv[:, 0] - s * uv[:, 1]
        y = self.centre[1] + s * uv[:, 0] + c * uv[:, 1]
        return np.c_[x, y, np.broadcast_to(z, len(uv))]


@wp.kernel(enable_backward=False)
def _record_count(count: wp.array(dtype=int), maximum: int, peak: wp.array(dtype=int)):
    # Count all candidates before the solver consumes the active prefix.
    # An overflow invalidates the whole episode, even if it is transient.
    peak[0] = wp.max(peak[0], count[0])
    count[0] = wp.min(count[0], maximum)


class PaperSim:
    """The sheet, the desk box and optional kinematic hand solids posed from per-frame transforms."""

    def __init__(self, spec: PaperSpec, placement: Placement, desk: dict, solids=(), solid_q=None, groups=None,
                 fixed=None, offsets=None):
        """``desk``: x0, x1, y0, y1 of the top (its top at z = 0, 4 cm thick). ``solids``: courier-bag Solid meshes,
        ``solid_q`` (frames, len(solids), 7) their poses per frame from t = 0 at ``spec.fps``; ``groups`` a group id
        per solid for the contact report. ``fixed``: sheet vertices given zero mass (calibration fixtures only)."""
        import newton

        from litchisim.engine.backend.custom.thin_film_vbd import membrane as vbd_membrane
        from demos.laboratory.trash_bag.mesh import edges
        from litchisim.engine.backend.custom.thin_film_vbd.adaptive import AdaptiveVBD

        self.spec, self.placement, self.device = spec, placement, wp.get_device()
        self.substep_dt = 1.0 / spec.fps / spec.substeps
        self.uv, self.tris = uv, tris = sheet_mesh(spec)
        q0 = placement.world(uv, spec.contact_radius_m)
        builder = newton.ModelBuilder()
        builder.add_cloth_mesh(pos=wp.vec3(0.0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0),
                               vertices=[wp.vec3(*p) for p in q0], indices=tris.ravel().tolist(),
                               density=spec.areal_density_kg_m2, tri_ke=1.0, tri_ka=1.0, tri_kd=spec.triangle_kd,
                               edge_ke=0.0, edge_kd=0.0, particle_radius=spec.contact_radius_m)
        self.count = len(uv)
        if fixed is not None:
            for i in np.flatnonzero(fixed):
                builder.particle_mass[int(i)] = 0.0
        # hinges: D(phi) L / A per interior edge, phi the curvature direction (normal to the edge in the sheet)
        tri_area = lambda a, b, c: 0.5 * abs(np.cross(uv[b] - uv[a], uv[c] - uv[a]))  # noqa: E731
        hinges = 0
        for e, (o1, o2, v1, v2) in enumerate(builder.edge_indices):
            d = uv[v2] - uv[v1]
            L = float(np.hypot(*d))
            builder.edge_rest_length[e] = L
            builder.edge_rest_angle[e] = 0.0
            if o1 < 0 or o2 < 0:
                continue
            A = tri_area(o1, v1, v2) + tri_area(o2, v1, v2)
            phi = np.arctan2(d[1], d[0]) + 0.5 * np.pi
            ke = spec.hinge_scale * float(spec.plate(phi)) * L / A
            builder.edge_bending_properties[e] = (ke, ke * spec.bending_kd_s)
            hinges += 1
        # springs: the tensile stiffness of the edge's direction
        self.edges = edges(tris)
        for i, j in self.edges:
            d = uv[j] - uv[i]
            k = float(spec.tensile(np.arctan2(d[1], d[0])))
            builder.add_spring(int(i), int(j), k, k * spec.spring_kd_s, 0.0)
            builder.spring_rest_length[-1] = float(np.hypot(*d))
        self.rest_length = np.hypot(*(uv[self.edges[:, 1]] - uv[self.edges[:, 0]]).T)
        # the desk: a static box, its top at z = 0
        x0, x1, y0, y1 = desk["x0"], desk["x1"], desk["y0"], desk["y1"]
        builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0.5 * (x0 + x1), 0.5 * (y0 + y1), -0.02),
                                                     wp.quat_identity()),
                              hx=0.5 * (x1 - x0), hy=0.5 * (y1 - y0), hz=0.02,
                              cfg=newton.ModelBuilder.ShapeConfig(mu=spec.desk_friction ** 2), label="desk")
        group_of = [0]                       # group 0: the desk
        # hands: one kinematic body per collision mesh, with an SDF for full-surface contact (courier bag)
        self.solids = list(solids)
        hand_cfg = newton.ModelBuilder.ShapeConfig(mu=spec.hand_friction ** 2, margin=spec.hand_margin_m,
                                                   has_shape_collision=True)
        inactive_cfg = newton.ModelBuilder.ShapeConfig(mu=spec.hand_friction ** 2, margin=spec.hand_margin_m,
                                                       density=0.0, has_shape_collision=False,
                                                       has_particle_collision=False)
        sdf_cache = Path(wp.config.kernel_cache_dir or ".").parent / "paper_sheet_sdf"
        active_tokens = ("thumb_", "index_", "middle_")
        use_active_filter = groups is not None and any(
            any(tok in s.name for tok in active_tokens) for s in self.solids
        )
        for k, s in enumerate(self.solids):
            b = builder.add_body(xform=wp.transform(wp.vec3(*solid_q[0, k, :3]), wp.quat(*solid_q[0, k, 3:])),
                                 mass=0.0, is_kinematic=True, label=s.name)
            active = not use_active_filter or any(tok in s.name for tok in active_tokens)
            if active:
                mesh = newton.Mesh(np.asarray(s.vertices, np.float32), np.asarray(s.faces).ravel())
                mesh.build_sdf(device=self.device, max_resolution=spec.sdf_resolution, cache_dir=sdf_cache)
                builder.add_shape_mesh(b, mesh=mesh, cfg=hand_cfg, label=s.name)
            else:
                # Preserve body/shape indices for PinchPlanner without adding far CAD meshes to MeshContactData.
                builder.add_shape_sphere(b, radius=1e-4, cfg=inactive_cfg, label=s.name)
            group_of.append(1 + int(groups[k]) if groups is not None else 1)
        offsets = np.zeros(1) if offsets is None else np.asarray(offsets, dtype=np.float32)
        if offsets.ndim != 1 or not len(offsets) or not np.isfinite(offsets).all() or offsets[0] != 0.0:
            raise ValueError("paper offsets must start at zero and contain finite metres")
        self.worlds = len(offsets)
        self.n_bodies = len(self.solids) * self.worlds
        builder.color(include_bending=True)
        if self.worlds > 1:
            replica = newton.ModelBuilder()
            replica.replicate(builder, self.worlds)
            builder = replica
        model = builder.finalize(device=self.device)
        if self.worlds > 1:
            for ids, stride in ((model.particle_world, self.count), (model.shape_world, len(group_of)),
                                (model.body_world, len(self.solids))):
                if not np.array_equal(ids.numpy(), np.repeat(np.arange(self.worlds), stride)):
                    raise RuntimeError("paper world indices are not contiguous")
            # Only translate the initial sheet. The hands and desk share
            # the original workcell coordinates but have private state.
            points = model.particle_q.numpy().reshape(self.worlds, self.count, 3)
            points[:, :, 1] += offsets[:, None]
            model.particle_q.assign(points.reshape(-1, 3))
        model.soft_contact_ke, model.soft_contact_kd = spec.contact_ke, spec.contact_kd
        # VBD mixes a particle-shape pair's friction as sqrt(mu_particle mu_shape): with the sheet's 1 and each
        # shape's mu squared, every pair gets exactly its configured coefficient
        model.soft_contact_mu = 1.0
        self.model = model
        dev = self.device
        self.groups = max(group_of) + 1
        # Only world zero is filmed. The collision pipeline and VBD
        # still solve every pair for all worlds.
        lookup = np.full(model.shape_count, -1, dtype=np.int32)
        lookup[:len(group_of)] = group_of
        self._group_of = wp.array(lookup, dtype=int, device=dev)
        self._load = wp.zeros(self.groups, dtype=float, device=dev)
        self._touching = wp.zeros(self.groups, dtype=int, device=dev)
        self._deepest = wp.zeros(self.groups, dtype=float, device=dev)
        if self.n_bodies:
            poses = np.tile(np.asarray(solid_q, np.float32), (1, self.worlds, 1))
            self._poses = wp.array(poses, dtype=wp.transform, device=dev)
        self.solver = AdaptiveVBD(model, adaptive=False, air_drag=spec.air_drag_kg_m3, iterations=spec.iterations,
                                  air_drag_linear=spec.air_drag_linear_n_s_m3,
                                  integrate_with_external_rigid_solver=True, friction_epsilon=spec.friction_eps_m_s,
                                  particle_enable_self_contact=False)
        vbd_membrane.configure(self.solver, true_membrane=True, compression=spec.compression)
        # Maintain full candidate and replay tables. Newton 1.9 full-surface mesh
        # contact emits unfiltered VT/TV/EE feature records before VBD filtering
        # (~50k peak per world across the desk and active Sharpa finger meshes).
        budget = max(2 * (model.particle_count + model.edge_count + model.tri_count), 65536 * self.worlds)
        self.peak_contacts = wp.zeros(1, dtype=int, device=dev)
        # There is no free rigid body. The kinematic fingers and fixed
        # desk contact the sheet through the full soft surface only.
        self.pipeline = newton.CollisionPipeline(model, soft_contact_gap=spec.soft_contact_gap_m,
                                                 broad_phase="explicit", rigid_contact_max=0,
                                                 shape_pairs_filtered=wp.empty(0, dtype=wp.vec2i, device=dev),
                                                 soft_contact_max=budget if self.worlds > 1 else None,
                                                 enable_rigid_soft_full_surface_contact=True,
                                                 include_static_kinematic_pairs=False)
        self.contacts = self.pipeline.contacts()
        self.state = [model.state(), model.state()]
        self.control = model.control()
        self.clock = wp.zeros(1, dtype=float, device=dev)
        self.step_count = wp.zeros(1, dtype=int, device=dev)
        self._graph = None
        self._eager = 0
        self.info = dict(worlds=self.worlds, particles=self.count, triangles=int(model.tri_count)//self.worlds,
                         springs=int(model.spring_count)//self.worlds, hinges=hinges, bodies=len(self.solids),
                         colors=len(model.particle_color_groups),
                         mass_g=round(float(model.particle_mass[:self.count].numpy().sum()) * 1e3, 3))

    def set_poses(self, solid_q) -> None:
        """Replace the hand solids' per-frame poses in place (the captured CUDA graph reads the same array)."""
        self._poses.assign(solid_q)

    def _simulate(self, substeps):
        from demos.household.courier_bag.bag import drive_shot_bodies, tick_shot

        state, dev = self.state, self.device
        for _ in range(substeps):
            state[0].clear_forces()
            if self.n_bodies:
                wp.launch(drive_shot_bodies, dim=self.n_bodies,
                          inputs=[self.step_count, self.spec.substeps, 0, float(self.spec.fps), self._poses,
                                  state[0].body_q, state[1].body_q, state[0].body_qd, state[1].body_qd], device=dev)
            self.pipeline.collide(state[0], self.contacts)
            if self.worlds > 1:
                wp.launch(_record_count, 1, inputs=[self.contacts.soft_contact_count, self.contacts.soft_contact_max,
                                                  self.peak_contacts], device=dev)
            self.solver.step(state[0], state[1], self.control, self.contacts, self.substep_dt)
            wp.launch(tick_shot, dim=1, inputs=[self.clock, self.substep_dt, self.step_count, 0], device=dev)
            state[0], state[1] = state[1], state[0]

    def step(self):
        """Advance one frame (1 / fps). The first frame runs eagerly, later ones replay a captured CUDA graph."""
        substeps = self.spec.substeps
        # Each capture must return to the original state buffer. Record a
        # small group to avoid duplicating the 60 VBD sweeps 100 times.
        group = 10 if substeps % 10 == 0 else 2
        if not self.device.is_cuda or not self._eager or substeps % 2:
            self._simulate(substeps)
            self._eager += 1
            return
        if self._graph is None:
            with wp.ScopedCapture(device=self.device) as capture:
                self._simulate(group)
            self._graph = capture.graph
        for _ in range(substeps // group):
            wp.capture_launch(self._graph)

    def validate_contacts(self):
        if self.worlds > 1:
            peak = int(self.peak_contacts.numpy()[0])
            if peak >= self.contacts.soft_contact_max:
                raise RuntimeError(f"paper batch contact capacity reached: {peak} at {self.contacts.soft_contact_max}")

    def positions(self) -> np.ndarray:
        self.validate_contacts()
        return self.state[0].particle_q[: self.count].numpy().copy()

    def strain(self, q=None) -> tuple[float, float]:
        """Largest edge stretch and compression (fraction of rest length)."""
        q = self.positions() if q is None else q
        L = np.linalg.norm(q[self.edges[:, 1]] - q[self.edges[:, 0]], axis=1)
        e = L / self.rest_length - 1.0
        return float(e.max()), float(-e.min())

    def measure_contacts(self):
        """Per shape group (0 the desk, then the hand groups): normal force (N), loaded contacts, and the deepest
        reach of the solid into the sheet's mid-surface past its skin (m, negative: no reach)."""
        from litchisim.engine.backend.custom.thin_film_vbd.contact_load import measure_normal_load

        measure_normal_load(self.model, self.state[0], self.contacts, self._group_of,
                            self._load, self._touching, deepest=self._deepest)

    def contact_report(self):
        self.validate_contacts()
        self.measure_contacts()
        return self._load.numpy().copy(), self._touching.numpy().copy(), self._deepest.numpy().copy()
