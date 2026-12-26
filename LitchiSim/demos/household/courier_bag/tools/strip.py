"""A flat strip of 60 um co-extruded PE mailer film with a perforated line, torn along it on a desk (T1).

The film is the trash bag's Newton 1.7 VBD construction (demos/laboratory/trash_bag): a spring on every mesh
edge carrying E h, soft in compression, a negligible membrane with the true out-of-plane Hessian, dihedral
bending, self-contact, air drag. The strip lies in the xy plane on a desk at z = 0, the perforation along x.

The perforation is a seam band one cell tall between two separate meshes (the body leg below it, the tab leg
above it): nothing crosses the band at a cut, and at a tie one spring crosses it. Keeping the two sides one
cell apart (rather than duplicating the seam nodes) keeps them out of each other's self-contact range. Each
tie spring carries an irreversible bilinear traction-separation law on its opening (length minus rest length):
peak force, fracture energy, damage only grows (as bottle_opening/bridges.py), applied on the GPU after every
substep by scaling that spring's stiffness and damping.

Two pinch grippers hold the legs at the start end (kinematic pads), the far end is clamped. The tab gripper
lifts its leg and peels it back along the line (mode III with some mode I, as when a tear strip is pulled).
"""

from dataclasses import dataclass, fields
import time

import numpy as np
import warp as wp

SECTIONS = ("strip", "film", "tie", "pull", "contact", "solver")


@dataclass(frozen=True)
class StripSpec:
    # strip
    length_m: float = 0.200
    width_m: float = 0.080
    cell_m: float = 0.00125
    pretorn_m: float = 0.015          # already open at the start end, where the fingers hold the legs
    tie_every: int = 2                # one tie every 2 cells: 2.5 mm pitch
    clamp_m: float = 0.004            # far end held (taped down)
    # film: 60 um co-ex PE
    spring_ke_n_m: float = 12000.0    # E h = 200 MPa x 60 um
    spring_kd_n_s_m: float = 0.02
    compression: float = 0.05
    areal_density_kg_m2: float = 0.055
    bending_ke: float = 7.0e-3        # D / w: E h^3 / 12 (1 - nu^2) over a ~0.6 mm hinge width
    bending_kd: float = 1.0e-5
    triangle_kd: float = 1.0e-4
    air_drag_kg_m3: float = 0.72
    wave_amp_m: float = 0.0012       # set shape: broad waves
    crease_m: float = 0.0008          # ... and a fold crease
    crease_x_m: float = 0.125
    relief_seed: int = 3
    # tie law
    tie_ke_n_m: float = 12000.0
    tie_peak_n: float = 0.6
    tie_energy_j: float = 5.0e-4
    edge_stretch: float = 0.04        # a broken tie's ligament leaves the torn edge beside it this much longer
    # pull
    fps: float = 24.0
    pad_m: float = 0.010              # pad length along the line
    pad_width_m: float = 0.022        # body pad width across the leg, from the seam
    tab_pad_width_m: float = 0.0395   # tab pad: the whole tab leg (wide flat jaws)
    hold_s: float = 0.5
    lift_s: float = 0.5
    lift_to_m: tuple = (0.012, 0.025)     # pad centre (dx, dz) after the lift
    pull_to_m: tuple = (0.235, 0.140)     # ... at the end of the pull
    pull_speed_m_s: float = 0.15          # along the straight pull path
    pause_s: float = 0.4                  # held up before the pull (the video starts after the lift)
    lift_deg: float = 70.0                # pad pitch after the lift (the tab turned up)
    flip_deg: float = 140.0               # ... at the end of the pull
    end_hold_s: float = 0.5
    # contact
    contact_radius_m: float = 0.0003
    contact_ke: float = 2000.0
    contact_kd: float = 1.0e-3
    friction: float = 0.4
    soft_contact_gap_m: float = 0.002
    self_contact: bool = True
    self_contact_margin_m: float = 0.0003
    self_contact_gap_m: float = 0.0006
    # solver
    substeps: int = 32
    iterations: int = 10
    preroll_frames: int = 12
    cuda_graph: bool = True

    @classmethod
    def from_config(cls, cfg):
        values = {}
        for section in SECTIONS:
            for key, value in (cfg.get(section) or {}).items():
                if key in values:
                    raise ValueError(f"{section}.{key} repeats a key")
                values[key] = value
        unknown = sorted(set(values) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown strip settings: {unknown}")
        spec = cls(**values)
        if spec.substeps < 2 or spec.substeps % 2:
            raise ValueError("substeps must be even (the captured frame swaps two states)")
        if 2 * spec.tie_energy_j / spec.tie_peak_n <= spec.tie_peak_n / spec.tie_ke_n_m:
            raise ValueError("fracture energy must exceed the peak elastic energy")
        return spec

    @property
    def pull_s(self):
        d = np.subtract(self.pull_to_m, self.lift_to_m)
        return float(np.hypot(*d)) / self.pull_speed_m_s

    @property
    def frames(self):
        return int(round((self.hold_s + self.lift_s + self.pause_s + self.pull_s + self.end_hold_s) * self.fps))


def strip_grid(spec):
    """Particles (x, y) of the body leg (rows below the band) then the tab leg, their triangles, the tie pairs."""
    nx = int(round(spec.length_m / spec.cell_m))
    ny = int(round(spec.width_m / spec.cell_m))
    band = ny // 2 - 1                  # the band lies between rows band and band + 1
    xs = np.arange(nx + 1) * spec.cell_m
    ys = np.arange(ny + 1) * spec.cell_m
    legs, tris, start = [], [], 0
    for rows in (np.arange(0, band + 1), np.arange(band + 1, ny + 1)):
        nr = len(rows)
        idx = start + np.arange(nr * (nx + 1)).reshape(nr, nx + 1)
        for j in range(nr - 1):
            for i in range(nx):
                a, b, c, d = idx[j, i], idx[j, i + 1], idx[j + 1, i + 1], idx[j + 1, i]
                if (i + rows[j]) % 2 == 0:
                    tris += [[a, b, c], [a, c, d]]
                else:
                    tris += [[a, b, d], [b, c, d]]
        legs.append(idx)
        start += idx.size
    X, Y = np.meshgrid(xs, ys)
    xy = np.concatenate([np.c_[X[:band + 1].ravel(), Y[:band + 1].ravel()],
                         np.c_[X[band + 1:].ravel(), Y[band + 1:].ravel()]])
    first = int(np.ceil(spec.pretorn_m / spec.cell_m - 1e-9))
    last = int(np.floor((spec.length_m - spec.clamp_m) / spec.cell_m + 1e-9)) - 1
    cols = np.arange(first, last + 1)
    cols = cols[(cols - first) % spec.tie_every == 0]
    ties = np.c_[legs[0][-1, cols], legs[1][0, cols]]
    return dict(nx=nx, ny=ny, band=band, xy=xy, tris=np.array(tris, np.int32), body=legs[0], tab=legs[1],
                tie_cols=cols, ties=ties.astype(np.int32))


@wp.kernel
def cohesive_ties(springs: wp.array(dtype=int), pairs: wp.array(dtype=int), rest: wp.array(dtype=float),
                  pos: wp.array(dtype=wp.vec3), ke: float, kd: float, d0: float, df: float,
                  clock: wp.array(dtype=float), step: wp.array(dtype=int),
                  kappa: wp.array(dtype=float), damage: wp.array(dtype=float), broke_t: wp.array(dtype=float),
                  broke_step: wp.array(dtype=int), stiffness: wp.array(dtype=float),
                  damping: wp.array(dtype=float), edge: wp.array2d(dtype=int), stretch: float):
    """Bilinear softening on the opening of each tie spring; damage never heals. A tie that lets go leaves the
    torn-edge springs beside it (edge[k], both sides) longer by ``stretch``: the drawn-out ligament."""
    k = wp.tid()
    s = springs[k]
    opening = wp.length(pos[pairs[2 * s]] - pos[pairs[2 * s + 1]]) - rest[s]
    kap = wp.max(kappa[k], opening)
    kappa[k] = kap
    d = damage[k]
    if kap > d0:
        d = wp.max(d, wp.min(df * (kap - d0) / (kap * (df - d0)), 1.0))
    if kap >= df:
        d = 1.0
    if d >= 1.0 and damage[k] < 1.0:
        broke_t[k] = clock[0]
        broke_step[k] = step[0]
        for e in range(edge.shape[1]):
            if edge[k, e] >= 0:
                rest[edge[k, e]] = rest[edge[k, e]] * (1.0 + stretch)
    damage[k] = d
    stiffness[s] = (1.0 - d) * ke
    damping[s] = (1.0 - d) * kd


@wp.kernel
def tick(t: wp.array(dtype=float), dt: float, step: wp.array(dtype=int)):
    t[0] = t[0] + dt
    step[0] = step[0] + 1


def _smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def rigid_path(spec, t):
    """Tab pad pose at time t: (displacement of the pad centre, pitch about +y [rad]; +pitch turns the edge the
    leg leaves from, +x, down). Hold, lift and turn the tab up, then pull it up and along the line."""
    a = _smooth((t - spec.hold_s) / spec.lift_s)
    t1 = spec.hold_s + spec.lift_s + spec.pause_s
    u = np.clip((t - t1) / spec.pull_s, 0.0, 1.0)
    ramp = 0.12  # ease in and out over this fraction of the pull, constant speed between
    v = (u * u / (2 * ramp) if u < ramp else (1 - (1 - u) ** 2 / (2 * ramp) - ramp if u > 1 - ramp
                                              else u - ramp / 2)) / (1 - ramp)
    lift, pull = np.array(spec.lift_to_m), np.array(spec.pull_to_m)
    dx, dz = a * lift + v * (pull - lift)
    pitch = np.radians(spec.lift_deg) * a + np.radians(spec.flip_deg - spec.lift_deg) * v
    return np.array([dx, 0.0, dz]), pitch


def film_relief(spec, xy):
    """Height [m] of the film's set shape above flat: soft broad waves and one fold crease, as a piece cut from a
    mailer that was folded in a stack keeps (springs, triangles and bending rest on this shape)."""
    if spec.wave_amp_m <= 0.0 and spec.crease_m <= 0.0:
        return np.zeros(len(xy))
    rng = np.random.default_rng(spec.relief_seed)
    x, y = xy[:, 0], xy[:, 1]
    z = np.zeros(len(xy))
    for _ in range(6):
        lam = rng.uniform(0.035, 0.11)
        ang = rng.uniform(0.0, np.pi)
        z += rng.uniform(0.4, 1.0) * np.sin(2 * np.pi * (x * np.cos(ang) + y * np.sin(ang)) / lam
                                            + rng.uniform(0, 2 * np.pi))
    z *= spec.wave_amp_m / np.abs(z).max()
    # a crease across the strip, slightly skewed
    d = (x - spec.crease_x_m) - 0.18 * (y - 0.5 * spec.width_m)
    z += spec.crease_m * np.exp(-(d / 0.0018) ** 2)
    z -= z.min()
    # taped down flat at both ends
    return z * np.clip((x - 0.012) / 0.02, 0, 1) * np.clip((spec.length_m - spec.clamp_m - 0.004 - x) / 0.02, 0, 1)


class StripSimulation:
    def __init__(self, spec, device=None):
        import newton

        from litchisim.engine.backend.custom.thin_film_vbd import membrane as vbd_membrane
        from demos.laboratory.trash_bag.bag import color_with_springs, follow
        from demos.laboratory.trash_bag.mesh import edges
        from litchisim.engine.backend.custom.thin_film_vbd.adaptive import AdaptiveVBD

        if newton.__version__ != "1.9.0" or wp.__version__ != "1.20.1":
            raise RuntimeError("the courier-bag strip requires the locked Newton 1.9.0 / Warp 1.20.1 runtime")
        started = time.perf_counter()
        self.spec, self.device = spec, wp.get_device(device)
        self.fps, self.frames = spec.fps, spec.frames
        self.substep_dt = 1.0 / spec.fps / spec.substeps
        self.grid = g = strip_grid(spec)
        z0 = spec.contact_radius_m
        rest = np.c_[g["xy"], z0 + film_relief(spec, g["xy"])]
        self.count = len(rest)

        builder = newton.ModelBuilder()
        builder.add_cloth_mesh(pos=wp.vec3(0.0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0),
                               vertices=[wp.vec3(*p) for p in rest], indices=g["tris"].flatten().tolist(),
                               density=spec.areal_density_kg_m2, tri_ke=1.0, tri_ka=1.0, tri_kd=spec.triangle_kd,
                               edge_ke=spec.bending_ke, edge_kd=spec.bending_kd,
                               particle_radius=spec.contact_radius_m)
        film_edges = edges(g["tris"])
        for i, j in film_edges:
            builder.add_spring(int(i), int(j), spec.spring_ke_n_m, spec.spring_kd_n_s_m, 0.0)
        self.film_springs = len(film_edges)
        for i, j in g["ties"]:
            builder.add_spring(int(i), int(j), spec.tie_ke_n_m, spec.spring_kd_n_s_m, 0.0)
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=spec.friction), label="desk")
        color_with_springs(builder)
        model = builder.finalize(device=self.device)
        model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = (spec.contact_ke, spec.contact_kd,
                                                                               spec.friction)
        self.model = model

        # kinematic pads and the clamp
        xy = g["xy"]
        n_pad = int(round(spec.pad_m / spec.cell_m))
        w_pad = int(round(spec.pad_width_m / spec.cell_m))
        w_tab = int(round(spec.tab_pad_width_m / spec.cell_m))
        tab_pad = g["tab"][:w_tab + 1, 1:n_pad + 1].ravel()
        body_pad = g["body"][-w_pad - 1:, 1:n_pad + 1].ravel()
        clamp = np.flatnonzero(xy[:, 0] >= spec.length_m - spec.clamp_m - 1e-9)
        self.tab_pad, self.body_pad, self.clamp = tab_pad, body_pad, clamp
        kin = np.concatenate([tab_pad, body_pad, clamp])
        flags = model.particle_flags.numpy()
        flags[kin] &= ~int(newton.ParticleFlags.ACTIVE)
        model.particle_flags.assign(flags)
        centre = np.r_[rest[tab_pad, :2].mean(axis=0), z0]
        self.pad_centre = centre
        targets = np.repeat(rest[None, kin], self.frames + 1, axis=0)
        self.pad_poses = []
        for k in range(self.frames + 1):
            shift, pitch = rigid_path(spec, k / spec.fps)
            c, s = np.cos(pitch), np.sin(pitch)
            R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])  # R_y(pitch): +x -> (c, 0, -s)
            targets[k, :len(tab_pad)] = (rest[tab_pad] - centre) @ R.T + centre + shift
            self.pad_poses.append((centre + shift, pitch))
        self._ids = wp.array(kin.astype(np.int32), dtype=int, device=self.device)
        self._targets = wp.array(targets.astype(np.float32), dtype=wp.vec3, device=self.device)
        self._follow = follow

        # ties
        n_ties = len(g["ties"])
        self.tie_springs = np.arange(self.film_springs, self.film_springs + n_ties)
        self.d0 = spec.tie_peak_n / spec.tie_ke_n_m
        self.df = 2.0 * spec.tie_energy_j / spec.tie_peak_n
        dev = self.device
        self._tie_springs = wp.array(self.tie_springs.astype(np.int32), dtype=int, device=dev)
        index = {(int(i), int(j)): k for k, (i, j) in enumerate(film_edges)}
        edge = -np.ones((n_ties, 4), np.int32)
        for k, c in enumerate(g["tie_cols"]):
            for side, row in enumerate((g["body"][-1], g["tab"][0])):
                for e, (a, b) in enumerate(((c - 1, c), (c, c + 1))):
                    if 0 <= a and b < len(row):
                        edge[k, 2 * side + e] = index[(min(row[a], row[b]), max(row[a], row[b]))]
        self._edge = wp.array(edge, dtype=int, device=dev)
        self.kappa = wp.zeros(n_ties, dtype=float, device=dev)
        self.damage = wp.zeros(n_ties, dtype=float, device=dev)
        self.broke_t = wp.full(n_ties, -1.0, dtype=float, device=dev)
        self.broke_step = wp.full(n_ties, -1, dtype=int, device=dev)

        self.solver = AdaptiveVBD(model, adaptive=True, air_drag=spec.air_drag_kg_m3, iterations=spec.iterations,
                                  particle_enable_self_contact=spec.self_contact,
                                  particle_self_contact_margin=spec.self_contact_margin_m,
                                  particle_self_contact_gap=spec.self_contact_gap_m,
                                  particle_vertex_contact_buffer_size=32, particle_edge_contact_buffer_size=64)
        vbd_membrane.configure(self.solver, true_membrane=True, compression=spec.compression)
        if spec.self_contact:
            slot = self.solver.CollisionSlot.SOFT_SELF_CONTACT
            self.solver.set_collision_frequency(
                collision_frequency_type={slot: self.solver.CollisionFrequencyType.PRE_INIT})
        self.pipeline = newton.CollisionPipeline(model, soft_contact_gap=spec.soft_contact_gap_m)
        self.contacts = self.pipeline.contacts()
        self.state = [model.state(), model.state()]
        self.control = model.control()
        self.clock = wp.zeros(1, dtype=float, device=dev)
        self.step_count = wp.zeros(1, dtype=int, device=dev)
        self._graph, self._eager = None, 0
        self.frame = 0
        self.ms_per_frame = []
        self.info = dict(particles=int(model.particle_count), triangles=int(model.tri_count), ties=n_ties,
                         springs=int(model.spring_count), colors=len(model.particle_color_groups),
                         build_s=round(time.perf_counter() - started, 2))

    def _simulate(self):
        s, state = self.spec, self.state
        if s.self_contact:
            self.solver.rebuild_bvh(state[0])
        for _ in range(s.substeps):
            state[0].clear_forces()
            wp.launch(self._follow, dim=len(self._ids),
                      inputs=[self.clock, float(self.fps), self._ids, self._targets, state[0].particle_q,
                              state[1].particle_q], device=self.device)
            self.pipeline.collide(state[0], self.contacts)
            self.solver.step(state[0], state[1], self.control, self.contacts, self.substep_dt)
            wp.launch(cohesive_ties, dim=len(self.tie_springs),
                      inputs=[self._tie_springs, self.model.spring_indices, self.model.spring_rest_length,
                              state[1].particle_q, s.tie_ke_n_m, s.spring_kd_n_s_m, self.d0, self.df, self.clock,
                              self.step_count, self.kappa, self.damage, self.broke_t, self.broke_step,
                              self.model.spring_stiffness, self.model.spring_damping, self._edge,
                              s.edge_stretch], device=self.device)
            wp.launch(tick, dim=1, inputs=[self.clock, self.substep_dt, self.step_count], device=self.device)
            state[0], state[1] = state[1], state[0]

    def preroll(self):
        for _ in range(self.spec.preroll_frames):
            self._simulate()
            self.clock.zero_()
        self.step_count.zero_()
        self.broke_t.fill_(-1.0)
        self.broke_step.fill_(-1)

    def step(self):
        started, steady = time.perf_counter(), self._graph is not None
        if self._graph is None and self._eager and self.spec.cuda_graph and self.device.is_cuda:
            with wp.ScopedCapture(device=self.device) as capture:
                self._simulate()
            self._graph = capture.graph
        if self._graph is not None:
            wp.capture_launch(self._graph)
        else:
            self._simulate()
            self._eager += 1
        wp.synchronize_device(self.device)
        if steady:
            self.ms_per_frame.append((time.perf_counter() - started) * 1000.0)
        self.frame += 1

    def positions(self):
        return self.state[0].particle_q.numpy().astype(np.float64)

    def velocities(self):
        return self.state[0].particle_qd.numpy().astype(np.float64)
