"""CUDA coupling of the existing Panda, translational contact probes and porous pad."""

import mujoco
import numpy as np
import warp as wp

from litchisim.engine.backend.cuda_mj import CudaMjStep, vec5
from litchisim.engine.backend.custom.surface_film_batch import PadInputs

F = wp.float64


@wp.kernel
def _friction(
    positions: wp.array2d(dtype=wp.vec3),
    cells: wp.array(dtype=int),
    pairs: wp.array(dtype=int),
    h: wp.array2d(dtype=F),
    x0: F,
    y0: F,
    dx: F,
    dy: F,
    cols: int,
    rows: int,
    dry: F,
    wet: F,
    friction: wp.array2d(dtype=vec5),
):
    e, i = wp.tid()
    p = positions[e, cells[i]]
    x = wp.clamp(int((F(p[0]) - x0) / dx), 0, cols - 1)
    y = wp.clamp(int((F(p[1]) - y0) / dy), 0, rows - 1)
    mu = dry + (wet - dry) * (F(1.0) - wp.exp(-h[e, y * cols + x] / F(0.0001)))
    f = friction[e, pairs[i]]
    f[0] = float(mu)
    f[1] = float(mu)
    friction[e, pairs[i]] = f


@wp.kernel
def _control(
    index: wp.array(dtype=int),
    reference: wp.array2d(dtype=float),
    position: wp.array2d(dtype=float),
    velocity: wp.array2d(dtype=float),
    bias: wp.array2d(dtype=float),
    effort: wp.array2d(dtype=float),
    qid: wp.array(dtype=int),
    vid: wp.array(dtype=int),
    gains: wp.array(dtype=wp.vec3),
    xpos: wp.array2d(dtype=wp.vec3),
    head: int,
    stats: wp.array2d(dtype=float),
):
    e, j = wp.tid()
    k = index[0]
    a = qid[j]
    b = vid[j]
    g = gains[j]
    u = g[0] * (reference[k, j] - position[e, a]) + g[1] * (reference[k, j + 9] - velocity[e, b])
    if j < 7:
        u += bias[e, b]
    effort[e, b] = wp.clamp(u, -g[2], g[2])
    if j == 0:
        target = wp.vec3(reference[k, 18], reference[k, 19], reference[k, 20])
        stats[e, 0] = wp.max(stats[e, 0], wp.length(target - xpos[e, head]))


@wp.kernel
def _next(index: wp.array(dtype=int)):
    index[0] += 1


@wp.kernel
def _forces(
    nacon: wp.array(dtype=int),
    world: wp.array(dtype=int),
    geom: wp.array(dtype=wp.vec2i),
    dist: wp.array(dtype=float),
    force: wp.array(dtype=wp.spatial_vector),
    floor: int,
    lookup: wp.array(dtype=int),
    sums: wp.array2d(dtype=F),
    stats: wp.array2d(dtype=float),
):
    i = wp.tid()
    if i >= nacon[0]:
        return
    a, b = geom[i][0], geom[i][1]
    if a == floor or b == floor:
        j = lookup[wp.where(a == floor, b, a)]
        if j >= 0:
            e = world[i]
            wp.atomic_add(sums, e, j, F(wp.max(0.0, force[i][0])))
            wp.atomic_max(stats, e, 1, -dist[i])


@wp.kernel
def _pad(
    p: wp.array2d(dtype=wp.vec3),
    r: wp.array2d(dtype=wp.mat33),
    head: int,
    dt: F,
    substeps: int,
    qpos: wp.array2d(dtype=float),
    qid: wp.array(dtype=int),
    limits: wp.array(dtype=wp.vec2),
    pos: wp.array(dtype=wp.vec3d),
    rot: wp.array(dtype=wp.mat33d),
    vel: wp.array(dtype=wp.vec3d),
    forces: wp.array2d(dtype=F),
    stats: wp.array2d(dtype=float),
):
    e = wp.tid()
    point = wp.vec3d(p[e, head])
    vel[e] = (point - pos[e]) / dt
    pos[e] = point
    rot[e] = wp.mat33d(r[e, head])
    normal = F(0.0)
    for i in range(forces.shape[1]):
        forces[e, i] = forces[e, i] / F(substeps)
        normal += forces[e, i]
    stats[e, 2] = wp.max(stats[e, 2], float(normal))
    if normal > F(0.5):
        stats[e, 3] += 1.0
    margin = float(1.0e6)
    for j in range(7):
        q = qpos[e, qid[j]]
        margin = wp.min(margin, wp.min(q - limits[j][0], limits[j][1] - q))
    stats[e, 4] = wp.max(stats[e, 4], -margin)


@wp.kernel
def _cloth_loads(
    probes: wp.array2d(dtype=F),
    loads: wp.array2d(dtype=F),
    nx: int,
    ny: int,
):
    # Integrate a bilinear reconstruction of probe pressure over each
    # equal-area cloth cell. In 1D the two half cells give weights 1/8,
    # 3/4 and 1/8. Constant extension at the edge preserves total force.
    e, cell = wp.tid()
    x, y = cell // ny, cell % ny
    value = F(0.0)
    for i in range(-1, 2):
        for j in range(-1, 2):
            ix = wp.clamp(x + i, 0, nx - 1)
            iy = wp.clamp(y + j, 0, ny - 1)
            weight = wp.where(i == 0, 6, 1) * wp.where(j == 0, 6, 1)
            value += F(weight) * probes[e, ix * ny + iy]
    loads[e, cell] = value / F(64.0)


@wp.kernel
def _defaults(stats: wp.array2d(dtype=float)):
    e = wp.tid()
    stats[e, 4] = -1.0e6


class MopDynamics:
    """One full GPU tick includes all robot substeps and the shared film update."""

    def __init__(self, world):
        w = world
        self.world = w
        self.ticks = 0
        self.limit = int(np.ceil((w.end_time + w.task["lift_s"] + 0.8) / w.dt - 1.0e-9))
        sim = w.cfg["sim"]
        n = sim.get("num_envs", 1)
        device = w.cfg["film"].get("batch_device", w.cfg.get("device", "cuda:0"))
        # MuJoCo Warp rejects box-mesh margins with multi-contact CCD.
        # Preserve the original margins and the explicit sphere/plane pairs.
        w.model.opt.disableflags |= (
            mujoco.mjtDisableBit.mjDSBL_MULTICCD | mujoco.mjtDisableBit.mjDSBL_NATIVECCD
        )
        self.rigid = r = CudaMjStep(
            w.model,
            w.data,
            device=device,
            num_envs=n,
            contacts=w.film.cells + 52,
            rows=4 * (w.film.cells + 52) + 20,
            batch_sizes={"pair_friction": n},
        )
        self.film = w.film.batch(n, device=r.device)
        with wp.ScopedDevice(r.device):
            self.pad = PadInputs(
                wp.array(np.tile(w.previous_position, (n, 1)), dtype=wp.vec3d),
                wp.zeros(n, dtype=wp.mat33d),
                wp.zeros((n, w.film.cells), dtype=F),
                wp.zeros(n, dtype=wp.vec3d),
            )
            self.probes = wp.zeros_like(self.pad.forces)
            self.initial = wp.clone(self.pad.positions)
            self.stats = wp.zeros((n, 5), dtype=float)
            wp.launch(_defaults, n, inputs=[self.stats])
            self.cells = wp.array(w.cell_geoms, dtype=int)
            self.pairs = wp.array(w.pairs, dtype=int)
            ids = np.full(w.model.ngeom, -1, dtype=np.int32)
            ids[w.cell_geoms] = np.arange(w.film.cells)
            self.lookup = wp.array(ids, dtype=int)
            c = w.controller
            self.qid = wp.array(np.r_[c.aq, c.fq], dtype=int)
            self.vid = wp.array(np.r_[c.ad, c.fd], dtype=int)
            self.limits = wp.array(w.model.jnt_range[c.joints], dtype=wp.vec2)
            self.gains = wp.array(
                np.column_stack(
                    (
                        [1200, 1200, 1000, 800, 400, 300, 200, 3500, 3500],
                        [85, 85, 70, 56, 28, 21, 14, 30, 30],
                        [87] * 4 + [12] * 3 + [c.cfg["robot"]["finger_force_limit_N"]] * 2,
                    )
                ),
                dtype=wp.vec3,
            )
            # Pre-sample only the commanded spline and tracking target. The
            # actual pose, velocity and contact loads come from integration.
            times = np.arange(self.limit * w.substeps) * r.dt
            refs = np.zeros((len(times), 21), np.float32)
            refs[:, :7] = w.reference_spline(times)
            refs[:, 7:9] = 0.018
            refs[:, 9:16] = w.reference_spline(times, 1)
            refs[:, 18:] = np.asarray([w.head_target(t) for t in times])
            self.reference = wp.array(refs, dtype=float)
            self.index = wp.zeros(1, dtype=int)
            self.contacts = wp.array(np.arange(r.data.naconmax, dtype=np.int32), dtype=int)
            self.wrenches = wp.empty(r.data.naconmax, dtype=wp.spatial_vector)

    def _advance(self):
        r = self.rigid
        w = self.world
        d, m = r.data, r.model
        f = w.film
        wp.launch(
            _friction,
            (r.num_envs, f.cells),
            inputs=[
                d.geom_xpos,
                self.cells,
                self.pairs,
                self.film.fields.h,
                f.x0,
                f.y0,
                f.dx,
                f.dy,
                f.cols,
                f.rows,
                w.pad["dry_friction"],
                w.pad["wet_friction"],
                m.pair_friction,
            ],
        )
        self.probes.zero_()
        # Split once at the controller. The impulses from step2 are the
        # actual loads used for integration. A second forward solve after
        # integration would measure different loads at the updated pose.
        for _ in range(w.substeps):
            r.solver.prepare_control()
            wp.launch(
                _control,
                (r.num_envs, 9),
                inputs=[
                    self.index,
                    self.reference,
                    d.qpos,
                    d.qvel,
                    d.qfrc_bias,
                    d.qfrc_applied,
                    self.qid,
                    self.vid,
                    self.gains,
                    d.xpos,
                    w.head,
                    self.stats,
                ],
            )
            r.integrate()
            r.check_step()
            r.contact_forces(self.contacts, False, self.wrenches)
            wp.launch(
                _forces,
                d.naconmax,
                inputs=[
                    d.nacon,
                    d.contact.worldid,
                    d.contact.geom,
                    d.contact.dist,
                    self.wrenches,
                    w.floor_geom,
                    self.lookup,
                    self.probes,
                    self.stats,
                ],
            )
            wp.launch(_next, 1, inputs=[self.index])
        r.solver.kinematics()
        wp.launch(
            _pad,
            r.num_envs,
            inputs=[
                d.xpos,
                d.xmat,
                w.head,
                w.dt,
                w.substeps,
                d.qpos,
                self.qid,
                self.limits,
                self.pad.positions,
                self.pad.rotations,
                self.pad.velocities,
                self.probes,
                self.stats,
            ],
        )
        wp.launch(_cloth_loads, self.probes.shape, inputs=[self.probes, self.pad.forces, f.nx, f.ny])
        self.film.step(w.dt, self.pad, absorption=w.task["absorption_enabled"])

    def step(self):
        if self.ticks >= self.limit:
            raise RuntimeError("mop reference exhausted")
        self.rigid.step(self._advance)
        self.ticks += 1

    def reset(self):
        self.rigid.reset()
        self.film.reset()
        wp.copy(self.pad.positions, self.initial)
        self.probes.zero_()
        self.pad.forces.zero_()
        self.pad.velocities.zero_()
        self.pad.rotations.zero_()
        self.index.zero_()
        self.stats.zero_()
        wp.launch(_defaults, self.rigid.num_envs, inputs=[self.stats], device=self.rigid.device)
        self.ticks = 0

    def observe(self):
        """Single visible world for rendering. No host state feeds the next tick."""
        w = self.world
        self.rigid.observe(w.data)
        w.data.time = self.ticks * w.dt
        w.data.xpos[:] = self.rigid.data.xpos[:1].numpy()[0]
        w.data.xmat[:] = self.rigid.data.xmat[:1].numpy()[0].reshape(-1, 9)
        w.data.xquat[:] = self.rigid.data.xquat[:1].numpy()[0]
        w.last_forces = self.pad.forces[:1].numpy()[0]
        w.previous_position = w.data.xpos[w.head].copy()
        w.film.observe(self.film)

    def validate(self):
        self.rigid.validate()
        stats = self.stats.numpy()
        if (
            not np.isfinite(stats).all()
            or np.any(stats[:, 0] > 0.035)
            or np.any(stats[:, 1] > 0.003)
            or np.any(stats[:, 4] > 0.01)
        ):
            raise RuntimeError(f"robot tracking, penetration or joint limit failed: {stats.max(axis=0)}")
        w = self.world
        errors = self.film.validate()
        if np.max(errors) >= 1e-10:
            raise RuntimeError("water or pigment balance failed")
        if self.ticks >= self.limit and w.task["contact_enabled"] and w.task["absorption_enabled"]:
            pickup = self.film.fields.dirt_load.numpy().sum(axis=1)
            fraction = pickup / w.film.initial_floor_dirt
            failed = (fraction < w.task["minimum_removed_fraction"]) | (stats[:, 3] * w.dt <= 2.0)
            if failed.any():
                raise RuntimeError(
                    f"{failed.sum()}/{failed.size} worlds failed pickup or contact, "
                    f"minimum removal {fraction.min():.4%}, shortest contact {stats[:, 3].min() * w.dt:.4f} s"
                )
        tracking, penetration, normal, ticks, neg_margin = map(float, stats[0])
        w.max_tracking_error_m = tracking
        w.max_penetration_m = penetration
        w.peak_normal_N = normal
        w.time_contact_s = ticks * w.dt
        w.minimum_joint_margin_rad = -neg_margin
