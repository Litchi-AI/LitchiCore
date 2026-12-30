"""Shared Newton VBD thin film and three freely moving tetrahedral mandarins."""

import numpy as np
import trimesh
import warp as wp
from demos.household.courier_bag.bag import _color, settle
from demos.laboratory.trash_bag.bag import BagSpec
from demos.laboratory.trash_bag.metrics import stretch_p99
from litchisim.engine.backend.custom.thin_film_vbd.driver import RecordedFilm, film_model
from litchisim.engine.backend.custom.thin_film_vbd.sheet import add_film

from litchisim.engine.backend.custom.device import cuda_device
from litchisim.engine.backend.custom.patch_grip import PatchGrip
from .checks import Intersections
from .pattern import FPS, pattern, tracks


def add_fruit(builder, center, radius, cfg):
    """Fill a convex citrus skin with a radial fan of positive-volume tetrahedra."""
    skin = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    skin.apply_scale([1.0, 1.0, 0.94])
    q = np.vstack([skin.vertices, np.zeros(3)]) + center
    tets = np.column_stack([np.full(len(skin.faces), len(q) - 1), skin.faces])
    e, nu = cfg["young_pa"], cfg["poisson"]
    builder.add_soft_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=[wp.vec3(*v) for v in q],
        indices=tets.ravel().tolist(),
        density=cfg["mass_kg"] / skin.volume,
        k_mu=e / (2 * (1 + nu)),
        k_lambda=e * nu / ((1 + nu) * (1 - 2 * nu)),
        k_damp=cfg["damping_s"],
        particle_radius=0.0035,
    )
    return np.asarray(skin.faces, np.int32), len(q)


@wp.kernel(enable_backward=False)
def _drive_handles(clock: wp.array(dtype=float), fps: float, dt: float, count: int, active: int,
                   ids: wp.array(dtype=int), targets: wp.array2d(dtype=wp.vec3),
                   lost: wp.array(dtype=int), flags: wp.array(dtype=wp.int32),
                   q: wp.array(dtype=wp.vec3), other: wp.array(dtype=wp.vec3),
                   v: wp.array(dtype=wp.vec3), jaw_v: wp.array(dtype=wp.vec3),
                   drive: wp.array(dtype=wp.vec3), override: wp.array(dtype=int), speed_limit: float):
    j = wp.tid()
    i = ids[j]
    if lost[j // count] != 0:
        if (flags[i] & active) == 0:
            v[i] = jaw_v[j]
            flags[i] = flags[i] | active
        return
    # The native recorded driver has one clock and one override. A
    # streaming workspace can instead supply one of each per local world.
    world = j // targets.shape[1]
    x = wp.clamp(clock[wp.min(world, clock.shape[0] - 1)] * fps, 0.0, float(targets.shape[0] - 1))
    k = int(x)
    a = x - float(k)
    column = j % targets.shape[1]
    target = targets[k, column] * (1.0 - a) + targets[wp.min(k + 1, targets.shape[0] - 1), column] * a
    if override[wp.min(world, override.shape[0] - 1)] != 0:
        velocity = drive[j // count]
        target = q[i] + velocity * (dt * speed_limit / wp.max(speed_limit, wp.length(velocity)))
    jaw_v[j] = (target - q[i]) / dt
    q[i] = target
    other[i] = target


class ShoppingBag(RecordedFilm):
    # Dropped film folds back onto itself on the table.
    vertex_slots, edge_slots = 128, 192

    def __init__(self, cfg, frames, *, record=True):
        import newton

        device = cuda_device(cfg["sim"]["device"])
        n = cfg["sim"].get("num_envs", 1)
        spec = BagSpec.from_config(cfg)
        grid = self.grid = pattern(spec.cell_m)
        self.targets = tracks(grid, cfg["motion"], frames - 1)
        q = grid["points"].copy()
        q[:, 0] -= cfg["motion"]["travel_m"] / 2
        # Linear slack along each 128 mm strap, measured in 216 mm body heights.
        handle_ratio = 0.5926
        q[:, 2] -= 0.025 * np.clip((grid["chart"][:, 2] - 1.0) / handle_ratio, 0.0, 1.0)
        self.count = len(q)
        builder = newton.ModelBuilder()
        self.rest_pairs, self.rest_lengths = add_film(builder, q, grid, spec)
        self.film_mass = sum(builder.particle_mass)
        # Two fruit rest near the bottom, one settles in the gap during preroll.
        for x, y, z, r in (
            (-0.052, -0.010, 0.048, 0.032),
            (0.052, -0.010, 0.048, 0.033),
            (0.002, 0.022, 0.108, 0.032),
        ):
            center = np.array([x - cfg["motion"]["travel_m"] / 2, y, z])
            self.fruit_faces, self.fruit_count = add_fruit(builder, center, r, cfg["produce"])
        self.load_mass = float(sum(builder.particle_mass) - self.film_mass)
        floor = newton.ModelBuilder.ShapeConfig(mu=spec.friction, has_shape_collision=False)
        builder.add_ground_plane(cfg=floor)
        _color(builder)
        model = film_model(builder, spec, n, device, vertex_slots=self.vertex_slots, edge_slots=self.edge_slots)
        pins = grid["grips"].ravel()
        targets = self.targets.reshape(frames, len(pins), 3)
        super().__init__(model, spec, FPS, pins, targets, num_envs=n, record=record, shared_targets=True)
        self.drive = wp.zeros(n*2, dtype=wp.vec3, device=device)
        self.override = wp.zeros(1, dtype=int, device=device)
        self.speed_limit = float(cfg["motion"].get("max_jaw_speed_m_s", 1.0))
        if not np.isfinite(self.speed_limit) or self.speed_limit <= 0:
            raise ValueError("positive jaw speed limit required")
        self.active = int(newton.ParticleFlags.ACTIVE)
        self.held_flags = wp.clone(model.particle_flags)
        self.jaw_v = wp.zeros(len(self._follow_ids), dtype=wp.vec3, device=device)
        self.patch_size = grid["grips"].shape[1]
        self.grip = PatchGrip(model, list(grid["grips"]), worlds=n,
                              mass=np.asarray(builder.particle_mass)[grid["grips"]],
                              normal_n=cfg["motion"].get("grip_normal_n", 32.0),
                              friction=cfg["motion"].get("grip_friction", .75),
                              normal=(0., 1., 0.), compression=spec.compression)
        self.check = Intersections(grid["tris"], self.fruit_faces, device)
        self.keep = float(np.exp(-cfg["motion"].get("damping_per_s", 0.0) * self.substep_dt))

    def reset(self):
        self.drive.zero_()
        self.override.zero_()
        self.grip.reset()
        self.jaw_v.zero_()
        wp.copy(self.model.particle_flags, self.held_flags)
        super().reset()

    def apply(self, *, grip_normal_n=None, jaw_velocity_m_s=None):
        """Latch policy inputs. Reset restores control by the reference path."""
        if jaw_velocity_m_s is not None:
            value = jaw_velocity_m_s
            if (not isinstance(value, wp.array) or value.device != self.device or
                    value.dtype != wp.vec3 or value.shape != self.drive.shape):
                raise ValueError(f"expected {len(self.drive)} CUDA jaw velocities on {self.device}")
            if self.history is not None:
                raise ValueError("use ShoppingBag(..., record=False) for velocity control")
            wp.copy(self.drive, value)
            self.override.fill_(1)
        if grip_normal_n is not None:
            self.grip.set_force(grip_normal_n)

    def drive_pins(self):
        a, b = self.state
        self.grip.check(a.particle_q, self.substep_dt)
        wp.launch(_drive_handles, len(self._follow_ids), device=self.device, inputs=[
            self.clock, float(self.fps), self.substep_dt, self.patch_size, self.active,
            self._follow_ids, self._follow_targets, self.grip.released, self.model.particle_flags,
            a.particle_q, b.particle_q, a.particle_qd, self.jaw_v, self.drive, self.override, self.speed_limit])

    def after_solve(self, state):
        # Same mass-proportional velocity damping as the courier-bag demo.
        if self.keep < 1.0:
            wp.launch(
                settle,
                dim=self.model.particle_count,
                inputs=[state.particle_qd, self.keep],
                device=self.device,
            )

    def split(self, q):
        return q[: self.count], q[self.count :].reshape(3, self.fruit_count, 3)

    def points(self):
        return self.split(self.state[0].particle_q[:self.stride].numpy())

    @property
    def rows(self):
        return self.observe(0)

    def observe(self, world):
        """Evaluate every recorded frame at an observation boundary."""
        rows = self._rows if world == 0 else []
        if len(rows) == self.recorded:
            return rows
        points = self.samples(world, len(rows))
        for q in points:
            film, fruit = self.split(q)
            row = self.measure(film, fruit, len(rows))
            row["crossings"] = self.check(film, fruit[:, :-1])
            rows.append(row)
        return rows

    def measure(self, film, fruit, frame):
        if not np.isfinite(film).all() or not np.isfinite(fruit).all():
            raise FloatingPointError(f"nonfinite state at frame {frame}")
        grip = film[self.grid["grips"]]
        centers = fruit[:, :-1].mean(axis=1)
        row = dict(
            frame=frame,
            bottom_m=float(film[:, 2].min()),
            fruit_bottom_m=float(fruit[:, :, 2].min()),
            fruit_x_m=float(centers[:, 0].mean()),
            fruit_z_m=float(centers[:, 2].mean()),
            highest_center_m=float(centers[:, 2].max()),
            grip_error_m=float(np.linalg.norm(grip - self.targets[frame], axis=2).max()),
            strain_p99=stretch_p99(film, self.rest_pairs, self.rest_lengths),
        )
        return row
