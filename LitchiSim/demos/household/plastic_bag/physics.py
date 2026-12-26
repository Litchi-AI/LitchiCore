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


class ShoppingBag(RecordedFilm):
    def __init__(self, cfg, frames):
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
        model = film_model(builder, spec, n, device)
        pins = grid["grips"].ravel()
        targets = self.targets.reshape(frames, len(pins), 3)
        super().__init__(model, spec, FPS, pins, targets, num_envs=n)
        self.check = Intersections(grid["tris"], self.fruit_faces, device)
        self.keep = float(np.exp(-cfg["motion"].get("damping_per_s", 0.0) * self.substep_dt))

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
