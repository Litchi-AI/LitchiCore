"""Gather a hand towel in two pinches and lay it over a bathroom rail."""

from collections import deque
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from demos.food.flip_a_pancake.kitchen import ceramic_tiles
from litchisim.engine.backend.mujoco_contacts import (
    ContactSequence,
    bounded,
    jerk_limited,
)
from litchisim.engine.mujoco_fixture import fixture_setup, fixture_spec
from litchisim.engine.robot.dexterous_hand import DexterousHand


from .fabric import TerrySurface


class Towel(ContactSequence):
    def __init__(self, cfg):
        spec = fixture_spec(Path(__file__).with_name("fixture.xml"), cfg)
        opts = cfg["towel"]
        self.feed = bounded(opts["feed_behind_m"], "feed_behind_m", 0.0, 0.085)
        spec.body("fitting").pos[1] += bounded(
            opts["rail_offset_m"], "rail_offset_m", -0.012, 0.012
        )
        self.home = np.array([0.0, -0.135, 0.482])
        self.pickup_offsets = np.array([[-0.084, 0.0, 0.0], [0.084, 0.0, 0.0]])
        self.hand_offsets = np.array([[-0.063, -0.006, 0.005], [0.063, 0.006, -0.005]])
        self.hands = [
            DexterousHand(
                spec,
                side,
                self.home + d,
                opening=0.036,
                closing=-0.030,
                wrap=True,
                basis=Rotation.from_euler("y", angle, degrees=True).as_matrix(),
            )
            for side, d, angle in zip(("left", "right"), self.pickup_offsets, (-18, 18))
        ]
        super().__init__(spec)
        # Mass-proportional damping complements the shell's strain-rate losses.
        # It acts on translating cloth nodes and produces zero force at rest.
        nodes = np.isin(self.model.dof_bodyid, self.model.flex_vertbodyid)
        self.model.dof_damping[nodes] = (
            1.6 * self.model.body_mass[self.model.dof_bodyid[nodes]]
        )
        for h in self.hands:
            h.bind_grasp(self, {"terry"}, 0.99)
        self.rail = self.data.geom("rail")
        self.rest = self.data.flexvert_xpos.copy()
        row_heights = np.round(self.rest[:, 2], 5)
        self.rows = np.stack(
            [np.flatnonzero(row_heights == z) for z in np.unique(row_heights)]
        )
        self.edges = self.rows[[-1, 0]]
        self.near_panel = self.far_panel = self.wrapped_fraction = 0.0
        self.start = self.home.copy()
        self.grip_s = self.support_s = self.free = self.peak_load = 0.0
        self.held_at_release = False
        self.prepare_grasp()
        self.initial_hem_bow = self.hem_bow()
        self.previous_hem = self.data.flexvert_xpos[self.rows[0]].mean(axis=0)
        self.hem_speed_squared = deque(
            maxlen=max(1, round(0.48 / self.model.opt.timestep))
        )

    def prepare_grasp(self):
        """Gather slack with the fingertips and let the free hem hang before frame zero."""
        dt = self.model.opt.timestep
        for step in range(round(1.0 / dt)):
            offsets = jerk_limited(
                self.pickup_offsets, self.hand_offsets, step * dt - 0.12, 0.60
            )
            for hand, offset in zip(self.hands, offsets):
                hand.drive(self.home + offset, 0.99)
            mjcf.advance(self.model, self.data)
        self.data.time = 0.0
        mjcf.kinematics(self.model, self.data)

    def hem_bow(self):
        """Maximum distance of the free hem from the straight line between its corners."""
        points = self.data.flexvert_xpos[self.rows[0]]
        axis = points[-1] - points[0]
        axis = axis / max(np.linalg.norm(axis), 1e-12)
        offset = points - points[0]
        return float(
            np.linalg.norm(offset - (offset @ axis)[:, None] * axis, axis=1).max()
        )

    def hem(self):
        return self.data.flexvert_xpos[self.edges[0]].mean(axis=0)

    def ends(self):
        return np.array([self.data.flexvert_xpos[e].mean(axis=0) for e in self.edges])

    def rail_section(self):
        """Measure the two panel crossings for each material strip across the width."""
        profile = self.data.flexvert_xpos[self.rows] - self.rail.xpos
        level = -0.022
        height = profile[:, :, 2]
        above = height > level
        crosses = above[1:] != above[:-1]
        columns = np.arange(profile.shape[1])
        first = crosses.argmax(axis=0)
        last = crosses.shape[0] - 1 - crosses[::-1].argmax(axis=0)
        valid = (
            (crosses.sum(axis=0) >= 2)
            & ~above[0]
            & ~above[-1]
            & (height.max(axis=0) > 0.009)
        )

        def y_at_cut(indices):
            a = profile[indices, columns]
            b = profile[indices + 1, columns]
            dz = b[:, 2] - a[:, 2]
            ratio = np.divide(level - a[:, 2], dz, out=np.zeros_like(dz), where=dz != 0)
            return a[:, 1] + ratio * (b[:, 1] - a[:, 1])

        near, far = y_at_cut(first), y_at_cut(last)
        wrapped = valid & (near < -0.006) & (far > 0.006)
        if not np.any(wrapped):
            return 0.0, 0.0, 0.0
        return (
            float(np.median(near[wrapped])),
            float(np.median(far[wrapped])),
            float(np.mean(wrapped)),
        )

    def held(self):
        return all(h.opposed({"terry"}) for h in self.hands)

    def rail_load(self):
        return self.loads.get(("rail", "terry"), 0.0)

    def change(self):
        self.start = np.mean([h.reference() for h in self.hands], axis=0)
        self.advance()

    def command(self):
        s, t = self.stage, self.age
        back = self.rail.xpos[1] - 0.056 + 1.93 * self.feed
        loc = self.rail.xpos
        grip = 0.99
        span = 1.0
        if s == 0:
            p = self.home
        elif s == 1:
            p = jerk_limited(self.start, loc + [0.0, -0.048, 0.172], t, 0.80)
        elif s == 2:
            p = jerk_limited(self.start, np.array([0.0, back, loc[2] + 0.135]), t, 0.82)
        elif s == 3:
            p = jerk_limited(self.start, np.array([0.0, back, loc[2] + 0.008]), t, 0.65)
            span = jerk_limited(1.0, 0.88, t, 0.45)
        else:
            p = self.start
            span = 0.88
        for i, (hand, offset) in enumerate(zip(self.hands, self.hand_offsets)):
            point = p + offset * [span, 1.0, 1.0]
            if s == 4:
                # One hand opens first while its neighbour still supports that side.
                age = t - 0.10 * i
                grip = jerk_limited(0.99, 0.0, age, 0.24)
                point += jerk_limited(
                    np.zeros(3),
                    np.array([0.20 * offset[0], -0.025, 0.115]),
                    age - 0.19,
                    0.70,
                )
            hand.drive(point, grip)

    def observe(self):
        dt = self.model.opt.timestep
        held = self.held()
        hem = self.data.flexvert_xpos[self.rows[0]].mean(axis=0)
        velocity = (hem - self.previous_hem) / dt
        self.hem_speed_squared.append(float(velocity @ velocity))
        self.previous_hem = hem
        self.peak_load = max(self.peak_load, self.rail_load())
        if held and self.stage < 4:
            self.grip_s += dt
        if self.stage == 0 and self.age > 0.30 and held:
            self.change()
        elif self.stage == 1 and self.age > 0.83 and held:
            self.change()
        elif self.stage == 2 and held:
            crossed = (
                self.hem()[1] > self.rail.xpos[1] + 0.020 and self.rail_load() > 0.05
            )
            if crossed or self.age > 0.87:
                self.change()
        elif self.stage == 3 and self.age > 0.59 and held:
            self.held_at_release = True
            self.change()
        elif self.stage == 4:
            clear = not any(h.touches({"terry"}) for h in self.hands)
            ends = self.ends() - self.rail.xpos
            self.free = self.free + dt if clear else 0.0
            self.near_panel, self.far_panel, self.wrapped_fraction = self.rail_section()
            hanging = (
                self.wrapped_fraction >= 0.70
                and np.all(ends[:, 2] < -0.050)
                and self.rail_load() > 0.10
                and not self.touches("floor", "terry")
            )
            self.support_s = self.support_s + dt if clear and hanging else 0.0

    def measurements(self):
        ends = self.ends() - self.rail.xpos
        return {
            **self.report(),
            "two_hand_grasp_s": self.grip_s,
            "gripped_at_release": self.held_at_release,
            "rail_normal_N": self.rail_load(),
            "rail_peak_N": self.peak_load,
            "initial_free_hem_bow_m": self.initial_hem_bow,
            "free_hem_bow_m": self.hem_bow(),
            "free_hem_recent_speed_rms_m_s": float(
                np.sqrt(np.mean(self.hem_speed_squared))
            )
            if self.hem_speed_squared
            else 0.0,
            "hands_off_s": self.free,
            "unsupported_by_hands_on_rail_s": self.support_s,
            "back_hem_drop_m": float(-ends[0, 2]),
            "front_hem_drop_m": float(-ends[1, 2]),
            "wrapped_width_fraction": self.wrapped_fraction,
            "near_panel_offset_m": float(self.near_panel),
            "far_panel_offset_m": float(self.far_panel),
            "back_hem_offset_m": float(ends[0, 1]),
            "front_hem_offset_m": float(ends[1, 1]),
            "floor_contact": self.touches("floor", "terry"),
            "success": bool(
                self.grip_s > 1.5 and self.held_at_release and self.support_s > 0.55
            ),
        }


def build(cfg):
    w = Towel(cfg)
    setup = fixture_setup(cfg, w, textures={"tile_wall": ((0, 2), ceramic_tiles)})
    size = w.model.geom_size[w.rail.id]
    rail = (
        w.rail.xpos.copy(),
        w.rail.xmat.reshape(3, 3)[:, 2].copy(),
        size[0],
        size[1],
    )
    fabric = TerrySurface(w.rest[w.rows], rail)
    register, snapshot = setup.register, setup.snapshot

    def add(frontend):
        register(frontend)
        if hasattr(frontend, "fallback_camera"):
            frontend.fallback_camera = {
                **cfg["render"]["camera"],
                "name": "source",
                "up": [0, 0, 1],
            }
        fabric.register(frontend, w.data.flexvert_xpos[w.rows])

    def update(frontend, t):
        snapshot(frontend, t)
        fabric.update(frontend, w.data.flexvert_xpos[w.rows])

    setup.register, setup.snapshot = add, update
    return setup
