"""Turn three separate pancakes on one griddle using a single free spatula."""

from math import radians
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.mujoco_contacts import ContactSequence, bounded, interpolate, jerk_limited
from litchisim.engine.robot.dexterous_hand import DexterousHand
from litchisim.engine.mujoco_fixture import fixture_setup, fixture_spec
from demos.food.meat_cutting.materials import wood_texture
from .bending import add_rim, angular_stiffness, ROOT, RADIUS
from .crumb import PancakeSurface
from .kitchen import CartesianWrist, ceramic_tiles, kitchen


class PancakeTurn(ContactSequence):
    suffixes = ("", "_2", "_3")
    blade = ("blade", "bevel", "leading_edge")

    def __init__(self, cfg):
        spec = fixture_spec(Path(__file__).with_name("fixture.xml"), cfg)
        params = cfg["turner"]
        self.insertion = bounded(params["insertion_m"], "insertion_m", 0.0, 0.21)
        self.turn_time = bounded(params["roll_time_s"], "roll_time_s", 0.075, 0.55)
        offset = bounded(params["pancake_offset_m"], "pancake_offset_m", -0.014, 0.014)
        self.stiffness = angular_stiffness(cfg["pancake"])
        damping = bounded(cfg["pancake"]["damping_ratio"], "pancake.damping_ratio", 0.05, 2.0)
        rims = []
        for i, suffix in enumerate(self.suffixes):
            rims.append(add_rim(spec, suffix, i, self.stiffness, damping))
            spec.body("cake" + suffix).pos[1] += offset
        kitchen(spec)
        self.home = np.array(spec.body("turner").pos)
        self.handle_local = np.array([-0.175, 0.0, 0.024])
        self.squeeze = bounded(params.get("grasp_fraction", 1.0), "grasp_fraction", 0.0, 1.0)
        self.hand = DexterousHand(
            spec,
            "right",
            self.home + self.handle_local,
            basis=Rotation.from_euler("x", -35.0, degrees=True).as_matrix(),
            opening=0.062,
            closing=-0.032,
            wrap=True,
        )
        super().__init__(spec)
        self.hand.bind_grasp(self, {"grip", "shank"}, 0.62 * self.squeeze)
        self.tool = self.data.body("turner")
        self.cakes = [self.data.body("cake" + suffix) for suffix in self.suffixes]
        self.starts = [cake.xpos.copy() for cake in self.cakes]
        self.faces = [
            tuple(name + suffix for name in ("cake_edge", "first_face", "second_face")) + tuple(rims[i])
            for i, suffix in enumerate(self.suffixes)
        ]
        self.bend_qpos = np.array([
            [self.model.joint("bend_" + name).qposadr[0] for name in names] for names in rims
        ])
        self.peak_bend = np.zeros(3)
        self.active = 0
        self.supported = [0.0] * 3
        self.gripped_s = [0.0] * 3
        self.stable = [0.0] * 3
        self.peak = [float(p[2]) for p in self.starts]
        self.turn_started = [False] * 3
        self.landings = [None] * 3
        self.lost_grip = self.longest_gap = 0.0
        self.scoop_trim = np.zeros(2)
        self.free_gap = self.max_free_gap = 0.0
        self.carry_gap = self.max_carry_gap = 0.0

    def tool_loaded(self, index):
        return any(self.touches(face, blade) for face in self.faces[index] for blade in self.blade)

    def command_first(self):
        s, t = self.stage, self.age
        reach = lift = roll = side = 0.0
        if s >= 1:
            reach = interpolate(0.0, self.insertion, self.data.time - self.entered[1], 0.83)
        if s >= 2:
            lift = interpolate(0.0, 0.128, self.data.time - self.entered[2], 0.51)
        if s >= 3:
            after = self.data.time - self.entered[3]
            roll = jerk_limited(0.0, radians(99.0), after, self.turn_time)
            reach -= jerk_limited(0.0, 0.11, after - 0.25 * self.turn_time, 0.34)
            reach += jerk_limited(0.0, 0.025, after, 0.35)
            lift += jerk_limited(0.0, 0.045, after, self.turn_time)
            side = jerk_limited(0.0, 0.025, after, self.turn_time)
        if s == 4:
            recover = self.age - 0.28
            roll -= jerk_limited(0.0, radians(91.0), recover, 1.10)
            reach -= jerk_limited(0.0, 0.04, recover, 0.68)
            lift -= jerk_limited(0.0, 0.105, recover - 0.36, 1.02)
        turn = Rotation.from_euler("x", roll).as_matrix()
        point = self.home + [reach, side, lift] + turn @ self.handle_local
        point[2] -= interpolate(0.0, 0.005, self.data.time - 0.32, 0.45)
        self.hand.drive(point, self.squeeze * interpolate(0.62, 1.0, self.data.time, 0.24), turn)
        if s in (1, 2, 3) and (s != 1 or t >= 0.70):
            if s < 3:
                # A pancake that slides towards the lip needs more blade beneath it.
                local = self.tool.xmat.reshape(3, 3).T @ (self.cakes[0].xpos - self.tool.xpos)
                correction = np.array(
                    [5.0 * max(0.0, local[0] - 0.040), 1.2 * max(0.0, local[1] + 0.018)]
                )
                gain = min(1.0, self.model.opt.timestep / 0.070)
                self.scoop_trim += gain * (np.clip(correction, 0.0, 0.065) - self.scoop_trim)
            self.data.ctrl[self.hand.act[:2]] += self.scoop_trim

    def calibrate(self):
        blade = Rotation.from_matrix(self.tool.xmat.reshape(3, 3))
        mount = self.data.body(self.hand.prefix + "mount").xmat.reshape(3, 3)
        self.anchor_in_tool = blade.inv().apply(self.hand.reference() - self.tool.xpos)
        self.wrist_in_tool = blade.inv() * Rotation.from_matrix(mount @ self.hand.basis.T)

    def aim_spatula(self, point, angles):
        # A finite wrist drive commands the grasp measured before each approach.
        turn = Rotation.from_euler("xyz", angles, degrees=True)
        self.hand.drive(
            point + turn.apply(self.anchor_in_tool),
            self.squeeze,
            (turn * self.wrist_in_tool).as_matrix(),
        )

    def command(self):
        if self.active == 0:
            self.command_first()
            return
        n, t = self.active, self.age
        phase = self.stage % 5
        flat = np.array([0.0, 2.0, 0.0])
        start = self.starts[n] + [-0.145, 0.0, 0.001 - 0.0075]
        scoop = start + [self.insertion + 0.145 - 0.202, 0.0, 0.0]
        if phase == 0:
            high = start + [0.0, 0.0, 0.090]
            if t < 0.78:
                point = jerk_limited(self.switch_point, high, t, 0.78)
            else:
                point = jerk_limited(high, start, t - 0.78, 0.72)
            angles = jerk_limited(self.switch_angles, flat, t, 0.80)
        elif phase == 1:
            point = interpolate(start, scoop, t, 0.80)
            angles = flat
        else:
            elapsed = self.data.time - self.entered[5 * n + 2]
            point = scoop + np.array([0.0, 0.0, interpolate(0.0, 0.098, elapsed, 0.49)])
            angles = flat
            if phase >= 3:
                after = self.data.time - self.entered[5 * n + 3]
                duration = 1.24 * self.turn_time
                point += np.array(
                    [
                        -jerk_limited(0.0, 0.080, after - 0.25 * self.turn_time, 0.34),
                        0.0,
                        jerk_limited(0.0, 0.022, after, duration),
                    ]
                )
                angles = jerk_limited(flat, np.array([90.0, 6.0, -3.0]), after, duration)
            if phase == 4:
                point += jerk_limited(np.zeros(3), np.array([-0.042, 0.0, -0.060]), t - 0.20, 0.85)
                angles = jerk_limited(angles, flat, t - 0.22, 0.98)
        self.aim_spatula(point, angles)

    def observe(self):
        dt = self.model.opt.timestep
        angle = np.abs(self.data.qpos[self.bend_qpos]).max(axis=1)
        self.peak_bend = np.maximum(self.peak_bend, angle)
        n = self.active
        phase = self.stage % 5
        held = self.hand.opposed({"grip", "shank"})
        loaded = self.tool_loaded(n)
        if self.stage >= 3:
            self.lost_grip = 0.0 if held else self.lost_grip + dt
            self.longest_gap = max(self.longest_gap, self.lost_grip)
            on_griddle = any(self.touches(part, "cooking_face") for part in self.blade)
            touching = self.hand.touches({"grip", "shank"})
            self.free_gap = self.free_gap + dt if not touching and not on_griddle else 0.0
            self.carry_gap = self.carry_gap + dt if loaded and not held and not on_griddle else 0.0
            self.max_free_gap = max(self.max_free_gap, self.free_gap)
            self.max_carry_gap = max(self.max_carry_gap, self.carry_gap)
        for i, cake in enumerate(self.cakes):
            self.peak[i] = max(self.peak[i], float(cake.xpos[2]))
            steady = (
                self.touches(self.faces[i][2], "cooking_face")
                and not self.tool_loaded(i)
                and cake.xmat[8] < -0.94
                and np.linalg.norm(cake.cvel[:3]) < 0.20
                and np.linalg.norm(cake.cvel[3:]) < 0.015
            )
            self.stable[i] = self.stable[i] + dt if steady else 0.0
        if held and loaded:
            self.gripped_s[n] += dt
            self.supported[n] = max(self.supported[n], float(self.cakes[n].xpos[2] - self.starts[n][2]))
        if phase == 0 and self.age >= (1.55 if n else 0.32) and held:
            self.calibrate()
            self.advance()
        elif phase == 1 and self.age >= 0.85 - 1.0e-8 and held and loaded:
            self.advance()
        elif (
            phase == 2
            and self.supported[n] > 0.025
            and loaded
            and held
            and not any(self.touches(f, "cooking_face") for f in self.faces[n])
        ):
            self.turn_started[n] = True
            self.advance()
        elif (
            phase == 3
            and self.age >= self.turn_time
            and not loaded
            and self.touches(self.faces[n][2], "cooking_face")
        ):
            self.landings[n] = float(self.data.time)
            self.advance()
        elif phase == 4 and n + 1 < len(self.cakes) and self.stable[n] > 0.40 and self.age > 1.52:
            self.calibrate()
            self.switch_point = self.tool.xpos.copy()
            self.switch_angles = Rotation.from_matrix(self.tool.xmat.reshape(3, 3)).as_euler(
                "xyz", degrees=True
            )
            self.active += 1
            self.advance()

    def measurements(self):
        rows = []
        for i, cake in enumerate(self.cakes):
            rows.append(
                {
                    "number": i + 1,
                    "max_rim_angle_deg": float(np.rad2deg(self.peak_bend[i])),
                    "max_rim_deflection_m": float((RADIUS - ROOT) * np.sin(self.peak_bend[i])),
                    "supported_lift_m": self.supported[i],
                    "peak_height_m": self.peak[i],
                    "face_normal_z": float(cake.xmat[8]),
                    "first_face_on_griddle": self.touches(self.faces[i][1], "cooking_face"),
                    "second_face_on_griddle": self.touches(self.faces[i][2], "cooking_face"),
                    "tool_loaded": self.tool_loaded(i),
                    "rest_s": self.stable[i],
                    "hand_supported_s": self.gripped_s[i],
                    "hand_started_turn": self.turn_started[i],
                    "landed_at_s": self.landings[i],
                    "landing_offset_m": float(np.linalg.norm(cake.xpos[:2] - self.starts[i][:2])),
                }
            )
        turned = sum(
            r["second_face_on_griddle"] and r["rest_s"] > 0.4 and r["hand_started_turn"] for r in rows
        )
        values = {
            f"pancake_{i}_{key}": value
            for i, row in enumerate(rows, 1)
            for key, value in row.items()
            if key != "number"
        }
        return {
            **self.report(),
            **rows[0],
            **values,
            "pancakes_turned": turned,
            "hinge_stiffness_nm_rad": self.stiffness,
            "hand_on_handle": self.hand.opposed({"grip", "shank"}),
            "max_grip_gap_s": self.longest_gap,
            "max_airborne_no_hand_s": self.max_free_gap,
            "max_loaded_unopposed_s": self.max_carry_gap,
            "success": bool(
                turned == len(rows)
                and self.hand.opposed({"grip", "shank"})
                and self.max_free_gap < 0.06
                and self.max_carry_gap < 0.08
                and all(r["hand_supported_s"] > 0.10 and r["landing_offset_m"] < 0.14 for r in rows)
            ),
        }


def build(cfg):
    textures = {"counter": ((0, 1), wood_texture), "backsplash": ((0, 2), ceramic_tiles)}
    world = PancakeTurn(cfg)
    setup = fixture_setup(cfg, world, textures=textures)
    register, snapshot = setup.register, setup.snapshot
    stage = CartesianWrist(world.data.body(world.hand.prefix + "mount"))
    surfaces = [PancakeSurface(i) for i in range(len(world.cakes))]

    def add(frontend):
        register(frontend)
        stage.register(frontend)
        for surface, cake, indices in zip(surfaces, world.cakes, world.bend_qpos):
            surface.register(frontend, cake, world.data.qpos[indices])
        if hasattr(frontend, "fallback_camera"):
            frontend.fallback_camera = {**cfg["render"]["camera"], "name": "source"}

    def update(frontend, t):
        snapshot(frontend, t)
        stage.update(frontend)
        for surface, cake, indices in zip(surfaces, world.cakes, world.bend_qpos):
            surface.update(frontend, cake, world.data.qpos[indices])
        if t > 0.0 and hasattr(frontend, "fallback_camera"):
            # Track the three work areas. The virtual dolly eases into each
            # close-up during the approach and holds still through the flip.
            camera = cfg["render"]["camera"]
            offset = np.array([0., sum(
                jerk_limited(0., .165, t - start, 2.05) for start in (2.55, 7.05)
            ), 0.])
            eye = np.asarray(camera["position"]) + offset
            target = np.asarray(camera["look_target"]) + offset
            pullback = jerk_limited(0., 1., t - 11., 1.75)
            eye += pullback * np.array([.31, -.32, .41])
            target -= pullback * np.array([.025, .18, .025])
            back = eye - target
            back /= np.linalg.norm(back)
            right = np.cross([0., 0., 1.], back)
            right /= np.linalg.norm(right)
            up = np.cross(back, right)
            q = Rotation.from_matrix(np.column_stack((right, up, back))).as_quat()
            frontend.update_camera_pose("source", eye, q)

    setup.register, setup.snapshot = add, update
    return setup
