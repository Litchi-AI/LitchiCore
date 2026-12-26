"""Wind a free car through its real rear wheels, then let the spring drive it away."""

from pathlib import Path

import mujoco
import numpy as np

from demos.food.meat_cutting.materials import wood_texture
from litchisim.engine.backend.mujoco_contacts import (
    ContactSequence,
    bounded,
    jerk_limited,
)
from litchisim.engine.mujoco_fixture import fixture_setup, fixture_spec
from litchisim.engine.robot.panda_hand import PandaHand


class PullbackCar(ContactSequence):
    def __init__(self, cfg):
        spec = fixture_spec(Path(__file__).with_name("fixture.xml"), cfg)
        settings = cfg["car"]
        self.stroke = bounded(settings["pull_m"], "pull_m", 0, 0.23)
        self.stiffness = bounded(settings["spring_nm_rad"], "spring_nm_rad", 0, 0.002)
        spec.body("car").pos[1] += bounded(
            settings["start_offset_m"], "start_offset_m", -0.025, 0.025
        )
        for axle in ("front", "rear"):
            for side, sign in (("left", 1), ("right", -1)):
                wheel = spec.body(axle)
                wheel.add_geom(
                    name=f"{axle}_{side}_hub",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    size=[0.011, 0.001, 0],
                    euler=[np.pi / 2, 0, 0],
                    rgba=[0.89, 0.83, 0.67, 1],
                    mass=0,
                    contype=0,
                    conaffinity=0,
                    pos=[0, sign * 0.039, 0],
                )
                for i in range(3):
                    theta = i * np.pi / 3
                    wheel.add_geom(
                        name=f"{axle}_{side}_spoke_{i}",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        mass=0,
                        contype=0,
                        conaffinity=0,
                        pos=[0, sign * 0.040, 0],
                        size=[0.009, 0.0007, 0.0009],
                        euler=[0, theta, 0],
                        rgba=[0.40, 0.38, 0.31, 1],
                    )
        self.home = np.array([0.047, 0.0, 0.149])
        self.hand = PandaHand(
            spec, "right", self.home, base=[-.33, .432, 0.], yaw=-40., adapter=90.,
            opening=0.087, closing=0.018, wrap=True,
        )
        super().__init__(spec)
        self.hand.bind(self)
        self.car = self.data.body("car")
        self.rear = self.data.joint("rear_axle")
        self.dof = self.model.jnt_dofadr[self.model.joint("rear_axle").id]
        self.grip_parts = {"bodywork", "cabin", "sill"}
        self.contact_parts = self.grip_parts | {
            "front_left",
            "front_right",
            "rear_left",
            "rear_right",
        }
        self.start = self.car.xpos.copy()
        self.grip = self.start + [-0.008, 0.0, 0.034]
        self.peak_wind = 0.0
        self.wind = self.peak_energy = self.release_energy = 0.0
        self.release_point = None
        self.back_m = self.free_m = self.clear_s = self.drive_s = 0.0
        self.last_angle = self.rear.qpos[0]
        self.ground_s = self.winding_hand_s = 0.0

    def command(self):
        # A changeover train winds one radian per reverse wheel radian and
        # unwinds 0.48 radian per forward wheel radian. Torque = dE/d(angle).
        gear = 1.0 if self.rear.qvel[0] < 0 else 0.48
        self.data.qfrc_applied[self.dof] = self.stiffness * self.wind * gear
        t = self.age
        if self.stage == 0:
            pos = jerk_limited(self.home, self.grip, t, 0.78)
            close = jerk_limited(0.0, 0.85, t - 0.76, 0.40)
        elif self.stage == 1:
            pos = self.grip - [jerk_limited(0.0, self.stroke, t, 1.18), 0.0, 0.0]
            close = 0.85
        else:
            pos = self.end + jerk_limited(
                np.zeros(3), np.array([-0.01, 0.015, 0.12]), t - 0.08, 0.55
            )
            close = jerk_limited(0.85, 0.0, t, 0.26)
        self.hand.drive(pos, close)

    def observe(self):
        angle = self.rear.qpos[0]
        delta = angle - self.last_angle
        self.wind = max(0.0, self.wind - delta * (1.0 if delta < 0 else 0.48))
        self.last_angle = angle
        self.peak_wind = max(self.peak_wind, self.wind)
        energy = 0.5 * self.stiffness * self.wind**2
        self.peak_energy = max(self.peak_energy, energy)
        dt = self.model.opt.timestep
        wheels = all(
            self.touches(name, "oak")
            for name in ("rear_left", "rear_right", "front_left", "front_right")
        )
        held = self.hand.opposed(self.grip_parts)
        if self.stage == 0 and self.age > 1.18 and held:
            self.advance()
        elif self.stage == 1:
            self.back_m = max(self.back_m, self.start[0] - self.car.xpos[0])
            self.winding_hand_s += dt * held
            self.ground_s += dt * wheels
            if self.age > 1.55 and self.back_m >= max(0.0, self.stroke - 0.025):
                self.end = self.grip - [self.stroke, 0.0, 0.0]
                self.advance()
        elif self.stage == 2:
            any_hand = self.hand.touches(self.contact_parts)
            self.clear_s = 0.0 if any_hand else self.clear_s + dt
            if any_hand:
                self.release_point = None
                self.free_m = self.drive_s = self.release_energy = 0.0
            else:
                if self.release_point is None:
                    self.release_point = self.car.xpos.copy()
                    self.release_energy = energy
                self.free_m = self.car.xpos[0] - self.release_point[0]
                self.drive_s += dt * (wheels and self.rear.qvel[0] > 0.6)

    def measurements(self):
        return {
            **self.report(),
            **self.hand.arm_metrics(),
            "pull_m": self.back_m,
            "wheel_winding_turns": self.peak_wind / (2 * np.pi),
            "peak_spring_J": self.peak_energy,
            "release_spring_J": self.release_energy,
            "hands_off_travel_m": self.free_m,
            "hands_off_s": self.clear_s,
            "grounded_pull_s": self.ground_s,
            "gripped_pull_s": self.winding_hand_s,
            "free_rolling_s": self.drive_s,
            "success": bool(
                self.stage == 2
                and self.back_m > 0.10
                and self.release_energy > 0.002
                and self.free_m > 0.18
                and self.clear_s > 0.8
                and self.drive_s > 0.30
                and self.ground_s > 0.8
                and self.winding_hand_s > 0.65
            ),
        }


def build(cfg):
    world = PullbackCar(cfg)
    return fixture_setup(cfg, world, textures={"oak": ((0, 1), wood_texture)})
