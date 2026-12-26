"""Pinch the lever open, let the water run, then reseat the cartridge and release."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.custom.hydraulics import tube_resistance
from litchisim.engine.backend.mujoco_contacts import (
    ContactSequence,
    bounded,
    jerk_limited,
)
from litchisim.engine.mujoco_fixture import fixture_setup, fixture_spec
from litchisim.engine.robot.dexterous_hand import DexterousHand

from .basin import DRAIN_Z, NOZZLE, install
from .outlet import FreeJet, liquid_orifice_flow
from .water import show_water


class Faucet(ContactSequence):
    pivot = np.array([-0.101, 0.100, 0.047])
    arm = np.array([-0.054, 0.0, 0.013])
    open_angle = 1.30
    parts = frozenset({"lever_arm", "paddle"})

    def __init__(self, cfg):
        spec = fixture_spec(Path(__file__).with_name("fixture.xml"), cfg)
        self.textures, self.materials = install(spec)
        self.fraction = bounded(
            cfg["faucet"]["closing_fraction"], "closing_fraction", 0.0, 1.0
        )
        self.pressure = bounded(
            cfg["faucet"]["supply_pressure_pa"], "supply_pressure_pa", 20000, 400000
        )
        self.origin = self.pivot + self.arm
        self.home = self.origin + [0, -0.025, 0.098]
        self.hand = DexterousHand(
            spec, "right", self.home, opening=0.042, closing=-0.004
        )
        super().__init__(spec)
        self.hand.bind(self)
        self.joint = self.data.joint("cartridge")
        self.start = self.home.copy()
        self.last_angle = self.regrasp_angle = 0.0
        self.jet = FreeJet(0.0072)
        self.resistance = tube_resistance(0.001, 0.31, 0.0038)
        self.drained = self.rate = self.max_rate = self.open_free = self.shut_free = 0.0
        self.open_impulse = self.close_impulse = self.max_angle = 0.0

    def next(self):
        self.start = self.hand.reference().copy()
        self.last_angle = float(self.joint.qpos[0])
        self.advance()

    def handle(self, a):
        rot = Rotation.from_euler("z", a).as_matrix()
        return self.pivot + rot @ self.arm, rot

    def command(self):
        s, t = self.stage, self.age
        a = 0.0
        c = 0.0
        if s == 0:
            p = jerk_limited(self.home, self.origin, t, 0.54)
        elif s == 1:
            p = self.origin
            c = jerk_limited(0.0, 0.89, t, 0.30)
        elif s == 2:
            a = jerk_limited(self.last_angle, self.open_angle, t, 0.72)
            p, _ = self.handle(a)
            c = 0.89
        elif s == 3:
            a = self.last_angle
            p = self.start + jerk_limited(
                np.zeros(3), np.array([0, -0.012, 0.065]), t - 0.25, 0.34
            )
            c = jerk_limited(0.89, 0.0, t, 0.24)
        elif s in (4, 5):
            a = self.regrasp_angle
            grip, _ = self.handle(a)
            p = jerk_limited(self.start, grip, t, 0.41) if s == 4 else grip
            c = 0.0 if s == 4 else jerk_limited(0.0, 0.89, t, 0.30)
        elif s == 6:
            a = jerk_limited(
                self.last_angle,
                self.regrasp_angle * (1.0 - self.fraction) - 0.020 * self.fraction,
                t,
                0.72,
            )
            p, _ = self.handle(a)
            c = 0.89
        else:
            a = self.last_angle
            p = self.start + jerk_limited(
                np.zeros(3), np.array([-0.045, -0.015, 0.088]), t - 0.23, 0.46
            )
            c = jerk_limited(0.89, 0.0, t, 0.22)
        self.hand.drive(p, c, Rotation.from_euler("z", a).as_matrix())

    def observe(self):
        s, t, dt = self.stage, self.age, self.model.opt.timestep
        q = float(self.joint.qpos[0])
        self.max_angle = max(self.max_angle, q)
        opening = float(np.clip((q - 0.045) / (1.30 - 0.045), 0, 1))
        self.rate = liquid_orifice_flow(
            self.pressure, 9.0e-6 * opening, 0.66, 998.0, self.resistance
        )
        self.max_rate = max(self.max_rate, self.rate)
        if self.rate > 0.0:
            v = self.rate / (np.pi * self.jet.outlet_radius**2)
        else:
            v = 0.0
        self.jet.emit(self.rate * dt, NOZZLE, np.array([0, 0, -v]))
        if len(self.jet.points):
            self.jet.fall(dt)
            landed = self.jet.points[:, 2] <= DRAIN_Z
            self.drained += float(self.jet.volumes[landed].sum())
            self.jet.retain(~landed)
        loaded = self.hand.opposed(self.parts)
        free = not self.hand.touches(self.parts | {"left_cap"})
        force = sum(
            f
            for pair, f in self.loads.items()
            if any(k in self.parts for k in pair)
            and any(k.startswith("r_") for k in pair)
        )
        if s == 2:
            self.open_impulse += force * dt
        if s == 6:
            self.close_impulse += force * dt
        if q > 1.0 and free and self.rate > 3e-5:
            self.open_free += dt
        if s == 7 and free and self.rate == 0 and not len(self.jet.points):
            self.shut_free += dt
        else:
            self.shut_free = 0.0
        if (
            s == 0
            and t > 0.58
            or s == 1
            and t > 0.33
            and loaded
            or s == 2
            and t > 0.74
            and q > 1.05
            and loaded
        ):
            self.next()
        elif s == 3 and t > 0.86 and free and self.open_free > 0.26:
            self.regrasp_angle = q
            self.next()
        elif (
            s == 4 and t > 0.43 or s == 5 and t > 0.33 and loaded or s == 6 and t > 0.78
        ):
            self.next()

    def measurements(self):
        airborne = float(self.jet.volumes.sum())
        residual = abs(self.jet.emitted - self.drained - airborne)
        return {
            **self.report(),
            "peak_angle_deg": float(np.degrees(self.max_angle)),
            "end_angle_deg": float(np.degrees(self.joint.qpos[0])),
            "peak_l_min": self.max_rate * 60000,
            "end_l_min": self.rate * 60000,
            "open_without_hand_s": self.open_free,
            "fully_off_after_release_s": self.shut_free,
            "opening_contact_impulse_Ns": self.open_impulse,
            "closing_contact_impulse_Ns": self.close_impulse,
            "issued_ml": self.jet.emitted * 1e6,
            "reached_drain_ml": self.drained * 1e6,
            "in_flight_ml": airborne * 1e6,
            "balance_error_ml": residual * 1e6,
            "success": bool(
                self.stage == 7
                and self.open_free > 0.26
                and self.shut_free > 0.32
                and min(self.open_impulse, self.close_impulse) > 0.01
                and self.drained > 0.00006
                and residual < 1e-10
            ),
        }


def build(cfg):
    w = Faucet(cfg)
    setup = fixture_setup(
        cfg, w, textures=w.textures, materials=w.materials, smooth=("spout", "enamel")
    )
    return show_water(setup, w)
