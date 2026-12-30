"""Pinch the lever open, let the water run, then reseat the cartridge and release."""

from pathlib import Path

import numpy as np

from litchisim.engine.backend.custom.hydraulics import tube_resistance
from litchisim.engine.backend.mujoco_contacts import (
    ContactSequence,
    bounded,
)
from litchisim.engine.mujoco_fixture import fixture_setup, fixture_spec
from litchisim.engine.robot.dexterous_hand import DexterousHand

from .basin import install
from .outlet import FreeJet
from .gpu import FaucetBatch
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
        self.jet = FreeJet(0.0072)
        self.resistance = tube_resistance(0.001, 0.31, 0.0038)
        self.gpu = FaucetBatch(self, cfg)

    def step(self):
        self.gpu.step()

    def reset(self, mask=None):
        self.gpu.reset(mask)

    @staticmethod
    def metrics(stage, d, angle, airborne):
        residual = abs(d["emitted"] - d["drained"] - airborne)
        return {
            "peak_angle_deg": float(np.degrees(float(d["max_angle"]))),
            "end_angle_deg": float(np.degrees(float(angle))),
            "peak_l_min": float(d["max_rate"] * 60000),
            "end_l_min": float(d["rate"] * 60000),
            "open_without_hand_s": float(d["open_free"]),
            "fully_off_after_release_s": float(d["shut_free"]),
            "opening_contact_impulse_Ns": float(d["open_impulse"]),
            "closing_contact_impulse_Ns": float(d["close_impulse"]),
            "issued_ml": float(d["emitted"] * 1e6),
            "reached_drain_ml": float(d["drained"] * 1e6),
            "in_flight_ml": float(airborne * 1e6),
            "balance_error_ml": float(residual * 1e6),
            "nozzle_thrust_N": float(d["thrust"]),
            "success": bool(
                stage == 7
                and d["open_free"] > 0.26
                and d["shut_free"] > 0.32
                and min(d["open_impulse"], d["close_impulse"]) > 0.01
                and d["drained"] > 0.00006
                and residual < 1e-10
            ),
        }

    def measurements(self):
        return {**self.report(), **self.metrics(
            self.stage, self.gpu.visible, self.joint.qpos[0], self.jet.volumes.sum())}


def build(cfg):
    w = Faucet(cfg)
    setup = fixture_setup(
        cfg, w, observe=w.gpu.observe, validate=w.gpu.validate,
        textures=w.textures, materials=w.materials, smooth=("spout", "enamel")
    )
    return show_water(setup, w)
