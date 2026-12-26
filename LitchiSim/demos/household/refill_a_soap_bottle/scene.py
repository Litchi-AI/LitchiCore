"""Meter soap with a real piston stroke and catch a continuous stream in a hand-positioned bottle."""

from math import cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.mujoco_contacts import ContactSequence, bounded
from litchisim.engine.robot.dexterous_hand import DexterousHand
from litchisim.engine.mujoco_fixture import fixture_setup, fixture_spec
from demos.food.meat_cutting.materials import wood_texture
from demos.food.flip_a_pancake.kitchen import ceramic_tiles
from litchisim.engine.backend.custom.hydraulics import tube_resistance
from .jet import SoapJet, add_flow_to_setup
from .packaging import label_texture, pump_finish


def glass_tint():
    return np.full((4, 4, 4), [201, 224, 213, 49], dtype=np.uint8)


def dispenser_glass(spec):
    # The liquid level of the primed reservoir is accurate to one millimetre
    # over this two-stroke episode. A thin glass wall keeps the fill visible.
    profile = [
        [0.040, 0.004],
        [0.040, 0.132],
        [0.037, 0.144],
        [0.022, 0.152],
        [0.017, 0.158],
        [0.015, 0.158],
        [0.015, 0.151],
        [0.035, 0.140],
        [0.038, 0.132],
        [0.038, 0.006],
        [0.040, 0.004],
    ]
    skin = trimesh.creation.revolve(profile, sections=48)
    mesh = spec.add_mesh(
        name="dispenser_wall", uservert=skin.vertices.ravel(), userface=skin.faces.ravel()
    )
    spec.body("donor").add_geom(
        name="donor_glass",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh.name,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    # Two other dispensers are on the far side of the refill counter in the reference.
    for i, (x, y) in enumerate(((-0.172, 0.196), (0.173, 0.226))):
        spare = spec.worldbody.add_body(name=f"spare_dispenser_{i}", pos=[x, y, 0.0])
        geometry = dict(contype=0, conaffinity=0, mass=0.0)
        spare.add_geom(
            name=f"spare_glass_{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, **geometry
        )
        spare.add_geom(
            name=f"spare_fill_{i}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.034],
            size=[0.0377, 0.028, 0.0],
            rgba=[0.57, 0.36, 0.18, 1.0] if i else [0.40, 0.23, 0.15, 1.0],
            **geometry,
        )
        spare.add_geom(
            name=f"spare_cap_{i}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.163],
            size=[0.019, 0.006, 0.0],
            rgba=[0.70, 0.72, 0.69, 1.0],
            **geometry,
        )


def bottle(spec):
    body = spec.body("receiver")
    profile = [
        [0.0265, 0.003],
        [0.0265, 0.075],
        [0.014, 0.091],
        [0.014, 0.102],
        [0.0118, 0.102],
        [0.0118, 0.091],
        [0.0245, 0.074],
        [0.0245, 0.003],
        [0.0265, 0.003],
    ]
    skin = trimesh.creation.revolve(profile, sections=48)
    mesh = spec.add_mesh(
        name="bottle_glass", uservert=skin.vertices.ravel(), userface=skin.faces.ravel()
    )
    body.add_geom(
        name="glass",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh.name,
        contype=0,
        conaffinity=0,
        mass=0.0,
        rgba=[0.58, 0.76, 0.72, 1.0],
    )
    # Discrete collision panels enclose the bore. The collar has an open center.
    walls = []
    for i in range(20):
        a = i * 2 * pi / 20
        for j, (radius, z, height) in enumerate(
            ((0.0256, 0.039, 0.036), (0.021, 0.082, 0.008), (0.0129, 0.096, 0.006))
        ):
            name = f"glass_{j}_{i}"
            body.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[radius * cos(a), radius * sin(a), z],
                euler=[0.0, 0.0, a],
                size=[0.0013, radius * np.tan(pi / 20) + 0.00035, height],
                mass=0.0,
                rgba=[0.0, 0.0, 0.0, 0.0],
            )
            walls.append(name)
    return set(walls)


class Refill(ContactSequence):
    def __init__(self, cfg):
        spec = fixture_spec(Path(__file__).with_name("fixture.xml"), cfg)
        self.substeps = max(1, int(np.ceil(spec.option.timestep / 0.001)))
        spec.option.timestep /= self.substeps
        self.stroke = bounded(cfg["pump"]["stroke_m"], "stroke_m", 0.0, 0.035)
        self.offset = bounded(cfg["pump"]["receiver_offset_m"], "receiver_offset_m", -0.006, 0.065)
        spec.body("receiver").pos[0] += self.offset
        self.guide_center = np.array(spec.body("receiver").pos, copy=True) + [0.0, 0.0, 0.039]
        dispenser_glass(spec)
        pump_finish(spec)
        self.walls = bottle(spec)
        self.rho = 1020.0
        self.area = 8.5e-5
        self.resistance = tube_resistance(0.28, 0.065, 0.0022)
        self.jet = SoapJet()
        self.press_home = np.array([-0.072, -0.007, 0.263])
        self.guide_home = self.guide_center + [0.095, 0.0, 0.003]
        self.press = DexterousHand(
            spec,
            "right",
            self.press_home,
            basis=Rotation.from_euler("y", -32.0, degrees=True).as_matrix(),
            pointing=True,
        )
        self.guide = DexterousHand(
            spec,
            "left",
            self.guide_home,
            basis=Rotation.from_euler("y", 78.0, degrees=True).as_matrix(),
            opening=0.080,
            closing=0.039,
            wrap=True,
        )
        self.pad = self.press.surface_offset([0.0, 0.0, -1.0], 0.55, "index_finger_tip")
        self.lift = 0.048
        super().__init__(spec)
        self.press.bind(self, 0.55)
        self.guide.bind(self, 0.0)
        self.receiver = self.data.body("receiver")
        self.piston = self.data.joint("piston_travel")
        self.dof = self.model.joint("piston_travel").dofadr[0]
        self.liquid = 0.000180
        self.chamber = self.area * 0.0155
        self.initial = self.liquid + self.chamber

        from .gpu import PumpBatch

        self.gpu = PumpBatch(self, cfg)
        self.visible = self.gpu.state[:1].numpy()[0]

    def step(self):
        self.gpu.step()

    def measurements(self):
        values = self.metrics(self.visible, self.receiver.xpos[0], self.receiver.xmat[8],
                              self.jet.collected, self.jet.spilled, self.jet.volumes.sum())
        return {**self.report(), **values}

    def metrics(self, r, x, upright, collected, spilled, airborne):
        emitted = float(r["emitted"])
        strokes = int(r["strokes"])
        held, settled = float(r["guide_hold_s"]), float(r["settled"])
        return {
            "strokes": strokes,
            "receiver_left_counter": bool(r["left_counter"]),
            "guided_by_hand": bool(r["guided"]),
            "receiver_x_m": float(x),
            "guide_hold_s": held,
            "peak_lift_m": float(r["peak_lift"]),
            "upright": float(upright),
            "peak_stroke_m": float(r["peak"]),
            "emitted_ml": emitted * 1e6,
            "retained_ml": float(collected) * 1e6,
            "uncollected_ml": (emitted - collected) * 1e6,
            "spilled_ml": float(spilled) * 1e6,
            "airborne_ml": float(airborne) * 1e6,
            "settled_s": settled,
            "balance_error_ml": abs(
                self.initial - r["liquid"] - r["chamber"] - collected - spilled - airborne
            ) * 1e6,
            "success": bool(
                strokes == 2
                and not r["left_counter"]
                and held > 0.65
                and upright > 0.96
                and settled > 0.45
                and collected >= 0.85 * emitted
                and emitted > 1.4e-6
            ),
        }


def build(cfg):
    world = Refill(cfg)
    textures = {
        name: ((0, 2), glass_tint)
        for name in ("glass", "spare_glass_0", "spare_glass_1")
    }
    textures.update(counter=((0, 1), wood_texture), backsplash=((0, 2), ceramic_tiles))
    textures["front_label"] = ((0, 2), label_texture)
    setup = fixture_setup(cfg, world, substeps=world.substeps, textures=textures,
                          observe=world.gpu.observe, validate=world.gpu.validate)
    return add_flow_to_setup(setup, world)
