"""Depress a mesh plunger through brewed coffee and let the grounds support it."""

from pathlib import Path

import mujoco
import numpy as np
import trimesh
from litchisim.engine.backend.custom.hydraulics import tube_resistance
from litchisim.engine.backend.mujoco_contacts import ContactSequence, bounded
from litchisim.engine.frontend import HeadlessFrontend
from litchisim.engine.mujoco_fixture import fixture_setup, fixture_spec
from litchisim.engine.robot.panda_hand import PandaHand
from scipy.spatial.transform import Rotation

from demos.food.meat_cutting.materials import wood_texture
from demos.household.refill_a_soap_bottle.scene import glass_tint

from . import scale_marks
from .appearance import RetainedGrounds, add_filter_and_brew, glass, strainer_weave
from .composition import PressCamera, add_cup, slate, walnut

AREA = np.pi * 0.0377**2
GUIDE = 0.10
DRY_TRAVEL = 0.014


def clear_glass():
    image = glass_tint()
    image[:, :, 3] = 12
    return image


def add_carafe(spec):
    pot = spec.body("pot")
    profile = np.array(
        [
            [0.0383, 0.0076],
            [0.0386, 0.0071],
            [0.04065, 0.0071],
            [0.04105, 0.00745],
            [0.0411, 0.008],
            [0.0411, 0.010],
            [0.0411, 0.1308],
            [0.04108, 0.13255],
            [0.0408, 0.133],
            [0.03865, 0.133],
            [0.03832, 0.1326],
            [0.0383, 0.1308],
            [0.0383, 0.009],
            [0.0383, 0.0076],
        ]
    )
    shell = trimesh.creation.revolve(profile, sections=72)
    # The spout is pulled from both walls of the open rim opposite the handle.
    x, y, z = shell.vertices.T.copy()
    around = np.arctan2(y, -x)
    lip = np.exp(-0.5 * (around / 0.21) ** 2) * np.clip((z - 0.116) / 0.017, 0, 1) ** 2
    shell.vertices[:, 0] -= 0.0082 * lip
    shell.vertices[:, 2] += 0.0017 * lip
    spec.add_mesh(
        name="glass_shell",
        uservert=shell.vertices.ravel(),
        userface=shell.faces.ravel(),
    )
    pot.add_geom(
        name="glass",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="glass_shell",
        mass=0.11,
        rgba=[0.7, 0.8, 0.76, 1],
        contype=0,
        conaffinity=0,
    )
    for i, axis in enumerate(np.linspace(0, 2 * np.pi, 24, endpoint=False)):
        p = np.array([np.cos(axis), np.sin(axis)])
        rot = Rotation.from_euler("z", axis).as_quat(scalar_first=True)
        pot.add_geom(
            name=f"wall_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            quat=rot,
            pos=[*(0.0397 * p), 0.070],
            size=[0.0014, 0.0052, 0.062],
            mass=0,
            rgba=[0, 0, 0, 0],
        )
    # Steel cage bands and two handle lugs grip the glass, as on a real coffee press.
    for label, z in (("rim_band", 0.122), ("base_band", 0.018)):
        band = trimesh.creation.revolve(
            np.array(
                [
                    [0.0410, z - 0.0022],
                    [0.0421, z - 0.0022],
                    [0.0421, z + 0.0022],
                    [0.0410, z + 0.0022],
                    [0.0410, z - 0.0022],
                ]
            ),
            sections=72,
        )
        spec.add_mesh(
            name=label, uservert=band.vertices.ravel(), userface=band.faces.ravel()
        )
        pot.add_geom(
            name=label,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=label,
            mass=0.008,
            rgba=[0.40, 0.43, 0.41, 1],
            contype=0,
            conaffinity=0,
        )
    for i, a in enumerate((-0.60, 1.45, 2.95)):
        xy = 0.0414 * np.array([np.cos(a), np.sin(a)])
        pot.add_geom(
            name=f"strap_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[*xy, 0.070],
            size=[0.0006, 0.0014, 0.052],
            quat=Rotation.from_euler("z", a).as_quat(scalar_first=True),
            mass=0.004,
            rgba=[0.46, 0.49, 0.47, 1],
        )
    for i in range(4):
        pot.add_geom(
            name=f"pad_{i}",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=[0.026 * (-1) ** i, 0.026 * (-1) ** (i // 2), 0.0028],
            size=[0.003, 0.0, 0.0],
            mass=0.001,
            friction=[1.1, 0.002, 0.00004],
            rgba=[0.12, 0.1, 0.086, 1],
        )
    from .side_handle import mount

    mount(spec, pot)


class CoffeePress(ContactSequence):
    def __init__(self, cfg):
        spec = fixture_spec(Path(__file__).with_name("fixture.xml"), cfg)
        add_carafe(spec)
        add_filter_and_brew(spec)
        add_cup(spec)
        pars = cfg["press"]
        self.press_time = bounded(
            pars.get("stroke_time_s", 2.4), "stroke_time_s", 1.6, 6.0
        )
        self.closure = bounded(pars.get("grip", 0.89), "grip", 0.0, 1.0)
        self.max_tilt = bounded(pars.get("pour_rad", 0.779), "pour_rad", 0.0, 0.86)
        self.stroke = bounded(pars["stroke_m"], "stroke_m", 0.0, 0.109)
        viscosity = bounded(pars["viscosity_Pa_s"], "viscosity_Pa_s", 0.0006, 0.0024)
        self.resistance = tube_resistance(viscosity, 0.00036, 0.000074) / 7400.0
        self.home = np.array([-0.102, -0.038, 0.349])
        self.presser = PandaHand(
            spec,
            "left",
            self.home,
            base=[-0.49, 0.32, 0.0],
            yaw=-46,
            adapter=10,
            opening=0.059,
            closing=0.005,
            basis=Rotation.from_euler("ZY", [180, 32], degrees=True).as_matrix(),
        )
        # Approach with four fingers through the opening and the thumb outside.
        self.server_home = np.array([0.095, -0.092, 0.098])
        self.center = np.array([0.096, 0.008, 0.059])
        self.server = PandaHand(
            spec,
            "right",
            self.server_home,
            base=[0.6, -0.17, 0.0],
            yaw=146.575,
            adapter=-135,
            opening=0.033,
            closing=-0.012,
            wrap=True,
            basis=Rotation.from_euler("zy", [12.0, 0.0], degrees=True).as_matrix()
            @ np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]),
        )
        self.torque_arms = (self.presser, self.server)
        super().__init__(spec)
        self.presser.bind(self)
        self.server.bind(self)
        self.joint = self.data.joint("piston")
        self.pot = self.data.body("pot")
        self.knob = self.data.geom("knob")
        self.dof = self.model.joint("piston").dofadr[0]
        self.pick = self.knob.xpos.copy() + [0.0, 0.003, 0.006]
        self.start = self.home.copy()
        self.parts = {"knob"}
        self.peak = self.work = self.max_depth = self.final_rest = self.opposed_s = (
            self.loaded
        ) = self.bed_peak = 0.0
        self.pot0 = self.pot.xpos.copy()
        self.pre_grasp_drift = 0.0

        from .gpu import PressBatch

        self.gpu = PressBatch(self, cfg, AREA, GUIDE, DRY_TRAVEL)

    def step(self):
        self.gpu.step()

    def measurements(self):
        q = float(self.joint.qpos[0])
        shift = float(np.linalg.norm((self.pot.xpos - self.pot0)[:2]))
        return {
            **self.report(),
            **{k: v for h in self.torque_arms for k, v in h.arm_metrics().items()},
            **self.metrics(self.stage, q, shift, vars(self), self.flow),
        }

    @staticmethod
    def metrics(stage, q, shift, r, flow):
        return {
            "stage": stage,
            "landing_x_min_m": float(flow["min_x"]),
            "landing_x_max_m": float(flow["max_x"]),
            "served_ml": float(flow["received"]),
            "missed_ml": float(flow["missed"]),
            "removed_ml": float(flow["removed"]),
            "peak_flow_ml_s": float(flow["peak_flux"]),
            "in_flight_ml": float(flow["removed"] - flow["received"] - flow["missed"]),
            "max_tilt_rad": float(r["peak_angle"]),
            "opposed_handle_s": float(r["pushing"]),
            "held_clear_s": float(r["clear"]),
            "base_lift_m": float(r["lift"]),
            "set_down_s": float(r["rest"]),
            "unheld_clear_s": float(r["loose"]),
            "opposed_knob_s": float(r["opposed_s"]),
            "loaded_filtering_s": float(r["loaded"]),
            "screen_travel_m": float(r["max_depth"]),
            "net_filtered_ml": AREA * max(0.0, q - DRY_TRAVEL) * 1e6,
            "pre_grasp_drift_m": float(r["pre_grasp_drift"]),
            "peak_filter_drop_Pa": float(r["peak"]),
            "filtration_work_J": float(r["work"]),
            "grounds_peak_N": float(r["bed_peak"]),
            "released_on_bed_s": float(r["final_rest"]),
            "carafe_shift_m": shift,
            "success": bool(
                stage == 2
                and float(r["opposed_s"]) > 0.06
                and float(r["loaded"]) > 0.65
                and float(r["work"]) > 0.012
                and q > 0.092
                and float(r["bed_peak"]) > 0.10
                and float(r["final_rest"]) > 0.38
                and shift < 0.008
                and r["pushing"] > 2.0
                and r["clear"] > 1.0
                and r["loose"] < 0.10
                and r["lift"] > 0.04
                and r["rest"] > 0.32
                and 30.0 < flow["received"] < 104.0
                and flow["missed"] < 0.5
            ),
        }


def build(cfg):
    world = CoffeePress(cfg)
    steel = {"metallic": 0.64, "roughness": 0.29}
    finishes = dict.fromkeys(
        (
            "screen",
            "shaft",
            "rim_band",
            "base_band",
            "strap_0",
            "strap_1",
            "strap_2",
            "screen_rim",
            "filter_spring",
            "cross_plate",
            "filter_hub",
            "guide_eye",
            "lug_0",
            "lug_1",
            "pin_0",
            "pin_1",
        ),
        steel,
    )
    finishes.update(
        glass=glass(1.49, (0.995, 0.999, 1.0), 0.0, 0.018),
        coffee=glass(1.334, (0.91, 0.70, 0.42), 1.0, 0.013),
        screen_rim={"metallic": 0.32, "roughness": 0.34},
        filter_hub={"metallic": 0.38, "roughness": 0.32},
        cross_plate={"metallic": 0.38, "roughness": 0.32},
        base_band={"metallic": 0.45, "roughness": 0.48},
        cup={"roughness": 0.28, "clearcoat": 0.28},
        saucer={"roughness": 0.30, "clearcoat": 0.20},
        knob={"roughness": 0.31, "clearcoat": 0.25},
        lid={"roughness": 0.38},
        walnut_handle={"roughness": 0.30, "clearcoat": 0.25},
    )
    setup = fixture_setup(
        cfg,
        world,
        materials=finishes,
        observe=world.gpu.observe,
        validate=world.gpu.validate,
        smooth=(
            "walnut_handle",
            "glass",
            "screen_rim",
            "filter_spring",
            "knob",
            "guide_eye",
            "cup",
            "saucer",
        ),
        textures={
            "glass": ((0, 2), clear_glass),
            "table": ((0, 1), walnut),
            "screen": ((0, 1), strainer_weave),
            "knob": ((0, 2), wood_texture),
            "walnut_handle": ((0, 2), wood_texture),
            "lid": ((0, 1), wood_texture),
            "backsplash": ((0, 2), slate),
        },
    )
    from .serving import draw

    grounds = RetainedGrounds()
    camera_cfg = cfg["render"].get("camera")
    camera = PressCamera(camera_cfg) if camera_cfg else None
    detail_cfg = cfg["render"].get("detail_camera")
    detail = PressCamera({**(camera_cfg or {}), **detail_cfg}) if detail_cfg else None
    register, snapshot = setup.register, setup.snapshot

    def register_scene(frontend):
        register(frontend)
        if isinstance(frontend, HeadlessFrontend):
            return
        world.gpu.observe()
        draw(frontend, world, initial=True)
        grounds.register(frontend)
        scale_marks.register(frontend)
        if camera is not None:
            camera.register(frontend)
        if detail is not None:
            detail.register(frontend)

    def snapshot_scene(frontend, time):
        snapshot(frontend, time)
        if isinstance(frontend, HeadlessFrontend):
            return
        draw(frontend, world)
        grounds.snapshot(frontend, world)
        frontend.update_pose(
            "graduations",
            world.pot.xpos.copy(),
            Rotation.from_matrix(world.pot.xmat.reshape(3, 3)).as_quat(),
        )
        if camera is not None:
            from litchisim.render.scene_camera import look_rotation

            if time < 0.94 or 3.31 <= time < 3.99 or time >= 11.92:
                eye, aim = [0.18, 1.677, 0.752], [0.025, 0.046, 0.345]
            elif time < 3.31:
                eye, aim = [-0.418, 0.386, 0.243], [0.016, 0.0, 0.179]
            elif time < 5.51 or 9.76 <= time < 11.92:
                eye, aim = [0.27, 0.414, 0.243], [0.065, -0.017, 0.104]
            elif time < 6.93 or time > 8.53:
                eye, aim = [0.243, 0.856, 0.349], [0.065, -0.059, 0.172]
            else:
                eye, aim = [-0.138, 0.546, 0.247], [0.002, -0.018, 0.124]
            if hasattr(frontend, "update_camera_pose"):
                frontend.update_camera_pose(
                    camera.name, np.array(eye), look_rotation(eye, aim, camera.up)
                )
        if detail is not None:
            detail.update(frontend, 0.0)

    setup.register, setup.snapshot = register_scene, snapshot_scene
    return setup
