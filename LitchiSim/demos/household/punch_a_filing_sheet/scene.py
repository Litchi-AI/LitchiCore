"""Guide a sheet, press the lever and withdraw it after three real slugs separate."""

from math import atan2, cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.mujoco_contacts import ContactSequence, bounded
from litchisim.engine.robot.panda_hand import PandaHand
from litchisim.engine.mujoco_fixture import fixture_setup, fixture_spec
from demos.food.meat_cutting.materials import wood_texture
from demos.household.mopping.geometry import rounded_box

CENTERS = np.array([-0.108, 0.0, 0.108])
ROW, RADIUS, HALF = 0.094, 0.00325, 0.00024
BEND_Y = 0.034
PAPER = [0.89, 0.88, 0.78, 1.0]


def punched_mesh():
    pieces = []
    bounds = [-0.1397, -0.054, 0.054, 0.1397]
    for i, x in enumerate(CENTERS):
        left, right = bounds[i] - x, bounds[i + 1] - x
        bottom, top = BEND_Y - ROW, 0.108 - ROW
        angles = sorted(
            set(
                [v % (2 * pi) for v in np.linspace(0, 2 * pi, 32, endpoint=False)]
                + [atan2(y, u) % (2 * pi) for y in (bottom, top) for u in (left, right)]
            )
        )
        vertices, faces = [], []
        for a in angles:
            c, s = cos(a), sin(a)
            distance = min(
                (right if c > 0 else left) / c if abs(c) > 1e-9 else np.inf,
                (top if s > 0 else bottom) / s if abs(s) > 1e-9 else np.inf,
            )
            for z in (-HALF, HALF):
                for r in (RADIUS, distance):
                    vertices.append([x + r * c, ROW + r * s, z])
        for j in range(len(angles)):
            a, b = 4 * j, 4 * ((j + 1) % len(angles))
            for lo, hi in ((0, 1), (1, 3), (3, 2), (2, 0)):
                faces.extend([[a + lo, b + lo, b + hi], [a + lo, b + hi, a + hi]])
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        mesh.fix_normals()
        pieces.append(mesh)
    return trimesh.util.concatenate(pieces)


def paper_and_die(spec, offset):
    for owner, contact, color in (
        ("base", "tray", [0.18, 0.20, 0.20, 1.0]),
        ("handle", "press_panel", [0.73, 0.76, 0.73, 1.0]),
    ):
        shape = spec.geom(contact)
        shell = rounded_box(2 * np.asarray(shape.size), radius=0.006)
        mesh = spec.add_mesh(
            name=contact + "_finish",
            uservert=shell.vertices.ravel(),
            userface=shell.faces.ravel(),
        )
        spec.body(owner).add_geom(
            name=mesh.name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh.name,
            pos=shape.pos,
            rgba=color,
            mass=0.0,
            contype=0,
            conaffinity=0,
        )
    sheet = spec.body("sheet")
    sheet.pos[0] += offset
    mesh = punched_mesh()
    spec.add_mesh(
        name="paper_surface",
        uservert=mesh.vertices.ravel(),
        userface=mesh.faces.ravel(),
    )
    sheet.add_geom(
        name="paper_stock",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="paper_surface",
        mass=0.0,
        contype=0,
        conaffinity=0,
        rgba=PAPER,
    )
    parts = {"paper_tail"}

    def patch(name, x, y, dx, dy):
        sheet.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x, y, 0.0],
            size=[dx, dy, HALF],
            mass=0.0,
            contype=2,
            conaffinity=1,
            rgba=[0.0, 0.0, 0.0, 0.0],
        )
        parts.add(name)

    clearance = RADIUS + 0.0013
    patch(
        "sheet_main",
        0.0,
        (BEND_Y + ROW - clearance) / 2,
        0.1397,
        (ROW - clearance - BEND_Y) / 2,
    )
    patch(
        "sheet_edge",
        0.0,
        (0.108 + ROW + clearance) / 2,
        0.1397,
        (0.108 - ROW - clearance) / 2,
    )
    lo = -0.1397
    for i, hi in enumerate([*list(CENTERS - clearance), 0.1397]):
        patch(f"sheet_web_{i}", (lo + hi) / 2, ROW, (hi - lo) / 2, clearance)
        a = -0.149 if i == 0 else CENTERS[i - 1] + 0.0055
        b = 0.149 if i == 3 else CENTERS[i] - 0.0055
        spec.body("base").add_geom(
            name=f"die_web_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[(a + b) / 2, 0.016, 0.014],
            size=[(b - a) / 2, 0.0055, 0.0035],
            mass=0.012,
            priority=1,
            friction=[0.26, 0.0003, 0.00002],
            rgba=[0.23, 0.26, 0.26, 1.0],
        )
        if i < 3:
            lo = CENTERS[i] + clearance
    for i, x in enumerate(CENTERS):
        spec.body("ram").add_geom(
            name=f"punch_{i}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[x, 0.0, -0.009],
            size=[0.0031, 0.0165, 0.0],
            mass=0.011,
            rgba=[0.62, 0.65, 0.63, 1.0],
        )
        pos = np.asarray(sheet.pos) + [x, ROW, 0.0]
        body = spec.worldbody.add_body(name=f"chip_{i}", pos=pos)
        body.add_freejoint()
        body.add_geom(
            name=f"slug_{i}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[RADIUS, HALF, 0.0],
            mass=0.000016,
            contype=4,
            conaffinity=1,
            rgba=PAPER,
        )
        # This passive bond represents the uncut paper perimeter, never the hand.
        eq = spec.add_equality(
            name=f"paper_rim_{i}",
            type=mujoco.mjtEq.mjEQ_WELD,
            objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1="sheet",
            name2=body.name,
        )
        # Set anchor, relative pose and torque scale. Keep MuJoCo's trailing defaults.
        eq.data[:11] = [0.0, 0.0, 0.0, x, ROW, 0.0, 1.0, 0.0, 0.0, 0.0, RADIUS]
        eq.solimp = [0.97, 0.999, 0.0001, 0.5, 2.0]
        eq.solref = [0.002, 1.0]
    return parts


class FilingPunch(ContactSequence):
    def __init__(self, cfg):
        spec = fixture_spec(Path(__file__).with_name("fixture.xml"), cfg)
        self.substeps = max(1, int(np.ceil(spec.option.timestep / 0.001)))
        spec.option.timestep /= self.substeps
        self.depth = bounded(cfg["punch"]["press_depth_m"], "press_depth_m", 0.0, 0.060)
        offset = bounded(
            cfg["punch"]["feed_offset_m"], "feed_offset_m", -0.0015, 0.0015
        )
        self.parts = paper_and_die(spec, offset)
        self.feed_home = np.array([0.0, -0.235, 0.090])
        self.lever_home = np.array([0.074, -0.025, 0.151])
        self.feed = PandaHand(
            spec,
            "left",
            self.feed_home,
            base=[0.65, 0.0, 0.0],
            yaw=-186,
            adapter=-70,
            basis=(
                Rotation.from_euler("z", -90.0, degrees=True)
                * Rotation.from_euler("x", -48.0, degrees=True)
            ).as_matrix(),
            pointing=True,
        )
        self.press = PandaHand(
            spec,
            "right",
            self.lever_home,
            base=[-0.6, 0.2, 0.0],
            yaw=5,
            adapter=-110,
            basis=Rotation.from_euler("y", -37.0, degrees=True).as_matrix(),
            pointing=True,
        )
        self.feed_tip = self.feed.surface_offset(
            [0.0, 0.0, -1.0], 0.55, "index_finger_tip"
        )
        self.press_tip = self.press.surface_offset(
            [0.0, 0.0, -1.0], 0.55, "index_finger_tip"
        )
        self.torque_arms = (
            self.feed,
            self.press,
        )
        super().__init__(spec)
        self.feed.bind(self, 0.55)
        self.press.bind(self, 0.55)
        self.sheet = self.data.body("sheet")
        self.base = self.data.body("base")
        self.tail = self.data.body("tail")
        from .gpu import PunchBatch

        self.gpu = PunchBatch(self, cfg, CENTERS, ROW, HALF, BEND_Y)
        self.visible = self.gpu.state[:1].numpy()[0]

    def step(self):
        self.gpu.step()

    def measurements(self):
        return {
            **self.report(),
            **{k: v for h in self.torque_arms for k, v in h.arm_metrics().items()},
            **self.metrics(self.stage, self.visible),
        }

    @staticmethod
    def metrics(stage, r):
        return {
            "stage": stage,
            "sheet_left_desk": bool(r["off_table"]),
            "edge_clearance_m": float(r["edge_clearance"]),
            "feed_load_N": float(r["feed_load"]),
            "panel_load_N": float(r["panel_load"]),
            "sheet_y_m": float(r["relative"][1]),
            "sheet_x_m": float(r["relative"][0]),
            "fed_by_hand": bool(r["fed"]),
            "pressed_by_hand": bool(r["worked"]),
            "holes": int(sum(r["damage"] >= 1.0)),
            "chips_in_tray": int(r["tray"]),
            "cuts_under_hand_load": int(r["cut"]),
            "max_die_offset_m": float(max(r["offsets"])),
            "max_die_gap_m": float(max(r["gaps"])),
            "fed_distance_m": float(r["distance"]),
            "min_cut_force_n": float(min(r["peak"])),
            "peak_lever_rad": float(r["lever"]),
            "released_s": float(r["stable"]),
            "success": bool(
                stage == 4
                and r["stable"] > 0.4
                and r["relative"][1] < -0.13
                and r["cut"] == 3
                and not r["off_table"]
            ),
        }


def build(cfg):
    world = FilingPunch(cfg)
    setup = fixture_setup(
        cfg,
        world,
        substeps=world.substeps,
        observe=world.gpu.observe,
        validate=world.gpu.validate,
        textures={"desk": ((0, 1), wood_texture)},
    )

    from litchisim.render.scene_camera import observe_with_camera

    def framing(camera, time):
        if time < 0.8 or time >= 3.72:
            return [0.015, -1.44, 0.754], [0, -0.08, 0.29]
        return camera.eye, camera.target

    return observe_with_camera(setup, cfg, framing)
