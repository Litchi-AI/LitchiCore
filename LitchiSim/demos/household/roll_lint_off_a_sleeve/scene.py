"""Roll an adhesive cylinder twice along the opposite sweater sleeve, then lift it."""

from pathlib import Path
from functools import partial
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from demos.food.meat_cutting.materials import wood_texture
from litchisim.engine.backend.mujoco_contacts import ContactSequence, bounded
from litchisim.engine.frontend import HeadlessFrontend
from litchisim.engine.mujoco_fixture import fixture_setup, fixture_spec
from litchisim.engine.robot.dexterous_hand import ANCHOR, DexterousHand
from .garment import MOUNT, RADIUS, HANDLE, add_sleeve, add_roller, knit, surface
from .pickup import SleeveLint
from .textile import knitted_surface, paper_edges


class LintRoll(ContactSequence):
    def __init__(self, cfg):
        spec = fixture_spec(Path(__file__).with_name("fixture.xml"), cfg)
        p = cfg["roller"]
        self.clearance = bounded(p["clearance_m"], "clearance_m", 0.0, 0.090)
        self.lint = SleeveLint(bounded(p["lint_shift_m"], "lint_shift_m", -0.008, 0.008))
        basis = Rotation.from_euler("x", -86, degrees=True).as_matrix()
        self.rest = MOUNT + basis @ ANCHOR
        self.other = DexterousHand(spec, "right", self.rest, pointing=True, basis=basis)
        self.relax = np.tile([0.15, 0, 0.56, 0.31], 5)
        self.relax[:4] = [0.42, 0, 0.33, 0.27]
        self.other.open = self.relax.copy()
        add_sleeve(spec, spec.body("r_arm_endpoint"))
        self.center = MOUNT + surface(0.041, 0.0) + [0, 0, RADIUS + 0.048]
        add_roller(spec, self.center)
        self.pick = self.center + np.array([HANDLE, 0, 0])
        self.hand = DexterousHand(
            spec,
            "left",
            self.pick,
            opening=0.058,
            closing=-0.003,
            wrap=True,
            basis=Rotation.from_euler("YX", [27, -65], degrees=True).as_matrix(),
        )
        for g in list(spec.geoms):
            if g.name.startswith("l_") and g.name.endswith("_contact"):
                spec.add_pair(
                    geomname1=g.name,
                    geomname2="handle",
                    condim=4,
                    friction=[0.91, 0.91, 0.0038, 0.00004, 0.00004],
                    solref=[0.005, 1.0],
                )
        # Match the loaded rolling response of the original textile. Only
        # this pair is compliant, preserving the free handle and bearing.
        spec.add_pair(
            geomname1="adhesive", geomname2="sleeve", condim=4,
            friction=[0.84, 0.84, 0.001, 0.00005, 0.00005],
            solref=[0.040, 1.0], solimp=[0.93, 0.995, 0.0006, 0.5, 2.0],
        )
        spec.add_sensor(
            name="roller_gap", type=mujoco.mjtSensor.mjSENS_GEOMDIST, cutoff=0.30,
            objtype=mujoco.mjtObj.mjOBJ_GEOM, objname="adhesive",
            reftype=mujoco.mjtObj.mjOBJ_GEOM, refname="sleeve",
        )
        super().__init__(spec)
        self.other.bind(self)
        self.parts = {"handle"}
        self.hand.bind_grasp(self, self.parts, 0.98)
        self.arm = self.data.body("r_arm_endpoint")
        self.barrel = self.data.body("barrel")
        from .gpu import LintBatch

        self.gpu = LintBatch(self, cfg)
        self.visible = self.gpu.state[:1].numpy()[0]

    def step(self):
        self.gpu.step()

    def measurements(self):
        return {**self.report(), **self.metrics(self.stage, self.visible, self.lint.picked)}

    @staticmethod
    def metrics(stage, r, flags):
        turns, distance = r["turns"].astype(float), r["distance"].astype(float)
        picked = int(flags[:12].sum())
        outside = int(flags[12:].sum())
        return {
            "stage": stage,
            "target_tufts": 12,
            "picked": picked,
            "outside_picked": outside,
            "sleeve_and_roll_total": len(flags),
            "least_loaded_rotation_rad": float(min(turns)),
            "loaded_travel_m": float(distance.sum()),
            "outward_loaded_m": distance[0],
            "inward_loaded_m": distance[1],
            "outward_rotation_rad": turns[0],
            "inward_rotation_rad": turns[1],
            "opposed_carry_s": float(r["carry"]),
            "loaded_rolling_s": float(r["loaded"]),
            "peak_sleeve_N": float(r["peak"]),
            "held_off_sleeve_s": float(r["clean_hold"]),
            "opposed_load_N": float(r["opposed_load"]),
            "grip_breaks": int(r["grip_breaks"]),
            "gap_breaks": int(r["gap_breaks"]),
            "clearance_after_m": float(r["lifted"]),
            "success": bool(
                stage == 4
                and r["held"]
                and picked >= 10
                and outside == 0
                and min(turns) > 2.8
                and float(r["clean_hold"]) > 0.42
                and min(distance) > 0.075
                and distance.sum() > 0.24
            ),
        }


def build(cfg):
    w = LintRoll(cfg)
    upholstery = partial(knit, color=(133.0, 137.0, 119.0))
    setup = fixture_setup(
        cfg,
        w,
        observe=w.gpu.observe,
        validate=w.gpu.validate,
        textures={
            "upper_sleeve": ((0, 2), knit),
            "seat": ((0, 1), upholstery),
            "back": ((0, 2), upholstery),
            "floor": ((0, 1), wood_texture),
            "wood_rail": ((0, 1), wood_texture),
        },
        materials={
            "handle": {"roughness": 0.38},
            "spindle": {"metallic": 0.70, "roughness": 0.32},
            "adhesive": {"roughness": 0.66},
            "upper_sleeve": {"roughness": 0.94},
        },
    )
    register = setup.register
    snapshot = setup.snapshot

    def register_scene(frontend):
        register(frontend)
        vertices, faces, normals, uv, color = knitted_surface()
        frontend.add_mesh(
            "sweater_knit",
            vertices,
            faces,
            normals=normals,
            texcoords=uv,
            albedo_texture=color,
            color=(1.0, 1.0, 1.0),
            solid=True,
        )
        edges = paper_edges()
        frontend.add_mesh(
            "paper_edge", edges.vertices, edges.faces, color=(0.60, 0.58, 0.50), solid=True
        )
        if hasattr(frontend, "set_source_metadata"):
            frontend.set_source_metadata("sweater_knit", {"pbr": {"roughness": 0.95}})
        w.lint.register(frontend)

    def snapshot_scene(frontend, time):
        snapshot(frontend, time)
        if isinstance(frontend, HeadlessFrontend):
            return
        for name, body in (("sweater_knit", w.arm), ("paper_edge", w.barrel)):
            frontend.update_pose(
                name, body.xpos.copy(), Rotation.from_matrix(body.xmat.reshape(3, 3)).as_quat()
            )
        w.lint.snapshot(frontend, w.arm, w.barrel)

    setup.register = register_scene
    setup.snapshot = snapshot_scene
    return setup
