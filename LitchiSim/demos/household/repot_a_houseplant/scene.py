"""Transfer a rooted plant with a Wuji hand, then work loose compost into the gap."""

from pathlib import Path
from functools import partial
from PIL import Image

import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.core.demo_registry import repository_root
from litchisim.engine.backend.mujoco_contacts import ContactSequence, bounded
from litchisim.engine.robot.panda_hand import PandaHand
from litchisim.engine.mujoco_fixture import fixture_setup, fixture_spec
from demos.food.meat_cutting.materials import wood_texture
from .soil import (
    BENCH,
    CROWN_Z,
    NEW_X,
    OLD_X,
    RootSoil,
    aggregates,
    root_anchors,
    round_pot,
)


class Repotting(ContactSequence):
    def __init__(self, cfg):
        spec = fixture_spec(Path(__file__).with_name("fixture.xml"), cfg)
        self.substeps = max(1, int(np.ceil(spec.option.timestep / 0.001)))
        spec.option.timestep /= self.substeps
        c = cfg["plant"]
        shift = bounded(c["initial_offset_m"], "initial_offset_m", -0.005, 0.005)
        gap = bounded(c["pinch_half_gap_m"], "pinch_half_gap_m", 0.008, 0.036)
        self.offset = bounded(c["pour_offset_m"], "pour_offset_m", -0.20, 0.20)
        strength = bounded(c.get("root_bond_scale", 1.0), "root_bond_scale", 0.01, 3.0)
        plant = spec.body("plant")
        plant.pos[0] += shift
        round_pot(spec, "nursery", OLD_X, 0.043, 0.072, 0.17, [0.19, 0.28, 0.21, 1.0])
        round_pot(spec, "planter", NEW_X, 0.066, 0.077, 0.34, [0.55, 0.242, 0.14, 1.0])
        roots = root_anchors(spec)
        names, xyz, source = aggregates(spec)
        self.soil = RootSoil(roots, names, xyz, source, strength)
        self.grasp = np.array([OLD_X, 0.0, CROWN_Z + 0.022])
        self.crown_mark = np.array([0.0, 0.0, 0.022])
        self.basis = Rotation.from_euler("x", 20.0, degrees=True).as_matrix()
        self.hand = PandaHand(
            spec,
            "right",
            self.grasp,
            basis=self.basis,
            base=[-0.42, -0.17, 0.044],
            yaw=13,
            adapter=70,
            opening=0.070,
            closing=2 * gap - 0.036,
        )
        self.rake_home = np.array([NEW_X + 0.089, 0.102, BENCH + 0.17])
        self.rake = PandaHand(
            spec,
            "left",
            self.rake_home,
            base=[0.42, -0.18, 0.044],
            yaw=118,
            adapter=-120,
            basis=Rotation.from_euler("z", 155.0, degrees=True).as_matrix(),
            opening=0.048,
            closing=-0.004,
            pointing=True,
        )
        self.rake_skin = self.rake.surface_offset(
            [0.0, 0.0, -1.0], 0.60, "index_finger_tip"
        )
        self.torque_arms = (
            self.hand,
            self.rake,
        )
        super().__init__(spec)
        self.hand.bind(self)
        self.rake.bind(self, 0.60)
        self.plant = self.data.body("plant")
        self.soil.bind(self)
        self.initial_z = float(self.plant.xpos[2])
        self.root_parts = {"plant_crown", "stem"} | {
            f"root_{i}_{j}" for i in range(9) for j in range(3)
        }
        from .gpu import RepotBatch

        self.gpu = RepotBatch(self, cfg)
        self.gpu.read_visible()

    def step(self):
        self.gpu.step()

    def measurements(self):
        mat = self.data.xmat.reshape(-1, 3, 3)
        return {
            **self.report(),
            **{k: v for h in self.torque_arms for k, v in h.arm_metrics().items()},
            **self.metrics(self.stage, self.data.xpos, mat, *self.visible),
        }

    def metrics(self, stage, positions, rotations, r, grains, damage):
        points = positions[self.soil.ids]
        center = positions[self.gpu.planter]
        local = (points - center) @ rotations[self.gpu.planter]
        radius = 0.066 * (0.79 + 0.21 * np.clip(local[:, 2] / 0.077, 0.0, 1.0))
        kept = (
            (np.linalg.norm(local[:, :2], axis=1) < radius)
            & (local[:, 2] > 0.002)
            & (local[:, 2] < 0.084)
        )
        tilt = float(
            np.degrees(
                np.arccos(np.clip(float(rotations[self.soil.root_id, 2, 2]), -1, 1))
            )
        )
        offset = float(np.linalg.norm(positions[self.soil.root_id, :2] - center[:2]))
        moved = 0
        if stage > 4:
            moved = int(
                np.sum(self.gpu.banked & (grains["backfill"] - points[:, 1] > 0.007))
            )
        source = self.soil.source
        touched = int(grains["raked"].sum())
        return {
            "root_lift_m": float(r["lifted"]),
            "soil_particles": len(kept),
            "source_particles": int(source.sum()),
            "soil_carried_at_lift": int(r["carried"]),
            "soil_fell_during_lift_or_carry": int(grains["fell"].sum()),
            "soil_left_or_shed_at_lift": int(r["shed"]),
            "source_soil_in_planter": int((kept & source).sum()),
            "source_soil_elsewhere": int((~kept & source).sum()),
            "live_root_bonds": int((damage < 1.0).sum()),
            "broken_root_bonds": int((damage >= 1.0).sum()),
            "root_reaction_N": float(r["force"]),
            "raked_particles": moved,
            "hand_contacted_backfill": touched,
            "root_offset_m": offset,
            "root_tilt_deg": tilt,
            "released_stable_s": float(r["steady"]),
            "hand_on_plant": bool(r["touch"]),
            "success": bool(
                stage == 9
                and r["steady"] >= 0.35
                and tilt < 24.0
                and offset < 0.035
                and r["carried"] >= 8
                and r["shed"] >= 3
                and (kept & source).sum() >= 8
                and touched
                and moved >= 2
            ),
        }


def build(cfg):
    world = Repotting(cfg)
    leaf_dir = repository_root() / "data/runtime/plants/potted_plant_02"
    broad = partial(Image.open, leaf_dir / "broad.png")
    young = partial(Image.open, leaf_dir / "young.png")
    textures = {
        "potting_bench": ((0, 1), wood_texture),
        "near_leaf": ((0, 1), broad),
        "right_leaf": ((0, 1), young),
        "far_leaf": ((0, 1), broad),
        "bud": ((0, 1), young),
    }
    from litchisim.render.ovrtx.workcell_scenery import garden, surround

    setup = fixture_setup(
        cfg,
        world,
        substeps=world.substeps,
        textures=textures,
        observe=world.gpu.observe,
        validate=world.gpu.validate,
    )
    from litchisim.render.scene_camera import observe_with_camera

    def framing(camera, time):
        if time < 1.23 or time >= 7.15:
            return [0.11, -1.614, 0.681], [0.0, 0.025, 0.376]
        if time < 3.64:
            return camera.eye, camera.target
        return [0.234, -0.50, 0.420], [0.077, 0.012, 0.153]

    return observe_with_camera(surround(setup, garden), cfg, framing)
