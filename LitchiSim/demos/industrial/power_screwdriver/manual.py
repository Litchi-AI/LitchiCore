"""Manual driving with a single free tool and a passive threaded fastener."""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.runner import DemoSetup

from .assets import (
    BLADE_HALF_THICKNESS,
    BLADE_HALF_WIDTH,
    FLOOR_Z,
    GRIP_HIGH,
    GRIP_LOW,
    GRIP_RADIUS,
    HEAD_RADIUS,
    LAND,
    SHOULDER_Z,
    SLOT_HALF_WIDTH,
    TIP_Z,
    TOP_Z,
    blade_transition,
    cheek_vertices,
    driver_parts,
    prepare_nut,
    slotted_screw,
)


def _text(value):
    return " ".join(str(float(x)) for x in value)


def _mesh_transform(mesh, body, center=None):
    points = np.asarray(mesh.vertices) * body.get("mesh_scale", [1, 1, 1])
    points = Rotation.from_euler(
        "xyz", body.get("mesh_rotate_euler_deg", [0, 0, 0]), degrees=True
    ).apply(points)
    if center is None:
        center = (
            0.5 * (points.min(0) + points.max(0))
            if body.get("center_origin", True)
            else np.zeros(3)
        )
    return points - center, center


@dataclass
class Visual:
    name: str
    body: int
    vertices: np.ndarray
    faces: np.ndarray
    local_position: np.ndarray
    local_rotation: np.ndarray
    color: tuple
    uv: np.ndarray | None = None
    texture: np.ndarray | None = None
    vertex_colors: np.ndarray | None = None


class ManualScrewdriverWorld:
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = cfg.get("manual", {})
        self.dt = float(cfg["sim"]["dt"])
        self.substeps = int(cfg["sim"].get("substeps", 2))
        self.h = self.dt / self.substeps
        self.cache = Path(cfg["assets"]["cache_dir"]).resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        prepare_nut(cfg)
        self.pitch = float(self.spec.get("thread_pitch_m_per_rev", 0.0025))
        self.tool_origin = np.asarray(self.spec.get("tool_origin", [0.15, 0, 0.4781]))
        self.fixture_translation = np.r_[self.tool_origin[:2], 0.0]
        self.initial_yaw = float(self.spec.get("initial_yaw_rad", np.pi / 6))
        self.R0 = Rotation.from_euler("z", self.initial_yaw).as_matrix()
        self.palm_offset = np.asarray(self.spec["palm_position_from_tool"], dtype=float)
        self.palm_rotation = Rotation.from_quat(
            self.spec["palm_quat_world_xyzw"]
        ).as_matrix()
        self.grasp = np.asarray(cfg["sharpa_hand"]["left"]["grasp_q"], dtype=float)
        self.initial_hand = np.asarray(
            cfg["sharpa_hand"]["left"].get("initial_q", self.grasp), dtype=float
        )
        self.end_grasp = np.asarray(cfg["sharpa_hand"]["left"]["turn_q"])
        self.end_open = np.asarray(cfg["sharpa_hand"]["left"]["open_end_q"])
        self.released = np.asarray(cfg["sharpa_hand"]["left"]["release_q"])
        self.released += self.spec.get("widen", 0.0) * (
            self.released - self.initial_hand
        )
        self.root = self._build_xml()
        self.model_path = self.cache / "manual_scene.xml"
        ET.ElementTree(self.root).write(self.model_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.palm = self.model.body("left_hand_C_MC").id
        self.tool = self.model.body("manual_screwdriver").id
        self.screw = self.model.body("screw").id
        self.robot_bodies = {
            i
            for i in range(self.model.nbody)
            if self.model.body(i).name.startswith("left_")
        }
        self.arm_joints = np.array(
            [self.model.joint(f"left_fr3v2_joint{i}").id for i in range(1, 8)]
        )
        self.arm_q = self.model.jnt_qposadr[self.arm_joints]
        self.arm_d = self.model.jnt_dofadr[self.arm_joints]
        self.hand_joints = np.array(
            [self.model.joint(name).id for name in self.hand_names]
        )
        self.hand_q = self.model.jnt_qposadr[self.hand_joints]
        self.hand_d = self.model.jnt_dofadr[self.hand_joints]
        self.bearing_contact = 0.0
        self.head_id = self.model.geom("manual_screw_1").id
        self.seat_time = 0.0
        plate = self.model.geom("clamp_plate_a1")
        self.surface_z = float(plate.pos[2] + plate.size[2])
        self.seat_geoms = {
            i
            for i in range(self.model.ngeom)
            if self.model.geom(i).name.startswith("clamp_plate")
        }
        self.spin_q = int(self.model.joint("screw_spin").qposadr[0])
        self.feed_q = int(self.model.joint("screw_feed").qposadr[0])
        self.tool_q = int(self.model.joint("tool_free").qposadr[0])
        self.tool_d = int(self.model.joint("tool_free").dofadr[0])
        self.jacp = np.zeros((3, self.model.nv))
        self.jacr = self.jacp.copy()
        # Only reset sets poses directly. During insertion the arm supports
        # the driver through ordinary finger contacts, including in air.
        approach = self.spec["insertion"]
        self.lift = float(approach["lift_m"])
        self.data.qpos[self.hand_q] = np.array(approach["grip_q"])
        self.data.qpos[self.tool_q + 2] += self.lift
        q = self._ik(
            self.tool_origin
            + np.array([0, 0, self.lift])
            + np.array(approach["approach_offset_m"]),
            np.array(approach["approach_rotation"]),
        )
        self.data.qpos[self.arm_q] = q
        mjcf.kinematics(self.model, self.data)
        self.arm_reference = q.copy()
        self.grip_height = float(self.spec.get("grip_height_m", 0.06))
        self.grip_local = self.palm_rotation.T @ (
            np.array([0, 0, self.grip_height]) - self.palm_offset
        )
        self.align_rot = np.array(approach["angle_bias_rad"])
        self.align_xy = np.array(approach["center_bias_m"])
        self.visuals = self._visuals()
        self.peak_slot_force = 0.0
        self.wall_torque = self.floor_torque = self.wall_force = self.down_force = 0.0
        self.wall_ids = {self.model.geom(f"slot_wall_{side}").id for side in (-1, 1)}
        self.floor_id = self.model.geom("slot_floor").id
        self.peak_grip_force = 0.0
        self.last_slot_force = 0.0
        self.last_grip_force = 0.0
        self.trace = []
        self.time = 0.0
        self.step_count = 0
        self.enable_hand_torque = True
        self.last_handle_yaw = self.initial_yaw
        self.handle_turn = 0.0
        self.digits = 0
        self.hand_moment = 0.0
        self.peak_arm_speed = np.zeros(7)
        self.peak_hand_overlap = 0.0
        self.max_external_load = 0.0
        self.finger_by_body = {
            i: self.model.body(i).name.split("_")[1]
            for i in self.robot_bodies
            if self.model.body(i).name.split("_")[1]
            in {"thumb", "index", "middle", "ring", "pinky"}
        }
        self.finish_at = None
        self.cmd = 0.0
        self.stroke = 0.0
        self.aperture = 0.0
        self.cycles = 0
        self.phase = "insert"

    def _build_xml(self):
        cfg = self.cfg
        carrier_path = Path(cfg["robots"][0]["mjcf"]).resolve()
        carrier = ET.parse(carrier_path).getroot()
        hand_path = Path(cfg["sharpa_hand"]["left"]["xml"]).resolve()
        hand = ET.parse(hand_path).getroot()
        root = ET.Element("mujoco", model="manual_screwdriver")
        ET.SubElement(
            root, "compiler", angle="radian", autolimits="true", balanceinertia="true"
        )
        ET.SubElement(
            root,
            "option",
            timestep=str(self.h),
            gravity="0 0 -9.81",
            integrator="implicitfast",
            solver="Newton",
            iterations="60",
            tolerance="1e-10",
            cone="elliptic",
            impratio=str(self.spec.get("contact_impratio", 20)),
        )
        ET.SubElement(root, "size", njmax="3000", nconmax="512")
        default = ET.SubElement(root, "default")
        ET.SubElement(default, "joint", damping=".15", armature=".005")
        ET.SubElement(
            default,
            "geom",
            friction="1.2 0.003 0.0001",
            solref=".006 1",
            solimp=".95 .99 .001",
            margin=".0001",
            condim="4",
        )
        armdefault = ET.SubElement(default, "default", {"class": "arm_hinge"})
        ET.SubElement(armdefault, "joint", damping="1", armature=".03")
        meshdefault = ET.SubElement(default, "default", {"class": "mesh_geom"})
        ET.SubElement(
            meshdefault,
            "geom",
            type="mesh",
            group="3",
            density="1800",
            contype="4",
            conaffinity="15",
        )
        for entry in hand.find("default"):
            default.append(copy.deepcopy(entry))
        assets = ET.SubElement(root, "asset")
        for mesh in carrier.find("asset"):
            if not mesh.get("name", "").startswith("fr3v2_collision_"):
                continue
            clone = copy.deepcopy(mesh)
            clone.set("file", str(carrier_path.parent / mesh.get("file")))
            assets.append(clone)
        meshdir = hand_path.parent / hand.find("compiler").get("meshdir", "")
        for mesh in hand.find("asset"):
            clone = copy.deepcopy(mesh)
            clone.set("file", str((meshdir / mesh.get("file")).resolve()))
            assets.append(clone)
        world = ET.SubElement(root, "worldbody")
        arm = copy.deepcopy(carrier.find(".//body[@name='left_fr3v2_link0']"))
        arm.set("pos", _text(self.spec.get("robot_base", [-0.25, 0, 0])))
        flange = arm.find(".//body[@name='left_fr3v2_hand']")
        for child in list(flange):
            flange.remove(child)
        wave = copy.deepcopy(hand.find("worldbody/body"))
        flange.append(wave)
        self.hand_names = [joint.get("name") for joint in wave.iter("joint")]
        for geom in wave.iter("geom"):
            colliding = geom.get("contype", "1") != "0"
            if colliding:
                geom.set("contype", "4")
                geom.set("conaffinity", "15")
                geom.set("friction", "1.5 0.003 0.0001")
                geom.set("solref", ".008 1")
            geom.set("mass", "0")
        world.append(arm)
        # Native arm collision geometry supplies inferred inertias. Manufacturer
        # DAE visual parts are loaded separately below for rendering.
        self._add_fixture(world)
        bodies = {b["name"]: b for b in cfg["bodies"]}
        tool = ET.SubElement(
            world,
            "body",
            name="manual_screwdriver",
            pos=_text(self.tool_origin),
            quat=_text(Rotation.from_matrix(self.R0).as_quat()[[3, 0, 1, 2]]),
        )
        ET.SubElement(tool, "freejoint", name="tool_free")
        ET.SubElement(
            tool,
            "inertial",
            pos="0 0 .009",
            mass=str(self.spec.get("tool_mass_kg", 0.18)),
            diaginertia=".00032 .00032 .000012",
        )
        self.external_visuals = []
        nut_cfg = bodies["fixed_nut"]
        nut_mesh = trimesh.load(nut_cfg["mesh"], force="mesh", process=False)
        nut_points, nut_center = _mesh_transform(nut_mesh, nut_cfg)
        nut_pos = np.asarray(nut_cfg["init_pos"]) + self.fixture_translation
        nut = ET.SubElement(world, "body", name="fixed_nut", pos=_text(nut_pos))
        self.external_visuals.append(
            ("fixed_nut", "fixed_nut", nut_points, np.array(nut_mesh.faces), None, None)
        )
        for index, path in enumerate(nut_cfg["collision_meshes"]):
            mesh = trimesh.load(path, force="mesh", process=False)
            points, _ = _mesh_transform(mesh, nut_cfg, nut_center)
            radial = points.mean(0)
            radial[2] = 0
            points -= (
                float(self.spec.get("nut_bore_inset_m", 0.0039))
                * radial
                / np.linalg.norm(radial)
            )
            target = self.cache / f"manual_nut_{index}.obj"
            trimesh.Trimesh(points, mesh.faces, process=False).export(target)
            name = f"manual_nut_{index}"
            ET.SubElement(assets, "mesh", name=name, file=str(target))
            ET.SubElement(
                nut,
                "geom",
                name=name,
                type="mesh",
                mesh=name,
                mass="0",
                contype="2",
                conaffinity="13",
                # Dry thread torque is represented by the spin joint. Keep the
                # bearing surface separate from the high-friction driver.
                priority="1",
                friction=".020 .00001 .00001",
                group="3",
            )
        # The handle and flat blade share the same free body and transmit torque
        # only through the hand contacts and the fastener recess.
        ET.SubElement(
            tool,
            "geom",
            name="manual_screwdriver_handle_0",
            type="cylinder",
            size=_text([GRIP_RADIUS, (GRIP_HIGH - GRIP_LOW) / 2]),
            pos=_text([0, 0, (GRIP_HIGH + GRIP_LOW) / 2]),
            group="3",
            contype="1",
            conaffinity="14",
            friction="1.2 .001 .0001",
        )
        common = {
            "margin": ".00001",
            "friction": ".20 .00001 .00001",
            "condim": "3",
            "solref": ".0016 1",
            "priority": "2",
            "group": "3",
            "solimp": ".98 .995 .0001",
        }
        ET.SubElement(
            tool,
            "geom",
            name="flat_tip",
            type="box",
            size=_text([BLADE_HALF_WIDTH, BLADE_HALF_THICKNESS, LAND / 2]),
            pos=_text([0, 0, TIP_Z + LAND / 2]),
            contype="1",
            conaffinity="14",
            **common,
        )
        ET.SubElement(
            assets, "mesh", name="blade_flare", vertex=_text(blade_transition().ravel())
        )
        ET.SubElement(
            tool,
            "geom",
            name="taper",
            type="mesh",
            mesh="blade_flare",
            contype="1",
            conaffinity="14",
            **common,
        )
        start = TIP_Z + LAND + 0.019
        ET.SubElement(
            tool,
            "geom",
            name="shank",
            type="cylinder",
            size=_text([0.0045, (-0.003 - start) / 2]),
            pos=_text([0, 0, (start - 0.003) / 2]),
            contype="1",
            conaffinity="14",
            **common,
        )
        screw_cfg = bodies["screw"]
        screw_pos = (
            np.asarray(screw_cfg["init_pos"])
            + self.tool_origin
            - np.array([0, 0, 0.4921])
        )
        screw = ET.SubElement(
            world,
            "body",
            name="screw",
            pos=_text(screw_pos),
            quat=_text(Rotation.from_matrix(self.R0).as_quat()[[3, 0, 1, 2]]),
        )
        # Lateral translation and tilt remain dynamic. Only axial feed and
        # spin are coupled by the engaged thread; no upright guide exists.
        for name, axis, kind in [
            ("screw_x", "1 0 0", "slide"),
            ("screw_y", "0 1 0", "slide"),
            ("screw_tilt_x", "1 0 0", "hinge"),
            ("screw_tilt_y", "0 1 0", "hinge"),
        ]:
            ET.SubElement(
                screw,
                "joint",
                name=name,
                type=kind,
                axis=axis,
                limited="false",
                damping="0",
                armature="0",
            )
        ET.SubElement(
            screw,
            "joint",
            name="screw_feed",
            type="slide",
            axis="0 0 1",
            range="-.025 .0002",
            damping="1",
            frictionloss=".3",
            armature="0",
        )
        ET.SubElement(
            screw,
            "joint",
            name="screw_spin",
            type="hinge",
            axis="0 0 1",
            limited="false",
            damping=".001",
            frictionloss=str(self.spec.get("thread_friction_Nm", 0.008)),
            solreffriction=".001 1",
            solimpfriction=".9995 .9995 .0001",
            armature=".00001",
        )
        ET.SubElement(
            screw,
            "inertial",
            pos="0 0 0",
            mass=".160",
            diaginertia=".000065 .000065 .000013",
        )
        mesh = slotted_screw(screw_cfg["mesh"])
        points = np.asarray(mesh.vertices)
        self.external_visuals.append(
            ("screw", "screw", points, np.array(mesh.faces), None, None)
        )
        # Preserve the visible underside rim to verify seating in world coordinates.
        rim = points[np.linalg.norm(points[:, :2], axis=1) > 0.0105]
        self.shoulder = rim[rim[:, 2] < rim[:, 2].min() + 0.0004]
        ET.SubElement(
            screw,
            "geom",
            name="manual_screw_0",
            type="cylinder",
            size=".0085 .0225",
            pos="0 0 -.00995",
            contype="8",
            conaffinity="7",
            group="3",
        )
        ET.SubElement(
            screw,
            "geom",
            name="manual_screw_1",
            margin=".000025",
            type="cylinder",
            size=_text([HEAD_RADIUS, (FLOOR_Z - 0.0004 - SHOULDER_Z) / 2]),
            pos=_text([0, 0, (FLOOR_Z - 0.0004 + SHOULDER_Z) / 2]),
            contype="8",
            conaffinity="7",
            group="3",
            friction=".5 .001 .0001",
        )
        # Continue the round screw head up to the slot floor. A thin box
        # against the flat blade can report spurious deep edge contacts on
        # Warp. The disk has the same bearing plane and leaves both ends open.
        ET.SubElement(
            screw,
            "geom",
            name="slot_floor",
            type="cylinder",
            size=_text([HEAD_RADIUS, 0.0002]),
            pos=_text([0, 0, FLOOR_Z - 0.0002]),
            contype="8",
            conaffinity="7",
            **common,
        )
        for side in (-1, 1):
            name = f"slot_wall_{side}"
            ET.SubElement(
                assets, "mesh", name=name, vertex=_text(cheek_vertices(side).ravel())
            )
            ET.SubElement(
                screw,
                "geom",
                name=name,
                type="mesh",
                mesh=name,
                contype="8",
                conaffinity="7",
                **common,
            )
        equality = ET.SubElement(root, "equality")
        ET.SubElement(
            equality,
            "joint",
            name="passive_thread",
            joint1="screw_feed",
            joint2="screw_spin",
            polycoef=_text([0, self.pitch / (2 * np.pi), 0, 0, 0]),
            solref=".0005 1",
            solimp=".99999 .99999 .0001",
        )
        # Tool/head contact is allowed; neither welds nor direct torques link them.
        for geom in tool.findall("geom"):
            geom.set("conaffinity", "14")
        # Gimbal helper bodies separate mechanically adjacent hand shells in
        # the official XML. Exclude those overlapping joint housings, while
        # retaining contact between different fingers and nonadjacent links.
        contacts = ET.SubElement(root, "contact")
        parents = {child: parent for parent in arm.iter() for child in parent}
        for body in arm.iter("body"):
            if not any(int(g.get("contype", "4")) for g in body.findall("geom")):
                continue
            ancestor = parents.get(body)
            while ancestor is not None and ancestor.tag == "body":
                if any(int(g.get("contype", "4")) for g in ancestor.findall("geom")):
                    ET.SubElement(
                        contacts,
                        "exclude",
                        body1=body.get("name"),
                        body2=ancestor.get("name"),
                    )
                    break
                ancestor = parents.get(ancestor)
        return root

    def _add_fixture(self, world):
        x, y, z = self.fixture_translation

        def box(name, pos, size, color=".2 .23 .25 1"):
            ET.SubElement(
                world,
                "geom",
                name=name,
                type="box",
                pos=_text(np.array(pos) + [x, y, z]),
                size=_text(np.asarray(size) / 2),
                rgba=color,
                contype="2",
                conaffinity="13",
            )

        box("bench_top", [0, 0.015, 0.2915], [0.20, 0.16, 0.016])
        box("bench_column", [0, 0.06, 0.15175], [0.028, 0.028, 0.2635])
        box("bench_base", [0, 0.06, 0.01], [0.15, 0.15, 0.02])
        # A through-bored workpiece bears on the clamped nut. Four solid
        # sections leave the screw shaft free through the centre.
        for sign in (-1, 1):
            box(
                f"clamp_plate_a{sign}",
                [sign * 0.02525, 0, 0.350],
                [0.0295, 0.062, 0.016],
                ".105 .24 .315 1",
            )
            box(
                f"clamp_plate_b{sign}",
                [0, sign * 0.02075, 0.350],
                [0.021, 0.0205, 0.016],
                ".105 .24 .315 1",
            )
            box(
                f"nut_seat_{sign}",
                [sign * 0.013, 0, 0.31875],
                [0.005, 0.016, 0.0145],
                ".31 .34 .36 1",
            )
        # The workpiece jaws hold only the nut, below the screw head.
        for side in [-1, 1]:
            box("nut_jaw_" + str(side), [side * 0.023, 0, 0.326], [0.016, 0.026, 0.029])
        ET.SubElement(
            world,
            "geom",
            name="bottom_stop",
            type="cylinder",
            pos=_text(np.array([0, 0, 0.3055]) + [x, y, z]),
            size=".042 .006",
            rgba=".2 .22 .25 1",
            contype="2",
            conaffinity="9",
        )
        ET.SubElement(
            world,
            "geom",
            name="ground",
            type="plane",
            pos="0 0 -.001",
            size="1.2 1.0 .01",
            rgba=".17 .19 .21 1",
            contype="2",
            conaffinity="13",
        )

    def _ik(self, p, R):
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = self.data.qpos

        def residual(q):
            scratch.qpos[self.arm_q] = q
            mujoco.mj_kinematics(self.model, scratch)
            return np.r_[
                10 * (scratch.xpos[self.palm] - p),
                Rotation.from_matrix(
                    R @ scratch.xmat[self.palm].reshape(3, 3).T
                ).as_rotvec(),
            ]

        bounds = self.model.jnt_range[self.arm_joints]
        best = None
        preferred = self.spec.get(
            "initial_arm_q",
            [
                1.31407498,
                -0.45755873,
                -0.51882769,
                -2.3811888,
                -1.64398501,
                1.19323007,
                -1.92842667,
            ],
        )
        for seed in [
            preferred,
            [0, -0.4, 0, -2.1, 0, 1.7, 0.7],
            [0.5, 0.3, -0.5, -1.8, 0, 2.0, -0.8],
            [-0.5, 0.7, 0.5, -2.2, 0.5, 2.0, 0.5],
        ]:
            result = least_squares(
                residual,
                np.clip(seed, bounds[:, 0] + 0.001, bounds[:, 1] - 0.001),
                bounds=(bounds[:, 0], bounds[:, 1]),
                max_nfev=400,
                ftol=1e-11,
                xtol=1e-11,
                gtol=1e-11,
            )
            if best is None or np.linalg.norm(result.fun) < np.linalg.norm(best.fun):
                best = result
            if np.linalg.norm(result.fun) < 0.002:
                return result.x
        if np.linalg.norm(best.fun) > 0.02:
            raise RuntimeError(f"initial hand pose is unreachable: {best.fun}")
        return best.x

    def _visuals(self):
        result = []
        # Full official hand surfaces follow actual dynamic native bodies.
        for gid in range(self.model.ngeom):
            name = self.model.geom(gid).name or f"geom_{gid}"
            body = int(self.model.geom_bodyid[gid])
            kind = int(self.model.geom_type[gid])
            if name.startswith("manual_") or body in (self.screw, self.tool):
                continue
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                if self.model.geom_group[gid] == 3:
                    continue
                meshid = int(self.model.geom_dataid[gid])
                start = int(self.model.mesh_vertadr[meshid])
                count = int(self.model.mesh_vertnum[meshid])
                fstart = int(self.model.mesh_faceadr[meshid])
                fcount = int(self.model.mesh_facenum[meshid])
                vertices = self.model.mesh_vert[start : start + count].copy()
                faces = self.model.mesh_face[fstart : fstart + fcount].copy()
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                mesh = trimesh.creation.box(extents=2 * self.model.geom_size[gid])
                mesh.unmerge_vertices()  # Keep machined corners sharp.
                vertices, faces = mesh.vertices, mesh.faces
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                mesh = trimesh.creation.cylinder(
                    radius=self.model.geom_size[gid, 0],
                    height=2 * self.model.geom_size[gid, 1],
                    sections=48,
                )
                vertices, faces = mesh.vertices, mesh.faces
            elif kind == mujoco.mjtGeom.mjGEOM_PLANE:
                # Top surface at the physical plane, not 10 mm above it.
                mesh = trimesh.creation.box(extents=[1.42, 1.04, 0.060])
                mesh.apply_translation([0, 0, -0.030])
                vertices, faces = mesh.vertices, mesh.faces
            else:
                continue
            result.append(
                Visual(
                    name,
                    body,
                    np.asarray(vertices),
                    np.asarray(faces),
                    self.model.geom_pos[gid].copy(),
                    Rotation.from_quat(
                        self.model.geom_quat[gid][[1, 2, 3, 0]]
                    ).as_matrix(),
                    tuple(self.model.geom_rgba[gid]),
                )
            )
        for name, body, vertices, faces, uv, texture in self.external_visuals:
            color = (
                (0.82, 0.65, 0.28, 1) if name == "fixed_nut" else (0.75, 0.77, 0.8, 1)
            )
            result.append(
                Visual(
                    name,
                    self.model.body(body).id,
                    vertices,
                    faces,
                    np.zeros(3),
                    np.eye(3),
                    color,
                    uv,
                    texture,
                )
            )
        for name, mesh, color in driver_parts():
            result.append(
                Visual(
                    name,
                    self.tool,
                    np.asarray(mesh.vertices),
                    np.asarray(mesh.faces),
                    np.zeros(3),
                    np.eye(3),
                    color,
                )
            )
        # A thin painted line follows the screw body, independent of the bit.
        paint = trimesh.creation.box(extents=[0.0015, 0.005, 0.00004])
        paint.unmerge_vertices()
        result.append(
            Visual(
                "witness_mark",
                self.screw,
                paint.vertices,
                paint.faces,
                np.array([0.0, 0.0113, TOP_Z + 0.00002]),
                np.eye(3),
                (0.84, 0.16, 0.02, 1.0),
            )
        )
        visual_dir = Path(self.cfg["robots"][0]["fr3_visual_mesh_dir"])
        for link in range(8):
            scene = trimesh.load(
                visual_dir / f"link{link}.dae", force="scene", process=False
            )
            for part, node in enumerate(scene.graph.nodes_geometry):
                transform, key = scene.graph[node]
                mesh = scene.geometry[key]
                points = trimesh.transform_points(mesh.vertices, transform)
                color = (
                    np.asarray(
                        getattr(
                            getattr(mesh.visual, "material", None),
                            "main_color",
                            [184, 189, 198, 255],
                        ),
                        dtype=float,
                    )
                    / 255
                )
                result.append(
                    Visual(
                        f"fr3_link{link}_{part}",
                        self.model.body(f"left_fr3v2_link{link}").id,
                        points,
                        np.array(mesh.faces),
                        np.zeros(3),
                        np.eye(3),
                        tuple(color),
                    )
                )
        return result

    def finger_target(self):
        f = self.stroke * self.spec["finger_roll_fraction"]
        closed = self.grasp + f * (self.end_grasp - self.grasp)
        opened = self.initial_hand + f * (self.end_open - self.initial_hand)
        bias = self.spec.get("finger_preload_fraction", 0.3)
        # Preload the opposing fingertips before accelerating the wrist.
        bias += self.spec["initial_preload_fraction"] * max(0.0, 1.0 - f / 0.55) ** 2
        target = closed + bias * (closed - opened)
        aperture = self.aperture
        if not self.spec["grip_enabled"] and self.phase != "insert":
            aperture = 1.0
        limits = self.model.jnt_range[self.hand_joints]
        return np.clip(
            target + aperture * (self.released - target), limits[:, 0], limits[:, 1]
        )

    def reference(self, t):
        def blend(u):
            return 0.5 - 0.5 * np.cos(np.pi * u), np.pi * 0.5 * np.sin(np.pi * u)

        prep = self.spec["settle_s"]
        drive, relax, reset, close = self.spec["stroke_timing_s"]
        span = drive + relax + reset + close
        if self.finish_at is None:
            self.cycles = int(max(t - prep, 0.0) / span)
        t0 = (t - prep) % span
        speed = 0.0
        if self.finish_at is not None:
            self.phase = "seated"
        elif t < prep:
            self.phase = "insert"
            self.stroke = 0.0
            self.aperture = 0.0
        elif t0 < drive:
            self.phase = "drive"
            self.stroke, v = blend(t0 / drive)
            speed = v / drive
            self.aperture = 0.0
        elif t0 < drive + relax:
            self.phase = "open"
            self.stroke = 1.0
            self.aperture = blend((t0 - drive) / relax)[0]
        elif t0 < drive + relax + reset:
            self.phase = "reset"
            d, v = blend((t0 - drive - relax) / reset)
            self.stroke = 1.0 - d
            speed = -v / reset
            self.aperture = 1.0
        else:
            self.phase = "close"
            self.stroke = 0.0
            self.aperture = 1.0 - blend((t0 - drive - relax - reset) / close)[0]
        a = self.spec["wrist_sweep_rad"]
        return -a * self.stroke, -a * speed

    def step(self):
        for _ in range(self.substeps):
            t = float(self.data.time)
            self.cmd, omega = self.reference(t)
            screw_rotation = self.data.xmat[self.screw].reshape(3, 3)
            screw_axis = screw_rotation[:, 2]
            tool_axis = self.data.xmat[self.tool].reshape(3, 3)[:, 2]
            correction = np.cross([0, 0, 1], screw_axis) + float(
                self.spec.get("balance_gain", 2.0)
            ) * np.cross(tool_axis, screw_axis)
            correction[:2] -= 0.03 * self.data.cvel[self.tool, :2]
            correction[2] = 0
            limit = float(self.spec.get("balance_angle_limit_rad", 0.08))
            correction *= min(1.0, limit / max(np.linalg.norm(correction), 1e-12))
            desired_rotation = (
                Rotation.from_rotvec(correction).as_matrix()
                @ Rotation.from_euler("z", self.cmd).as_matrix()
                @ self.palm_rotation
            )
            desired_grip = self.data.xpos[self.screw] + screw_rotation @ np.array(
                [
                    0,
                    0,
                    0.119375
                    + self.grip_height
                    + self.aperture * self.spec["release_lift_m"]
                    - self.spec["follow_m"] * self.stroke,
                ]
            )
            preload = 1.0
            if t < self.spec["settle_s"]:
                # Approach under joint torques. Shift the servo reference
                # from grip center to blade edge as the arm descends.
                # End integral corrections before pressing the driver.
                ramp = np.clip((t - 1.48) / 0.42, 0.0, 1.0)
                preload = 0.5 - 0.5 * np.cos(np.pi * ramp)
                u = np.clip((t - 0.60) / 1.0, 0.0, 1.0)
                lift = self.lift * (0.5 + 0.5 * np.cos(u * np.pi))
                tool_rotation = self.data.xmat[self.tool].reshape(3, 3)
                attitude = Rotation.from_matrix(
                    screw_rotation @ tool_rotation.T
                ).as_rotvec()
                target_center = self.data.xpos[self.screw][:2]
                center = (
                    self.data.xpos[self.tool][:2] + self.grip_height * tool_axis[:2]
                )
                offset = (
                    target_center
                    - center
                    + np.clip((t - 0.4) / 0.45, 0.0, 1.0)
                    * 0.16
                    * (tool_axis[:2] - screw_axis[:2])
                )
                if t < 1.32:
                    self.align_rot += self.h * 9.0 * attitude
                    self.align_xy += self.h * 10.0 * offset
                desired_grip[2] += lift + (1 - preload) * 0.00079
                desired_grip[:2] += (1 - preload) * self.align_xy
                correction = preload * correction + (1 - preload) * (
                    self.align_rot + 0.24 * attitude
                )
                desired_rotation = (
                    Rotation.from_rotvec(correction).as_matrix() @ self.palm_rotation
                )
            rotation = self.data.xmat[self.palm].reshape(3, 3)
            actual_grip = self.data.xpos[self.palm] + rotation @ self.grip_local
            mujoco.mj_jac(
                self.model, self.data, self.jacp, self.jacr, actual_grip, self.palm
            )
            jacobian = np.vstack([self.jacp[:, self.arm_d], self.jacr[:, self.arm_d]])
            error = np.r_[
                desired_grip - actual_grip,
                Rotation.from_matrix(desired_rotation @ rotation.T).as_rotvec(),
            ]
            velocity = jacobian @ self.data.qvel[self.arm_d]
            velocity[5] -= omega
            wrench = (
                self.spec["impedance_scale"] * np.array([3000] * 3 + [80] * 3) * error
                - np.sqrt(self.spec["impedance_scale"])
                * np.array([100] * 3 + [8] * 3)
                * velocity
            )
            wrench[:3] -= (
                float(self.spec.get("axial_press_N", 2.0))
                * screw_axis
                * preload
                * (1 - self.aperture)
            )
            nullspace = np.eye(7) - np.linalg.pinv(jacobian, rcond=1e-4) @ jacobian
            posture = nullspace @ (
                10 * (self.arm_reference - self.data.qpos[self.arm_q])
                - 3 * self.data.qvel[self.arm_d]
            )
            self.data.qfrc_applied[:] = 0
            self.data.qfrc_applied[self.arm_d] = np.clip(
                self.data.qfrc_bias[self.arm_d] + jacobian.T @ wrench + posture,
                [-87, -87, -87, -87, -12, -12, -12],
                [87, 87, 87, 87, 12, 12, 12],
            )
            target = self.finger_target()
            finger = (
                float(self.spec.get("finger_kp", 6))
                * (target - self.data.qpos[self.hand_q])
                - float(self.spec.get("finger_kd", 0.12)) * self.data.qvel[self.hand_d]
            )
            limit = float(self.spec.get("finger_torque_limit_Nm", 1.2))
            if self.enable_hand_torque:
                self.data.qfrc_applied[self.hand_d] = np.clip(
                    finger + self.data.qfrc_bias[self.hand_d], -limit, limit
                )
            previous_time = float(self.data.time)
            mjcf.advance(self.model, self.data)
            self.peak_arm_speed = np.maximum(
                self.peak_arm_speed, np.abs(self.data.qvel[self.arm_d])
            )
            self.max_external_load = max(
                self.max_external_load,
                float(np.max(np.abs(self.data.qfrc_applied[self.tool_d :]))),
            )
            if abs(self.data.time - previous_time - self.h) > self.h * 0.01:
                raise RuntimeError("native solver reset unstable dynamics")
            if (
                not np.isfinite(self.data.qpos).all()
                or not np.isfinite(self.data.qvel).all()
            ):
                raise RuntimeError("manual screwdriver dynamics became nonfinite")
            self.step_count += 1
        self.time = float(self.data.time)
        grip = slot = seat = 0.0
        self.wall_torque = self.floor_torque = self.wall_force = self.down_force = 0.0
        digits = set()
        moment = 0.0
        axis = self.data.xmat[self.tool].reshape(3, 3)[:, 2]
        force = np.zeros(6)
        for contact in range(self.data.ncon):
            c = self.data.contact[contact]
            a = int(self.model.geom_bodyid[c.geom1])
            b = int(self.model.geom_bodyid[c.geom2])
            if self.head_id in (c.geom1, c.geom2) and (
                c.geom1 in self.seat_geoms or c.geom2 in self.seat_geoms
            ):
                mjcf.contact_force(self.model, self.data, contact, force)
                seat += force[0]
            if self.tool in (a, b) and self.screw in (a, b):
                mjcf.contact_force(self.model, self.data, contact, force)
                slot += float(np.linalg.norm(force[:3]))
                on_screw = c.geom2 if b == self.screw else c.geom1
                world = c.frame.reshape(3, 3).T * (1 if b == self.screw else -1)
                push = world @ force[:3]
                offset = c.pos - self.data.xpos[self.screw]
                screw_axis = self.data.xmat[self.screw].reshape(3, 3)[:, 2]
                tau = float(screw_axis @ (np.cross(offset, push) + world @ force[3:]))
                self.down_force -= float(screw_axis @ push)
                if on_screw in self.wall_ids:
                    self.wall_torque += tau
                    self.wall_force += float(force[0])
                elif on_screw == self.floor_id:
                    self.floor_torque += tau
            if (
                self.tool in (a, b)
                and (b if a == self.tool else a) in self.robot_bodies
            ):
                mjcf.contact_force(self.model, self.data, contact, force)
                grip += float(np.linalg.norm(force[:3]))
                other = b if a == self.tool else a
                if other in self.finger_by_body and force[0] > 0.01:
                    digits.add(self.finger_by_body[other])
                self.peak_hand_overlap = max(self.peak_hand_overlap, -float(c.dist))
                # mj_contactForce is expressed on geom2, in the contact frame.
                world = c.frame.reshape(3, 3).T * (1.0 if b == self.tool else -1.0)
                lever = c.pos - self.data.xpos[self.tool]
                moment += axis @ (
                    np.cross(lever, world @ force[:3]) + world @ force[3:]
                )
        self.hand_moment = float(moment)
        self.digits = len(digits)
        yaw = self.handle_yaw()
        diff = yaw - self.last_handle_yaw
        self.handle_turn += float(np.arctan2(np.sin(diff), np.cos(diff)))
        self.last_handle_yaw = yaw
        self.bearing_contact = float(seat)
        # Hold the current hand target when the underside bears on the plate.
        # Only the joint references stop. Contact dynamics continue.
        self.seat_time = (
            self.seat_time + self.dt if seat >= self.spec["seat_trigger_N"] else 0.0
        )
        if self.finish_at is None and self.seat_time >= self.spec["trigger_dwell_s"]:
            self.finish_at = self.time
        self.last_slot_force = slot
        self.last_grip_force = grip
        self.peak_slot_force = max(self.peak_slot_force, slot)
        self.peak_grip_force = max(self.peak_grip_force, grip)
        self.trace.append(self.observe())

    def shoulder_gap(self):
        rotation = self.data.xmat[self.screw].reshape(3, 3)
        base_z = self.data.xpos[self.screw, 2]
        return float(base_z + (self.shoulder @ rotation[2]).min() - self.surface_z)

    def handle_yaw(self):
        q = self.data.qpos[self.tool_q : self.tool_q + 7]
        return float(Rotation.from_quat(q[[4, 5, 6, 3]]).as_euler("xyz")[2])

    def observe(self):
        relative = self.data.xmat[self.palm].reshape(3, 3) @ self.palm_rotation.T
        yaw = np.arctan2(relative[1, 0], relative[0, 0])
        tool_rotation = self.data.xmat[self.tool].reshape(3, 3)
        screw_rotation = self.data.xmat[self.screw].reshape(3, 3)
        tip = screw_rotation.T @ (
            self.data.xpos[self.tool]
            + TIP_Z * tool_rotation[:, 2]
            - self.data.xpos[self.screw]
        )
        axes = screw_rotation.T @ tool_rotation
        return {
            "slot_wall_Nm": self.wall_torque,
            "slot_floor_Nm": self.floor_torque,
            "slot_wall_N": self.wall_force,
            "tool_press_N": self.down_force,
            "slot_axial_m": float(tip[0]),
            "slot_side_m": float(tip[1]),
            "floor_gap_m": float(tip[2] - FLOOR_Z),
            "insertion_m": float(
                TOP_Z
                - tip[2]
                - BLADE_HALF_WIDTH * abs(axes[2, 0])
                - BLADE_HALF_THICKNESS * abs(axes[2, 1])
            ),
            "palm_yaw_rad": float(yaw),
            "handle_turn_rad": self.handle_turn,
            "contacting_fingers": self.digits,
            "hand_torque_Nm": self.hand_moment,
            "time_s": float(self.data.time),
            "screw_depth_m": -float(self.data.qpos[self.feed_q]),
            "screw_angle_rad": float(self.data.qpos[self.spin_q]),
            "tool_yaw_rad": self.handle_yaw(),
            "blade_tip_error_m": float(
                np.linalg.norm(
                    self.data.xpos[self.tool]
                    + self.data.xmat[self.tool].reshape(3, 3) @ np.array([0, 0, TIP_Z])
                    - self.data.xpos[self.screw]
                    - self.data.xmat[self.screw].reshape(3, 3)
                    @ np.array([0, 0, FLOOR_Z])
                )
            ),
            "tool_tilt_rad": float(
                np.arccos(np.clip(self.data.xmat[self.tool].reshape(3, 3)[2, 2], -1, 1))
            ),
            "screw_tilt_rad": float(
                np.arccos(
                    np.clip(self.data.xmat[self.screw].reshape(3, 3)[2, 2], -1, 1)
                )
            ),
            "screw_lateral_m": float(
                np.linalg.norm(self.data.xpos[self.screw, :2] - self.tool_origin[:2])
            ),
            "slot_force_N": self.last_slot_force,
            "grip_force_N": self.last_grip_force,
            "wrist_yaw_cmd_rad": self.cmd,
            "opening": self.aperture,
            "stroke_idx": self.cycles,
            "seat_force_N": self.bearing_contact,
            "visible_gap_m": self.shoulder_gap(),
            "palm_down_cosine": -float(self.data.xmat[self.palm].reshape(3, 3)[2, 0]),
            "palm_rotation_error_rad": float(
                np.linalg.norm(
                    Rotation.from_matrix(
                        relative @ Rotation.from_euler("z", -self.cmd).as_matrix()
                    ).as_rotvec()
                )
            ),
            "thread_error_m": float(
                self.data.qpos[self.feed_q]
                - self.pitch * self.data.qpos[self.spin_q] / (2 * np.pi)
            ),
            "phase": self.phase,
        }

    def verify(self):
        if any(
            (self.model.geom(i).name or "").startswith("guide_")
            for i in range(self.model.ngeom)
        ):
            raise AssertionError("shaft support geometry must be absent")
        if max(item["tool_tilt_rad"] for item in self.trace) > float(
            self.spec.get("maximum_tool_tilt_rad", 0.12)
        ):
            raise AssertionError("robot lost screwdriver balance")
        if max(item["screw_tilt_rad"] for item in self.trace) > 0.05:
            raise AssertionError("screw tilted out of the physical bore")
        if self.observe()["screw_depth_m"] < self.spec["required_depth_m"]:
            raise AssertionError(
                f"screw did not advance through contact: {self.observe()}"
            )
        final = self.observe()
        if self.finish_at is None or -final["screw_angle_rad"] < 10 * np.pi:
            raise AssertionError("driver must complete five turns and seat under load")
        if abs(final["visible_gap_m"]) > 0.0002 or final["seat_force_N"] <= 0.1:
            raise AssertionError("screw head must bear on the plate at shutdown")
        if self.max_external_load or self.model.nu or self.model.neq != 1:
            raise AssertionError(
                "expected robot torque control and only a passive thread equality"
            )
        if abs(final["handle_turn_rad"] - final["screw_angle_rad"]) > 0.12:
            raise AssertionError("too much relative motion between blade and open slot")
        driving = [item for item in self.trace if item["phase"] == "drive"]
        returning = [item for item in self.trace if item["phase"] == "reset"]
        if (
            not driving
            or np.mean([x["contacting_fingers"] >= 2 for x in driving]) < 0.90
        ):
            raise AssertionError("missing finger contact on driving strokes")
        if (
            not returning
            or np.mean([x["grip_force_N"] < 0.05 for x in returning]) < 0.95
        ):
            raise AssertionError("fingers did not release the handle on return")
        inserted = [
            item
            for item in self.trace
            if item["time_s"] > float(self.spec.get("settle_s", 0.8))
        ]
        if self.trace[0]["insertion_m"] > -0.008 or self.trace[0]["slot_force_N"] != 0:
            raise AssertionError("driver must start clear of the screw head")
        if (
            min(x["insertion_m"] for x in inserted) < 0.0038
            or max(x["blade_tip_error_m"] for x in inserted) > 0.0045
        ):
            raise AssertionError("blade slipped off the open slot")
        if (
            max(abs(x["handle_turn_rad"] - x["screw_angle_rad"]) for x in inserted)
            > 0.05
        ):
            raise AssertionError("slotted joint lost angular engagement")
        walls = -sum(x["slot_wall_Nm"] for x in driving)
        floor = -sum(x["slot_floor_Nm"] for x in driving)
        if walls <= 0 or walls < 4 * abs(floor):
            raise AssertionError("slot flank reaction must dominate the drive torque")
        if min(item["palm_down_cosine"] for item in self.trace) < 0.95:
            raise AssertionError("palm did not remain facing downward")
        if max(item["palm_rotation_error_rad"] for item in self.trace) > float(
            self.spec.get("maximum_palm_rotation_rad", 0.12)
        ):
            raise AssertionError("palm balance correction exceeded its bound")
        if self.peak_slot_force <= 0.01 or self.peak_grip_force <= 0.01:
            raise AssertionError("missing hand/tool or blade/slot contact")
        if max(abs(x["thread_error_m"]) for x in self.trace) > 0.0001:
            raise AssertionError("passive thread constraint error exceeds .1 mm")


def build(cfg, _config_path=None):
    world = ManualScrewdriverWorld(cfg)

    def register(fe):
        for visual in world.visuals:
            kwargs = {}
            if visual.uv is not None:
                uv = visual.uv.copy()
                uv[:, 1] = 1 - uv[:, 1]
                kwargs = {"texcoords": uv, "albedo_texture": visual.texture}
            if visual.vertex_colors is not None:
                kwargs["vertex_colors"] = visual.vertex_colors
            normals = trimesh.Trimesh(
                visual.vertices, visual.faces, process=False
            ).vertex_normals.astype(np.float32)
            fe.add_mesh(
                visual.name,
                visual.vertices,
                visual.faces,
                color=visual.color,
                normals=normals,
                solid=True,
                **kwargs,
            )
        for name in world.observe():
            if name not in ("time_s", "phase"):
                fe.add_scalar("task/" + name)

    def snapshot(fe, t):
        for visual in world.visuals:
            R = world.data.xmat[visual.body].reshape(3, 3)
            position = world.data.xpos[visual.body] + R @ visual.local_position
            rotation = R @ visual.local_rotation
            fe.update_pose(
                visual.name, position, Rotation.from_matrix(rotation).as_quat()
            )
        for name, value in world.observe().items():
            if name not in ("time_s", "phase"):
                fe.update_scalar("task/" + name, value)

    setup = DemoSetup(
        dt=world.dt,
        duration=float(cfg["sim"]["duration"]),
        every=cfg["render"]["every"],
        step=lambda t, inputs: world.step(),
        register=register,
        snapshot=snapshot,
        verify=world.verify,
    )
    setup._world = world
    return setup
