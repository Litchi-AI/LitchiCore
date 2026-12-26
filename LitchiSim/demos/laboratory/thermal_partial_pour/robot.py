"""Supplied bartender FR3/O30i geometry and bounded CPU kinematics.

This demo adapter reads reviewed local assets, never hardware scripts. The arm
and hand poses are kinematic attachments: IK feasibility is not collision,
grip-force, actuator, or physical robot validation. Matrices map column vectors
in metres in a Z-up world; frontend quaternions use xyzw.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def _transform(value):
    value = np.asarray(value, dtype=float)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(value[:3, :3]), 1, atol=1e-5)):
        raise ValueError("pose must be a finite rigid homogeneous transform")
    return value.copy()


def _origin(element):
    pose = np.eye(4)
    if element is not None:
        pose[:3, 3] = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
        pose[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(element.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
    return pose


class _URDFKinematics:
    """Small tree reader for this supplied fixed/revolute URDF asset pair.

    Kept beside the demo: unlike NewtonIKSolver this CPU preparation path also
    needs every O30i link pose and the separate supplied USD geometry assembly.
    It does not implement dynamics or a hardware command mapping.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.xml = ET.parse(path).getroot()
        self.links = [link.attrib["name"] for link in self.xml.findall("link")]
        self.joints = []
        children = set()
        self.joint_names, lower, upper = [], [], []
        for joint in self.xml.findall("joint"):
            kind = joint.attrib["type"]
            if kind not in {"fixed", "revolute"} or joint.find("mimic") is not None:
                raise ValueError("adapter supports only independent fixed/revolute joints")
            parent, child = joint.find("parent").attrib["link"], joint.find("child").attrib["link"]
            axis = np.fromstring(joint.find("axis").get("xyz", "1 0 0"), sep=" ") if kind != "fixed" else np.zeros(3)
            index = None
            if kind != "fixed":
                axis /= np.linalg.norm(axis)
                index = len(self.joint_names)
                self.joint_names.append(joint.attrib["name"])
                limit = joint.find("limit")
                lower.append(float(limit.attrib["lower"]))
                upper.append(float(limit.attrib["upper"]))
            self.joints.append((parent, child, _origin(joint.find("origin")), axis, index))
            children.add(child)
        roots = set(self.links) - children
        if len(roots) != 1:
            raise ValueError("URDF must have exactly one connected root")
        self.root = roots.pop()
        self.lower, self.upper = np.asarray(lower), np.asarray(upper)
        # Validate topology once; forward also tolerates non-topological XML order.
        self.forward(np.zeros(len(self.joint_names)))

    def validate_q(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != self.lower.shape or not np.isfinite(q).all():
            raise ValueError(f"expected {len(self.lower)} finite joint positions")
        if np.any(q < self.lower - 1e-8) or np.any(q > self.upper + 1e-8):
            raise ValueError("joint position is outside the supplied URDF limits")
        return q.copy()

    def forward(self, q):
        q = np.asarray(q, dtype=float)
        poses, pending = {self.root: np.eye(4)}, list(self.joints)
        while pending:
            remaining = []
            for parent, child, origin, axis, index in pending:
                if parent not in poses:
                    remaining.append((parent, child, origin, axis, index))
                    continue
                joint_pose = origin.copy()
                if index is not None:
                    joint_pose[:3, :3] = origin[:3, :3] @ Rotation.from_rotvec(axis*q[index]).as_matrix()
                poses[child] = poses[parent] @ joint_pose
            if len(remaining) == len(pending):
                raise ValueError("URDF contains a disconnected or cyclic joint tree")
            pending = remaining
        return poses


@dataclass(frozen=True)
class IKResult:
    joint_positions: np.ndarray
    position_error_m: float
    rotation_error_rad: float
    success: bool


@dataclass(frozen=True)
class _Mesh:
    name: str
    vertices: np.ndarray
    indices: np.ndarray
    side: str | None
    link: str | None
    hand: bool = False
    color: tuple = (0.78, 0.80, 0.82)


class BartenderRobot:
    """Actual supplied dual-FR3/O30i assembly with explicit tool attachment priors.

    ``asset_root`` is the prepared ``simulation/assets`` directory. USD assembly
    coordinates are authoritative here; the archived ROS global frame differs.
    Construction loads only geometry/data, and never executes supplied code.
    ``world_from_root`` optionally places the complete assembly in the demo.
    """

    def __init__(self, asset_root, world_from_root=None):
        from pxr import Usd, UsdGeom
        import yaml

        self.asset_root = Path(asset_root).resolve()
        self.world_from_root = _transform(np.eye(4) if world_from_root is None else world_from_root)
        self.arm = _URDFKinematics(self.asset_root / "robot_assets/fr3/ik/fr3_kinematics.urdf")
        self.hands = {}
        self._base, self._mount, self._q, self._hand_q = {}, {}, {}, {}
        self._arm_poses, self._hand_poses = {}, {}
        scene_path = self.asset_root / "work_scene/bartending_dual_o30i_reference.usda"
        stage = Usd.Stage.Open(str(scene_path))
        if stage is None:
            raise ValueError(f"cannot read supplied USD assembly: {scene_path}")
        cache = UsdGeom.XformCache()

        def world_pose(path):
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise ValueError(f"supplied assembly is missing {path}")
            return np.asarray(cache.GetLocalToWorldTransform(prim)).T.copy()

        home_path = (self.asset_root.parents[1] / "hardcode/ros2_ws/src/lychee_fr3_description/config/home_positions.yaml")
        homes = yaml.safe_load(home_path.read_text())["dual_arm_45"]
        self._meshes = []
        for side in ("left", "right"):
            prefix = f"/World/{side}_fr3/fr3"
            self._base[side] = self.world_from_root @ world_pose(f"{prefix}/fr3_link0")
            flange = world_pose(f"{prefix}/fr3_link8")
            hand_root = world_pose(f"/World/{side}_o30i/Geometry/hand_base_link")
            self._mount[side] = np.linalg.inv(flange) @ hand_root
            hand_path = (self.asset_root / f"robot_assets/o30i/upstream/O30/urdf_0803-{side}/src/linkerhand_O30i_{side}.urdf/linkerhand_O30i_{side}-0803.urdf")
            self.hands[side] = _URDFKinematics(hand_path)
            self._hand_q[side] = np.clip(np.zeros(20), self.hands[side].lower, self.hands[side].upper)
            self.set_arm_q(side, [homes[side][f"joint{i}"] for i in range(1, 8)])
            for link_index in range(8):
                link = f"fr3_link{link_index}"
                mesh_path = f"{prefix}/{link}/visuals"
                local = np.linalg.inv(world_pose(f"{prefix}/{link}")) @ world_pose(mesh_path)
                vertices, faces = self._usd_mesh(UsdGeom.Mesh(stage.GetPrimAtPath(mesh_path)), local)
                self._meshes.append(_Mesh(f"bartender_{side}_{link}", vertices, faces, side, link))
            self._load_hand_meshes(side)
        base_prim = stage.GetPrimAtPath("/World/DualArmBase/node_/mesh_")
        vertices, faces = self._usd_mesh(UsdGeom.Mesh(base_prim), world_pose(str(base_prim.GetPath())))
        self._meshes.append(_Mesh("bartender_dual_arm_base", vertices, faces, None, None, color=(0.25, 0.27, 0.29)))

    @staticmethod
    def _usd_mesh(mesh, transform):
        if not mesh or not mesh.GetPrim().IsValid():
            raise ValueError("supplied arm/base visual mesh is missing")
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
        if np.all(counts == 3):
            triangles = indices.reshape(-1, 3)
        else:
            triangles, start = [], 0
            for count in counts:
                polygon = indices[start:start+count]
                triangles.extend((polygon[0], polygon[i], polygon[i+1]) for i in range(1, count-1))
                start += count
            triangles = np.asarray(triangles)
        if (np.linalg.det(transform[:3, :3]) < 0) != (mesh.GetOrientationAttr().Get() == "leftHanded"):
            triangles = triangles[:, ::-1]
        return vertices.astype(np.float32), triangles.astype(np.int32)

    def _load_hand_meshes(self, side):
        import trimesh

        tree = self.hands[side]
        for link in tree.xml.findall("link"):
            for number, visual in enumerate(link.findall("visual")):
                declaration = visual.find("geometry/mesh")
                if declaration is None:
                    raise ValueError("supplied hand visual is not a mesh")
                path = (tree.path.parent / declaration.attrib["filename"]).resolve()
                if not path.is_relative_to(tree.path.parent):
                    raise ValueError("hand visual escapes its prepared asset directory")
                mesh = trimesh.load_mesh(path, process=False)
                scale = np.fromstring(declaration.get("scale", "1 1 1"), sep=" ")
                origin = _origin(visual.find("origin"))
                vertices = (np.asarray(mesh.vertices) * scale) @ origin[:3, :3].T + origin[:3, 3]
                faces = np.asarray(mesh.faces)
                if np.prod(scale) < 0:
                    faces = faces[:, ::-1]
                # The geometry is supplied; neutral display color is a demo choice.
                self._meshes.append(_Mesh(
                    f"bartender_{side}_o30i_{link.attrib['name']}_{number}",
                    vertices.astype(np.float32), faces.astype(np.int32), side,
                    link.attrib["name"], True, (0.20, 0.22, 0.24)))

    def arm_q(self, side):
        return self._q[side].copy()

    def hand_q(self, side):
        return self._hand_q[side].copy()

    def set_arm_q(self, side, q):
        if side not in self.hands:
            raise ValueError("side must be left or right")
        self._q[side] = self.arm.validate_q(q)
        self._arm_poses[side] = {name: self._base[side] @ pose for name, pose in self.arm.forward(q).items()}
        self.set_hand_q(side, self._hand_q[side])

    def set_hand_q(self, side, q):
        self._hand_q[side] = self.hands[side].validate_q(q)
        root = self._arm_poses[side]["fr3_link8"] @ self._mount[side]
        self._hand_poses[side] = {name: root @ pose for name, pose in self.hands[side].forward(q).items()}

    def flange_pose(self, side):
        return self._arm_poses[side]["fr3_link8"].copy()

    def flange_at(self, side, q):
        """Evaluate only the prescribed tool chain without moving the visual robot."""
        return self._base[side] @ self.arm.forward(self.arm.validate_q(q))["fr3_link8"]

    def hand_pose(self, side):
        return self._hand_poses[side][self.hands[side].root].copy()

    def solve_ik(self, side, world_from_tool, flange_from_tool, seed=None,
                 *, position_tolerance_m=0.003, rotation_tolerance_rad=0.03,
                 max_nfev=120, joint_step_limit_rad=None):
        """Solve bounded pose IK without changing state; return measured residuals.

        A failed result must not be presented as a reached target. This checks
        limits and pose error only, not robot/table/self collisions. Caller owns
        trajectory continuity, tool attachment, and scene feasibility checks.
        Optional joint_step_limit_rad intersects the URDF bounds with a box
        around the seed. It bounds the solved step without relaxing pose error;
        None retains the ordinary pose-only solve for other callers.
        """
        desired = _transform(world_from_tool)
        attachment = _transform(flange_from_tool)
        initial = self._q[side] if seed is None else self.arm.validate_q(seed)

        def errors(q):
            pose = self._base[side] @ self.arm.forward(q)["fr3_link8"] @ attachment
            position = pose[:3, 3] - desired[:3, 3]
            rotation = Rotation.from_matrix(pose[:3, :3] @ desired[:3, :3].T).as_rotvec()
            return position, rotation

        def objective(q):
            position, rotation = errors(q)
            return np.concatenate((position, 0.2*rotation))

        lower, upper = self.arm.lower.copy(), self.arm.upper.copy()
        if joint_step_limit_rad is not None:
            limit = float(joint_step_limit_rad)
            if not np.isfinite(limit) or limit <= 0:
                raise ValueError("joint step limit must be finite and positive")
            lower = np.maximum(lower, initial - limit)
            upper = np.minimum(upper, initial + limit)
        result = least_squares(objective, initial, bounds=(lower, upper),
                               max_nfev=max_nfev, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        position, rotation = errors(result.x)
        ep, er = float(np.linalg.norm(position)), float(np.linalg.norm(rotation))
        return IKResult(result.x.copy(), ep, er,
                        ep <= position_tolerance_m and er <= rotation_tolerance_rad)

    def register(self, frontend):
        for mesh in self._meshes:
            frontend.add_mesh(mesh.name, mesh.vertices, mesh.indices, color=mesh.color, solid=True)

    def snapshot(self, frontend):
        for mesh in self._meshes:
            if mesh.side is None:
                pose = self.world_from_root
            elif mesh.hand:
                pose = self._hand_poses[mesh.side][mesh.link]
            else:
                pose = self._arm_poses[mesh.side][mesh.link]
            frontend.update_pose(mesh.name, pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat())
