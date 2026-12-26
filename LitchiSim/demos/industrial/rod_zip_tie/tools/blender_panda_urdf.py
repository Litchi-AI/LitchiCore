from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import bpy
import numpy as np
from mathutils import Matrix, Vector


ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
EE_LINK = "panda_grasptarget"


@dataclass(frozen=True)
class JointDef:
    name: str
    parent: str
    child: str
    joint_type: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    mimic: str | None


@dataclass(frozen=True)
class VisualDef:
    link: str
    transform: np.ndarray
    mesh_path: Path


@dataclass(frozen=True)
class CollisionDef:
    link: str
    transform: np.ndarray
    mesh_path: Path


def transform_from_xyz_yaw(xyz: list[float] | tuple[float, float, float], yaw: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    T[:3, :3] = np.asarray([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


class PandaURDF:
    def __init__(self, urdf_path: Path):
        self.urdf_path = urdf_path
        self.asset_root = urdf_path.parent
        self.joints: dict[str, JointDef] = {}
        self.children: dict[str, list[JointDef]] = {}
        self.visuals: list[VisualDef] = []
        self.collisions: list[CollisionDef] = []
        self.base_link = "panda_link0"
        self.lower = np.asarray([-2.9671, -1.8326, -2.9671, -3.1416, -2.9671, -0.0873, -2.9671])
        self.upper = np.asarray([2.9671, 1.8326, 2.9671, 0.0, 2.9671, 3.8223, 2.9671])
        self._parse()

    def _parse(self) -> None:
        root = ET.parse(self.urdf_path).getroot()
        link_names = {link.get("name", "") for link in root.findall("link")}
        child_links: set[str] = set()

        for link in root.findall("link"):
            link_name = link.get("name", "")
            for visual in link.findall("visual"):
                mesh = visual.find("geometry/mesh")
                if mesh is None or mesh.get("filename") is None:
                    continue
                self.visuals.append(VisualDef(
                    link=link_name,
                    transform=_origin_matrix(visual.find("origin")),
                    mesh_path=_resolve_mesh(mesh.get("filename", ""), self.asset_root),
                ))
            for collision in link.findall("collision"):
                mesh = collision.find("geometry/mesh")
                if mesh is None or mesh.get("filename") is None:
                    continue
                self._append_collision_if_not_duplicate(
                    link_name,
                    _origin_matrix(collision.find("origin")),
                    _resolve_mesh(mesh.get("filename", ""), self.asset_root),
                )

        for joint in root.findall("joint"):
            parent_node = joint.find("parent")
            child_node = joint.find("child")
            if parent_node is None or child_node is None:
                continue
            limit = joint.find("limit")
            mimic = joint.find("mimic")
            joint_def = JointDef(
                name=joint.get("name", ""),
                parent=parent_node.get("link", ""),
                child=child_node.get("link", ""),
                joint_type=joint.get("type", "fixed"),
                origin=_origin_matrix(joint.find("origin")),
                axis=_parse_vec(joint.find("axis").get("xyz") if joint.find("axis") is not None else None),
                lower=float(limit.get("lower", "0.0")) if limit is not None else 0.0,
                upper=float(limit.get("upper", "0.0")) if limit is not None else 0.0,
                mimic=mimic.get("joint") if mimic is not None else None,
            )
            self.joints[joint_def.name] = joint_def
            self.children.setdefault(joint_def.parent, []).append(joint_def)
            child_links.add(joint_def.child)

        roots = sorted(link_names - child_links)
        if roots:
            self.base_link = roots[0]
        for i, name in enumerate(ARM_JOINTS):
            if name in self.joints:
                self.lower[i] = self.joints[name].lower
                self.upper[i] = self.joints[name].upper

    def fk(self, q_arm: np.ndarray, finger_q: float, base_transform: np.ndarray) -> dict[str, np.ndarray]:
        joint_values = {name: float(q_arm[i]) for i, name in enumerate(ARM_JOINTS)}
        joint_values["panda_finger_joint1"] = float(finger_q)
        joint_values["panda_finger_joint2"] = float(finger_q)

        link_tf = {self.base_link: np.asarray(base_transform, dtype=np.float64)}
        stack = [self.base_link]
        while stack:
            parent = stack.pop()
            for joint in self.children.get(parent, []):
                value = joint_values.get(joint.mimic or joint.name, 0.0)
                link_tf[joint.child] = link_tf[parent] @ joint.origin @ _joint_motion(joint, value)
                stack.append(joint.child)
        return link_tf

    def ee_pos(self, q_arm: np.ndarray, finger_q: float, base_transform: np.ndarray) -> np.ndarray:
        link_tf = self.fk(q_arm, finger_q, base_transform)
        return np.asarray(link_tf[EE_LINK][:3, 3], dtype=np.float64)

    def _append_collision_if_not_duplicate(
        self,
        link: str,
        transform: np.ndarray,
        mesh_path: Path,
    ) -> None:
        for existing in self.collisions:
            if existing.link == link and existing.mesh_path == mesh_path:
                return
        self.collisions.append(CollisionDef(
            link=link,
            transform=transform,
            mesh_path=mesh_path,
        ))


class PandaArmVisual:
    def __init__(
        self,
        name: str,
        urdf: PandaURDF,
        base_transform: np.ndarray,
        material_for_link: Callable[[str], bpy.types.Material],
    ) -> None:
        self.name = name
        self.urdf = urdf
        self.base_transform = np.asarray(base_transform, dtype=np.float64)
        self._objects: list[tuple[bpy.types.Object, VisualDef]] = []
        self._import_visuals(material_for_link)

    def _import_visuals(self, material_for_link: Callable[[str], bpy.types.Material]) -> None:
        for visual in self.urdf.visuals:
            if not visual.mesh_path.exists():
                print(f"missing Panda mesh: {visual.mesh_path}")
                continue
            for obj in _import_obj(visual.mesh_path):
                obj.name = f"{self.name}_{visual.link}_{visual.mesh_path.stem}"
                obj.data.materials.clear()
                obj.data.materials.append(material_for_link(visual.link))
                obj.modifiers.new(name="weighted_normals", type="WEIGHTED_NORMAL")
                self._objects.append((obj, visual))

    def set_pose(self, q_arm: np.ndarray, finger_q: float) -> None:
        link_tf = self.urdf.fk(q_arm, finger_q, self.base_transform)
        for obj, visual in self._objects:
            obj.matrix_world = _to_blender_matrix(link_tf[visual.link] @ visual.transform)


class PandaArmCollision:
    def __init__(
        self,
        name: str,
        urdf: PandaURDF,
        base_transform: np.ndarray,
        material_for_link: Callable[[str], bpy.types.Material],
        *,
        link_filter: Callable[[str], bool] | None = None,
    ) -> None:
        self.name = name
        self.urdf = urdf
        self.base_transform = np.asarray(base_transform, dtype=np.float64)
        self._objects: list[tuple[bpy.types.Object, CollisionDef]] = []
        self._filter = link_filter
        self._import_collisions(material_for_link)

    def _import_collisions(self, material_for_link: Callable[[str], bpy.types.Material]) -> None:
        for collision in self.urdf.collisions:
            if self._filter is not None and not self._filter(collision.link):
                continue
            if not collision.mesh_path.exists():
                print(f"missing Panda collision mesh: {collision.mesh_path}")
                continue
            for obj in _import_obj(collision.mesh_path):
                obj.name = f"{self.name}_{collision.link}_{collision.mesh_path.stem}_collision"
                obj.data.materials.clear()
                obj.data.materials.append(material_for_link(collision.link))
                obj.modifiers.new(name="weighted_normals", type="WEIGHTED_NORMAL")
                self._objects.append((obj, collision))

    def set_pose(self, q_arm: np.ndarray, finger_q: float) -> None:
        link_tf = self.urdf.fk(q_arm, finger_q, self.base_transform)
        for obj, collision in self._objects:
            obj.matrix_world = _to_blender_matrix(link_tf[collision.link] @ collision.transform)


def solve_ik_trajectory(
    urdf: PandaURDF,
    targets: np.ndarray,
    finger_q: np.ndarray,
    base_transform: np.ndarray,
    rest_q: np.ndarray,
) -> np.ndarray:
    q = np.asarray(rest_q, dtype=np.float64).copy()
    qs = np.empty((targets.shape[0], 7), dtype=np.float32)
    for i, target in enumerate(np.asarray(targets, dtype=np.float64)):
        q = _solve_ik_position(urdf, target, float(finger_q[i]), base_transform, q, rest_q)
        qs[i] = q.astype(np.float32)
    return qs


def _solve_ik_position(
    urdf: PandaURDF,
    target: np.ndarray,
    finger_q: float,
    base_transform: np.ndarray,
    q_start: np.ndarray,
    rest_q: np.ndarray,
) -> np.ndarray:
    q = np.asarray(q_start, dtype=np.float64).copy()
    rest_q = np.asarray(rest_q, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    eps = 1.0e-4
    damping = 3.5e-2
    for _ in range(72):
        p = urdf.ee_pos(q, finger_q, base_transform)
        err = target - p
        if float(np.linalg.norm(err)) < 3.0e-3:
            break
        J = np.empty((3, 7), dtype=np.float64)
        for j in range(7):
            qp = q.copy()
            qp[j] += eps
            J[:, j] = (urdf.ee_pos(qp, finger_q, base_transform) - p) / eps
        JJt = J @ J.T + (damping * damping) * np.eye(3)
        dq = J.T @ np.linalg.solve(JJt, err)
        dq += 1.5e-2 * (rest_q - q)
        max_step = max(float(np.max(np.abs(dq))), 1.0e-8)
        if max_step > 0.18:
            dq *= 0.18 / max_step
        q = np.clip(q + dq, urdf.lower, urdf.upper)
    return q


def material_name_for_link(link_name: str) -> str:
    if "finger" in link_name:
        return "finger"
    if "hand" in link_name:
        return "hand"
    if link_name in {"panda_link0", "panda_link7", "panda_link8"}:
        return "dark"
    if link_name in {"panda_link4", "panda_link6"}:
        return "gray"
    return "white"


def _parse_vec(text: str | None) -> np.ndarray:
    if not text:
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    vals = np.asarray([float(v) for v in text.split()], dtype=np.float64)
    norm = float(np.linalg.norm(vals))
    return vals / norm if norm > 0.0 else np.asarray([0.0, 0.0, 1.0], dtype=np.float64)


def _origin_matrix(node: ET.Element | None) -> np.ndarray:
    xyz = _vec3(node.get("xyz") if node is not None else None, default=(0.0, 0.0, 0.0))
    rpy = _vec3(node.get("rpy") if node is not None else None, default=(0.0, 0.0, 0.0))
    return _translation(xyz) @ _rot_z(rpy[2]) @ _rot_y(rpy[1]) @ _rot_x(rpy[0])


def _joint_motion(joint: JointDef, q: float) -> np.ndarray:
    if joint.joint_type in {"fixed", "floating", "planar"}:
        return np.eye(4, dtype=np.float64)
    if joint.joint_type == "prismatic":
        return _translation(joint.axis * float(q))
    return _axis_angle(joint.axis, float(q))


def _resolve_mesh(filename: str, asset_root: Path) -> Path:
    if filename.startswith("package://"):
        return asset_root / filename.removeprefix("package://")
    return (asset_root / filename).resolve()


def _import_obj(path: Path) -> list[bpy.types.Object]:
    before = set(bpy.context.scene.objects)
    if hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(filepath=str(path))
    else:
        bpy.ops.import_scene.obj(filepath=str(path))
    after = set(bpy.context.scene.objects)
    return [obj for obj in after - before if obj.type == "MESH"]


def _vec3(text: str | None, *, default: tuple[float, float, float]) -> np.ndarray:
    if not text:
        return np.asarray(default, dtype=np.float64)
    return np.asarray([float(v) for v in text.split()], dtype=np.float64)


def _translation(v: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(v, dtype=np.float64)
    return T


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(float(a)), math.sin(float(a))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
    return T


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(float(a)), math.sin(float(a))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
    return T


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(float(a)), math.sin(float(a))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    return T


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis /= max(float(np.linalg.norm(axis)), 1.0e-8)
    x, y, z = axis
    c, s = math.cos(float(angle)), math.sin(float(angle))
    C = 1.0 - c
    R = np.asarray([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    return T


def _to_blender_matrix(T: np.ndarray) -> Matrix:
    return Matrix(tuple(tuple(float(v) for v in row) for row in T))
