"""Pure NumPy Panda URDF kinematics shared by rope manipulation demos."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
EE_LINK = "panda_grasptarget"
GRIP_LINKS = ("panda_leftfinger", "panda_rightfinger")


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
class CollisionDef:
    link: str
    transform: np.ndarray
    mesh_path: Path


class PandaURDF:
    def __init__(self, urdf_path: str | Path):
        self.urdf_path = Path(urdf_path)
        self.asset_root = self.urdf_path.parent
        self.joints: dict[str, JointDef] = {}
        self.children: dict[str, list[JointDef]] = {}
        self.collisions: list[CollisionDef] = []
        self.base_link = "panda_link0"
        self.lower = np.asarray(
            [-2.9671, -1.8326, -2.9671, -3.1416, -2.9671, -0.0873, -2.9671],
            dtype=np.float64,
        )
        self.upper = np.asarray(
            [2.9671, 1.8326, 2.9671, 0.0, 2.9671, 3.8223, 2.9671], dtype=np.float64
        )
        self._parse()

    def _parse(self) -> None:
        root = ET.parse(self.urdf_path).getroot()
        link_names = {link.get("name", "") for link in root.findall("link")}
        child_links: set[str] = set()

        for link in root.findall("link"):
            link_name = link.get("name", "")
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
                axis=_parse_axis(
                    joint.find("axis").get("xyz")
                    if joint.find("axis") is not None
                    else None
                ),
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

    def fk(
        self, q_arm: np.ndarray, finger_q: float, base_transform: np.ndarray
    ) -> dict[str, np.ndarray]:
        q_arm = np.asarray(q_arm, dtype=np.float64).reshape(7)
        joint_values = {name: float(q_arm[i]) for i, name in enumerate(ARM_JOINTS)}
        joint_values["panda_finger_joint1"] = float(finger_q)
        joint_values["panda_finger_joint2"] = float(finger_q)

        link_tf = {self.base_link: np.asarray(base_transform, dtype=np.float64)}
        stack = [self.base_link]
        while stack:
            parent = stack.pop()
            for joint in self.children.get(parent, []):
                value = joint_values.get(joint.mimic or joint.name, 0.0)
                link_tf[joint.child] = (
                    link_tf[parent] @ joint.origin @ _joint_motion(joint, value)
                )
                stack.append(joint.child)
        return link_tf

    def ee_pos(
        self, q_arm: np.ndarray, finger_q: float, base_transform: np.ndarray
    ) -> np.ndarray:
        link_tf = self.fk(q_arm, finger_q, base_transform)
        return np.asarray(link_tf[EE_LINK][:3, 3], dtype=np.float64)

    def grip_center_pos(
        self, q_arm: np.ndarray, finger_q: float, base_transform: np.ndarray
    ) -> np.ndarray:
        link_tf = self.fk(q_arm, finger_q, base_transform)
        if all(name in link_tf for name in GRIP_LINKS):
            return 0.5 * (link_tf[GRIP_LINKS[0]][:3, 3] + link_tf[GRIP_LINKS[1]][:3, 3])
        return np.asarray(link_tf[EE_LINK][:3, 3], dtype=np.float64)

    def _append_collision_if_not_duplicate(
        self, link: str, transform: np.ndarray, mesh_path: Path
    ) -> None:
        for existing in self.collisions:
            if existing.link == link and existing.mesh_path == mesh_path:
                return
        self.collisions.append(
            CollisionDef(link=link, transform=transform, mesh_path=mesh_path)
        )


def transform_from_xyz_yaw(
    xyz: list[float] | tuple[float, float, float], yaw: float
) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    t[:3, :3] = np.asarray(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    t[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return t


def solve_ik_trajectory(
    urdf: PandaURDF,
    targets: np.ndarray,
    finger_q: np.ndarray,
    base_transform: np.ndarray,
    rest_q: np.ndarray,
    *,
    iterations: int = 72,
) -> np.ndarray:
    q = np.asarray(rest_q, dtype=np.float64).copy()
    targets = np.asarray(targets, dtype=np.float64)
    finger_q = np.asarray(finger_q, dtype=np.float64).reshape(-1)
    qs = np.empty((targets.shape[0], 7), dtype=np.float32)
    for i, target in enumerate(targets):
        q = _solve_ik_position(
            urdf,
            target,
            float(finger_q[i]),
            base_transform,
            q,
            rest_q,
            iterations=iterations,
        )
        qs[i] = q.astype(np.float32)
    return qs


def matrix_to_quat_xyzw(mat: np.ndarray) -> np.ndarray:
    r = np.asarray(mat, dtype=np.float64)[:3, :3]
    tr = float(np.trace(r))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.asarray([x, y, z, w], dtype=np.float32)
    n = float(np.linalg.norm(q))
    return q / n if n > 0.0 else np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def load_obj_vertices(path: str | Path) -> np.ndarray:
    verts: list[list[float]] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.asarray(verts, dtype=np.float64)


def apply_transform(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    return pts @ transform[:3, :3].T + transform[:3, 3]


def _solve_ik_position(
    urdf: PandaURDF,
    target: np.ndarray,
    finger_q: float,
    base_transform: np.ndarray,
    q_start: np.ndarray,
    rest_q: np.ndarray,
    *,
    iterations: int,
) -> np.ndarray:
    q = np.asarray(q_start, dtype=np.float64).copy()
    rest_q = np.asarray(rest_q, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    eps = 1.0e-4
    damping = 3.5e-2
    for _ in range(int(iterations)):
        p = urdf.grip_center_pos(q, finger_q, base_transform)
        err = target - p
        if float(np.linalg.norm(err)) < 3.0e-3:
            break
        j = np.empty((3, 7), dtype=np.float64)
        for col in range(7):
            qp = q.copy()
            qp[col] += eps
            j[:, col] = (urdf.grip_center_pos(qp, finger_q, base_transform) - p) / eps
        jjt = j @ j.T + (damping * damping) * np.eye(3)
        dq = j.T @ np.linalg.solve(jjt, err)
        dq += 1.5e-2 * (rest_q - q)
        max_step = max(float(np.max(np.abs(dq))), 1.0e-8)
        if max_step > 0.18:
            dq *= 0.18 / max_step
        q = np.clip(q + dq, urdf.lower, urdf.upper)
    return q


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


def _parse_axis(text: str | None) -> np.ndarray:
    if not text:
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    vals = np.asarray([float(v) for v in text.split()], dtype=np.float64)
    norm = float(np.linalg.norm(vals))
    return vals / norm if norm > 0.0 else np.asarray([0.0, 0.0, 1.0], dtype=np.float64)


def _vec3(text: str | None, *, default: tuple[float, float, float]) -> np.ndarray:
    if not text:
        return np.asarray(default, dtype=np.float64)
    return np.asarray([float(v) for v in text.split()], dtype=np.float64)


def _translation(v: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, 3] = np.asarray(v, dtype=np.float64)
    return t


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(float(a)), math.sin(float(a))
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = np.asarray(
        [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64
    )
    return t


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(float(a)), math.sin(float(a))
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = np.asarray(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64
    )
    return t


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(float(a)), math.sin(float(a))
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = np.asarray(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    return t


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(axis))
    if n <= 1.0e-12:
        axis = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        axis = axis / n
    x, y, z = axis
    c, s = math.cos(float(angle)), math.sin(float(angle))
    c1 = 1.0 - c
    r = np.asarray(
        [
            [c + x * x * c1, x * y * c1 - z * s, x * z * c1 + y * s],
            [y * x * c1 + z * s, c + y * y * c1, y * z * c1 - x * s],
            [z * x * c1 - y * s, z * y * c1 + x * s, c + z * z * c1],
        ],
        dtype=np.float64,
    )
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = r
    return t
