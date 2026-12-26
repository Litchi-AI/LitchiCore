"""The cell as a Newton model: the shared dual FR3 + Sharpa Wave assembly and the task geometry written as MJCF
(the robot's asset format), loaded with ``newton.ModelBuilder.add_mjcf``.

Newton's MJCF importer compiles the geoms' contype/conaffinity masks and the <exclude> pairs into its own collision
groups and filter pairs; ``ModelIndex`` names the model's bodies, joints and shapes; ``Chain`` is the numpy forward
kinematics of one serial path (the IK's inner loop).
"""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import newton

TCP_OFFSET = 0.0695   # m, palm frame (hand_C_MC) to the tool centre point along its z axis (glue_two_boards)
FR3_SPEED = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])   # rad/s, FR3 datasheet


def vec(values) -> str:
    return " ".join(f"{float(x):.12g}" for x in values)


def _hydrated(path: Path) -> Path:
    with path.open("rb") as stream:
        if stream.readline().startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"Git LFS pointer is not fetched: {path}")
    return path


def servo_gains(name: str) -> tuple[float, float, float]:
    """The shared assembly's joint position servos (kp N m/rad, kv N m s/rad, torque limit N m), as
    ``litchisim.engine.robot.dynamic_dual_sharpa`` defines them for every demo on this robot."""
    if "fr3" in name:
        return (220.0, 28.0, 87.0) if int(name[-1]) <= 4 else (70.0, 5.0, 12.0)
    return (2.0, 0.07, 1.0) if name.endswith(("_IP", "_PIP", "_DIP")) else (5.0, 0.22, 3.0)


def place_mounts(world: ET.Element, mounts: dict) -> None:
    """Put the carrier and the arm bases at the configured source mounts (the support box moves with the base)."""
    old_base = np.fromstring(world.find('.//body[@name="base_link"]').get("pos"), sep=" ")
    world.find('body[@name="support_box"]').set("pos", vec(np.asarray(mounts["base_link"]["pos"]) - old_base))
    for name, mount in mounts.items():
        body = world.find(f'.//body[@name="{name}"]')
        body.set("pos", vec(mount["pos"]))
        body.set("quat", vec(np.asarray(mount["quat_xyzw"])[[3, 0, 1, 2]]))


def build_robot_xml(demos: Path, add_scene=None, keep_visual: bool = False) -> ET.Element:
    """The fixed dual-arm MJCF of ``dynamic_dual_sharpa.build_robot`` (same assets, mounts, hands and excludes);
    ``add_scene(root)`` appends the task geometry. ``keep_visual`` keeps the hands' visual-only geoms (render)."""
    demos_root = Path(demos).resolve()
    assets = demos_root.parent / "data/runtime"
    carrier = _hydrated(assets / "robots/dual_fr3_linker_l20/model.collision.xml")
    left = _hydrated(assets / "robots/sharpa_wave_official/wave_01/left_sharpa_wave/left_sharpa_wave_with_flange.xml")
    right = demos_root / "household/courier_bag/mjcf/right_sharpa_wave_with_flange.xml"
    root = ET.parse(carrier).getroot()
    world, asset, contact = (root.find(k) for k in ("worldbody", "asset", "contact"))
    for k in ("actuator", "equality", "keyframe"):
        root.remove(root.find(k))
    root.find("default/geom").set("friction", "0.8 0.003 0.0001")
    for side, source in [("left", left), ("right", right)]:
        mount = world.find(f'.//body[@name="{side}_fr3v2_link8"]')
        for child in list(mount):
            mount.remove(child)
        hand = ET.parse(source).getroot()
        palm = hand.find("worldbody/body")
        palm.set("quat", "0 0 0 1")
        mount.append(palm)
        if side == "left":
            root.find("default").extend(hand.findall("default/default"))
        for mesh in hand.findall("asset/mesh"):
            name = mesh.get("name")
            file = left.parent / "meshes" / mesh.get("file")
            if side == "right":
                candidate = assets / "sharpa_scissors/right_sharpa_wave/meshes" / mesh.get("file")
                if candidate.exists():
                    file = candidate
            mesh.set("file", str(file))
            mesh.set("name", side + "_" + name)
            asset.append(mesh)
        for geom in palm.iter("geom"):
            if "mesh" in geom.attrib:
                geom.set("mesh", side + "_" + geom.get("mesh"))
                if "elastomer" in geom.get("mesh"):
                    geom.set("friction", "1.05 0.004 0.0001")
            if "name" in geom.attrib and not geom.get("name").startswith(side):
                geom.set("name", side + "_" + geom.get("name"))
        contact.extend(hand.findall("contact/exclude"))
        ET.SubElement(contact, "exclude", body1=side + "_thumb_DP", body2=side + "_index_DP")
    for body in world.iter("body"):
        for child in body.findall("body"):
            ET.SubElement(contact, "exclude", body1=body.get("name"), body2=child.get("name"))
    bodies = {body.get("name") for body in world.iter("body")}
    seen = set()
    for exclude in list(contact):
        pair = tuple(sorted([exclude.get("body1"), exclude.get("body2")]))
        if not set(pair) <= bodies or pair in seen:
            contact.remove(exclude)
        seen.add(pair)
    for body in world.iter("body"):
        for geom in list(body.findall("geom")):
            if geom.get("contype") == "0" and geom.get("conaffinity") == "0" and not keep_visual:
                body.remove(geom)
    used = {geom.get("mesh") for geom in world.iter("geom")}
    for mesh in list(asset):
        if mesh.get("name") not in used:
            asset.remove(mesh)
        else:
            mesh.set("file", str(_hydrated(carrier.parent / mesh.get("file"))))
    if add_scene is not None:
        add_scene(root)
    return root


class ModelIndex:
    """Names (the last component of Newton's hierarchical labels) to body, joint and shape indices."""

    def __init__(self, model: newton.Model):
        def table(labels):
            out, dup = {}, set()
            for i, label in enumerate(labels):
                key = str(label).split("/")[-1]
                if key in out:
                    dup.add(key)
                out[key] = i
            for key in dup:
                del out[key]
            return out
        self.body = table(model.body_label)
        self.joint = table(model.joint_label)
        self.shape = table(model.shape_label)
        self.body_name = {i: k for k, i in self.body.items()}
        self.shape_name = {i: k for k, i in self.shape.items()}
        self.q_start = model.joint_q_start.numpy()
        self.qd_start = model.joint_qd_start.numpy()


def build_model(xml: str, device=None) -> tuple[newton.Model, ModelIndex]:
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_mjcf(xml, collapse_fixed_joints=False, mesh_maxhullvert=1 << 20)
    mass = np.array(builder.body_mass, np.float64)
    inertia = np.array(builder.body_inertia, np.float64).reshape(-1, 3, 3)
    model = builder.finalize(device=device)
    # Newton's inertia validation floors principal moments at 1e-6 kg m^2, a million times a 0.8 mm wire link's:
    # put the authored (or mesh-computed) values back
    inv = np.zeros_like(inertia)
    has = mass > 0
    inv[has] = np.linalg.inv(inertia[has])
    model.body_mass.assign(mass.astype(np.float32))
    model.body_inv_mass.assign(np.where(has, 1.0 / np.where(has, mass, 1.0), 0.0).astype(np.float32))
    model.body_inertia.assign(inertia.astype(np.float32))
    model.body_inv_inertia.assign(inv.astype(np.float32))
    return model, ModelIndex(model)


def descendants(model: newton.Model, joints) -> np.ndarray:
    """Bodies moved by any of ``joints`` (their children and everything below)."""
    parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
    moved = set(int(child[j]) for j in joints)
    changed = True
    while changed:
        changed = False
        for p, c in zip(parent, child):
            if p in moved and c not in moved:
                moved.add(int(c))
                changed = True
    return np.array(sorted(moved), int)


def contact_pairs(model: newton.Model, dynamic_bodies) -> np.ndarray:
    """Newton's candidate shape pairs (MJCF masks, excludes, parent filtering) that involve a moving part."""
    pairs = model.shape_contact_pairs.numpy()[: int(model.shape_contact_pair_count)]
    body = model.shape_body.numpy()
    dyn = np.zeros(model.body_count + 1, bool)
    dyn[np.asarray(dynamic_bodies, int)] = True
    keep = dyn[body[pairs[:, 0]]] | dyn[body[pairs[:, 1]]]
    return pairs[keep]


def pose_matrix(x) -> np.ndarray:
    """4x4 of a Newton transform (x, y, z, qx, qy, qz, qw)."""
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(x[3:7]).as_matrix()
    m[:3, 3] = x[:3]
    return m


class Chain:
    """Numpy forward kinematics from the world to ``body`` through fixed and revolute joints:
    X_child = X_parent X_p R(axis, q) X_c^-1 (Newton's joint convention)."""

    def __init__(self, model: newton.Model, body: int):
        parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
        jt, axis = model.joint_type.numpy(), model.joint_axis.numpy()
        xp, xc = model.joint_X_p.numpy(), model.joint_X_c.numpy()
        q_start, qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        joint_of = {int(c): j for j, c in enumerate(child)}
        path, b = [], body
        while b >= 0:
            j = joint_of[b]
            path.append(j)
            b = int(parent[j])
        path.reverse()
        # fold the fixed transforms: pose = A_0 R(q_0) A_1 R(q_1) ... A_n
        self.fixed, self.axes, self.coords = [], [], []
        acc = np.eye(4)
        for j in path:
            acc = acc @ pose_matrix(xp[j])
            if jt[j] == int(newton.JointType.REVOLUTE):
                self.fixed.append(acc)
                a = np.asarray(axis[qd_start[j]], float)
                self.axes.append(a / np.linalg.norm(a))
                self.coords.append(int(q_start[j]))
                acc = np.eye(4)
            elif jt[j] != int(newton.JointType.FIXED):
                raise ValueError(f"chain joint {j}: type {jt[j]}")
            acc = acc @ np.linalg.inv(pose_matrix(xc[j]))
        self.fixed.append(acc)
        self.coords = np.array(self.coords, int)
        k = np.array([[[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]] for a in self.axes])
        self.K, self.K2 = k, k @ k

    def pose(self, q: np.ndarray, with_axes: bool = False):
        """4x4 world pose of the body for joint coordinates ``q`` (full coordinate vector); with_axes also returns
        the hinges' world axes and origins (n, 3) each."""
        m = self.fixed[0].copy()
        th = q[self.coords]
        s, c = np.sin(th), 1.0 - np.cos(th)
        axes, origins = [], []
        for i in range(len(self.coords)):
            if with_axes:
                axes.append(m[:3, :3] @ self.axes[i])
                origins.append(m[:3, 3].copy())
            r = np.eye(4)
            r[:3, :3] += s[i] * self.K[i] + c[i] * self.K2[i]
            m = m @ r @ self.fixed[i + 1]
        if with_axes:
            return m, np.array(axes), np.array(origins)
        return m
