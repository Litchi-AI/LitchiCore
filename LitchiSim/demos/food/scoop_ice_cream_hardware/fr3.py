"""Spoon adapter and fixed cup on the two arms of the shared FR3 carrier."""

import xml.etree.ElementTree as ET
from functools import cached_property
from pathlib import Path

import numpy as np
import trimesh
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROBOTS = Path(__file__).resolve().parents[3] / "data/runtime/robots"
CARRIER = ROBOTS / "dual_fr3_linker_l20"


def pose(rotation, position=(0, 0, 0)):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = position
    return result


def frame(node):
    q = np.fromstring(node.get("quat", "1 0 0 0"), sep=" ")
    x = np.fromstring(node.get("pos", "0 0 0"), sep=" ")
    return pose(Rotation.from_quat(np.roll(q, -1)).as_matrix(), x)


def mount(base):
    return pose(Rotation.from_quat(base[3:]).as_matrix(), base[:3])


def adapter(spec):
    """Return wrist and optional print frames expressed in the scoop frame."""
    tilt = Rotation.from_euler("x", spec["adapter_tilt_deg"], degrees=True)
    clock = Rotation.from_euler("z", spec["adapter_clock_deg"], degrees=True)
    axes = tilt.as_matrix() @ np.diag([-1, 1, -1])
    flange = pose(axes, spec["bore_center"] - axes[:, 2] * spec["bore_offset"])
    return flange @ pose(clock.as_matrix()), flange @ pose(np.eye(3), (-0.035, -0.035, 0))


def print_mesh(spec, i):
    return trimesh.load_mesh(spec["prints"][i]).apply_scale(0.001)


class MountedArms:
    """Solve left-arm IK once. The two arms share the same seven-joint chain."""

    def __init__(self, cfg, times, targets):
        self.spec = spec = cfg["fr3"]
        self.cup = cfg["receiving_cup"]
        self.attachments = []
        if len(spec["prints"]) not in (0, 3):
            raise ValueError("fr3.prints must be empty or contain two cup jaws and one flange")
        model = ET.parse(CARRIER / "model.collision.xml")
        nodes = [model.find(f'.//body[@name="left_fr3v2_link{i}"]') for i in range(1, 9)]
        self.origins = [frame(n) for n in nodes]
        self.wrist = pose(Rotation.from_euler("z", -45, degrees=True).as_matrix())
        self.lo, self.hi = np.array(
            [np.fromstring(n.find("joint").get("range"), sep=" ") for n in nodes[:-1]]
        ).T
        self.base = mount(spec["left_base"])
        self.carrier = frame(model.find('.//geom[@name="base_link_geom"]'))
        right = np.asarray(spec["cup_joints"])
        if np.any((right < self.lo) | (right > self.hi)):
            raise ValueError("cup arm exceeds its joint limits")
        self.cup_arm = self.chain(right, mount(spec["right_base"]))
        cup_center = self.cup_arm[-1] @ [0.037, 0.0, 0.142, 1.0]
        if np.linalg.norm(cup_center[:3] - self.cup["position"]) > 0.001:
            raise ValueError("cup holder is misaligned with the receiving cup")
        wrist, _ = adapter(spec)
        self.scoop = np.linalg.inv(wrist)
        q = np.asarray(spec["scoop_seed"])
        path = []
        for target in targets:
            q = self.solve(q, target @ wrist)
            path.append(q)
        self.q = CubicSpline(times, path)
        self.end = times[-1]

    def chain(self, q, base):
        frames = [base]
        for offset, c, s in zip(self.origins, np.cos(q), np.sin(q)):
            turn = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
            frames.append(frames[-1] @ offset @ turn)
        return np.array([*frames, frames[-1] @ self.origins[-1] @ self.wrist])

    def solve(self, seed, target):
        def residual(q):
            tip = self.chain(q, self.base)[-1]
            rotation = Rotation.from_matrix(tip[:3, :3] @ target[:3, :3].T)
            return np.r_[tip[:3, 3] - target[:3, 3], 0.22 * rotation.as_rotvec(), (q - seed) * 0.00012]

        def jacobian(q):
            links = self.chain(q, self.base)
            axes = links[1:8, :3, 2]
            radii = links[-1, :3, 3] - links[1:8, :3, 3]
            return np.vstack((np.cross(axes, radii).T, axes.T * 0.22, np.eye(7) * 0.00012))

        fit = least_squares(
            residual,
            np.clip(seed, self.lo + 0.015, self.hi - 0.015),
            jac=jacobian,
            bounds=(self.lo + 0.007, self.hi - 0.007),
            gtol=1e-10,
            max_nfev=55,
        )
        if np.linalg.norm(fit.fun[:6]) > 1e-5:
            raise ValueError("scoop target outside FR3 workspace")
        return fit.x

    def pose(self, t):
        return self.chain(self.q(min(t, self.end)), self.base)[-1] @ self.scoop

    @cached_property
    def parts(self):
        """Read visuals only for a frontend or recording."""
        meshes = CARRIER / "meshes"
        parts = []

        def add(name, mesh, side, link, color=0.82):
            parts.append((name, mesh.vertices, mesh.faces, [color] * 3))
            self.attachments.append((side, link))

        pedestal = trimesh.load_mesh(meshes / "base_link.STL").apply_transform(self.carrier)
        add("carrier", pedestal, 2, 0)
        for i in range(8):
            scene = trimesh.load(meshes / f"fr3v2/visual/link{i}.dae", force="scene", process=False)
            for j, node in enumerate(scene.graph.nodes_geometry):
                matrix, key = scene.graph[node]
                mesh = scene.geometry[key].copy().apply_transform(matrix)
                light = np.mean(mesh.visual.material.main_color[:3]) > 110
                for side in (0, 1):
                    add(f"fr3_{side}_{i}_{j}", mesh, side, i, 0.82 if light else 0.14)

        hand = trimesh.load_mesh(ROBOTS / "franka_panda/meshes/visual/hand.obj", skip_materials=True)
        add("cup_gripper", hand, 1, -1)
        for i, sign in enumerate((1, -1)):
            # Carry each jaw from the gripper slide to the side of the cup.
            slide = trimesh.creation.box([0.016, 0.007, 0.02424])
            slide.apply_translation([0, -sign * 0.028273, 0.070522])
            add(f"cup_slide_{i}", slide, 1, -1, 0.3)
            if self.spec["prints"]:
                # The two print files share their original CAD coordinate system.
                at = [-0.04117144, -0.02665534 + sign * 0.00192576, 0.0996993]
                jaw = print_mesh(self.spec, i).apply_transform(pose(np.eye(3)[:, [1, 2, 0]], at))
            else:
                # Align the inside face with the cup taper at the contact line.
                jaw = trimesh.creation.box([0.018, 0.009, 0.082])
                slope = (self.cup["top_radius"] - self.cup["bottom_radius"]) / self.cup["height"]
                radius = self.cup["bottom_radius"] + (0.037 - jaw.vertices[:, 0]) * slope
                jaw.vertices[:, 1] -= sign * (radius + 0.0045)
                jaw.apply_translation([0, 0, 0.119])
            add(f"cup_finger_{i}", jaw, 1, -1, 0.14)
        return parts

    def visual_poses(self, t):
        if not self.attachments:
            return []
        frames = self.chain(self.q(min(t, self.end)), self.base), self.cup_arm, [np.eye(4)]
        return [frames[side][link] for side, link in self.attachments]
