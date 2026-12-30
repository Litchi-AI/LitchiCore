"""The two robot hands that squeeze the lychee open: grips, arm motion and the collision meshes' poses.

The shared dual FR3 + Sharpa Wave assembly, posed by forward kinematics of its Newton model. Both hands take the fruit
the way people do: thumbs on the robot's side, index and middle fingers on the far side, the pads on opposite sides of the grip.
A grip is solved for an arm and its hand together (pads on their points of the fruit, pad normals into it, every other
part clear of the fruit and of the other hand, joints near a relaxed posture). In the default motion the fingers
squeeze with both palms still, then the upper hand relaxes and lifts away.

Fruit frame: x to the right half (the robot's right), y away from the robot, z towards the crown.
"""
from __future__ import annotations

from copy import copy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[3]
SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
MIRROR = np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])     # an arm's joints on the other side of the robot


def ease(u):
    u = np.clip(u, 0.0, 1.0)
    return u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)


def _matrix(x):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(x[3:7]).as_matrix()
    m[:3, 3] = x[:3]
    return m


def pose_vectors(m):
    m = np.asarray(m)
    q = Rotation.from_matrix(m[..., :3, :3].reshape(-1, 3, 3)).as_quat().reshape(m.shape[:-2] + (4,))
    return np.concatenate([m[..., :3, 3], q], axis=-1)


class Robot:
    """Batched numpy forward kinematics of the assembly, and its collision meshes."""

    def __init__(self, mounts: dict):
        import newton
        from demos.industrial.wrap_and_solder_wire_leads.model import build_model, build_robot_xml, place_mounts

        xml = build_robot_xml(ROOT / "demos")
        place_mounts(xml.find("worldbody"), mounts)
        self.model, self.index = model, index = build_model(ET.tostring(xml, encoding="unicode"), device="cpu")
        parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
        kind, axis = model.joint_type.numpy(), model.joint_axis.numpy()
        xp, xc = model.joint_X_p.numpy(), model.joint_X_c.numpy()
        qs, ds = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        revolute = int(newton.JointType.REVOLUTE)
        self.tree = []
        for j in range(len(child)):
            a = None
            if kind[j] == revolute:
                a = axis[ds[j]] / np.linalg.norm(axis[ds[j]])
                k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                a = (int(qs[j]), k, k @ k)
            self.tree.append((int(parent[j]), int(child[j]), _matrix(xp[j]), np.linalg.inv(_matrix(xc[j])), a))
        self.n, self.bodies = int(model.joint_coord_count), int(model.body_count)
        lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
        self.lower, self.upper = np.zeros(self.n), np.zeros(self.n)
        self.names = [""] * self.n
        for name, j in index.joint.items():
            if kind[j] == revolute:
                self.lower[qs[j]], self.upper[qs[j]] = lower[ds[j]], upper[ds[j]]
                self.names[qs[j]] = name
        self.arm = {s: np.array([self.names.index(f"{s}_fr3v2_joint{i}") for i in range(1, 8)]) for s in SIDES}
        self.hand = {s: np.array([i for i, n in enumerate(self.names) if n.startswith(s) and "fr3" not in n])
                     for s in SIDES}
        self.palm = {s: index.body[f"{s}_hand_C_MC"] for s in SIDES}
        self.solids = []            # (name, side, body, vertices and faces in the body frame)
        shape_body, shape_x = model.shape_body.numpy(), model.shape_transform.numpy()
        shape_scale = model.shape_scale.numpy()
        for shape in range(int(model.shape_count)):
            body, source = int(shape_body[shape]), model.shape_source[shape]
            if body < 0 or source is None or not hasattr(source, "vertices"):
                continue
            name = index.shape_name.get(shape, f"shape_{shape}")
            body_name = index.body_name.get(body, "")
            side = next((s for s in SIDES if body_name.startswith(s)), None)
            if side is None or "fr3" in body_name:
                continue
            m = _matrix(shape_x[shape])
            v = np.asarray(source.vertices, float) * shape_scale[shape]
            self.solids.append((name, side, body, v @ m[:3, :3].T + m[:3, 3], np.asarray(source.indices).reshape(-1, 3)))
        self.pads = {}              # (side, finger): the pad's contact point and outward normal in its link's frame
        for side in SIDES:
            for finger in FINGERS:
                skin = next(s for s in self.solids if s[0].startswith(f"{side}_{finger}_elastomer"))
                bone = next(s for s in self.solids if s[1] == side and s[2] == skin[2] and s is not skin)
                normal = skin[3].mean(axis=0) - bone[3].mean(axis=0)
                normal /= np.linalg.norm(normal)
                along = (skin[3] - skin[3].mean(axis=0)) @ normal
                self.pads[side, finger] = (skin[2], skin[3][along > along.max() - 4.0e-4].mean(axis=0), normal)

    def fk(self, q):
        """(B, bodies, 4, 4) world poses for joint coordinates (B, n)."""
        q = np.atleast_2d(q)
        x = np.empty((len(q), self.bodies, 4, 4))
        for parent, child, before, after, axis in self.tree:
            m = before if parent < 0 else x[:, parent] @ before
            if axis is not None:
                coordinate, k, k2 = axis
                r = np.tile(np.eye(4), (len(q), 1, 1))
                angle = q[:, coordinate, None, None]
                r[:, :3, :3] += np.sin(angle) * k + (1.0 - np.cos(angle)) * k2
                m = m @ r
            x[:, child] = m @ after
        return x

    def solve(self, residual, q, free, margin=0.04, **options):
        """Least squares on the poses: ``residual(q, x)`` of a batch, over the joints ``free`` within their limits."""
        low, high = self.lower[free] + margin, self.upper[free] - margin

        def full(z):
            out = np.tile(q, (len(z), 1))
            out[:, free] = z
            return out

        def value(z):
            f = full(z[None])
            return residual(f, self.fk(f))[0]

        def jacobian(z):
            step = 1.0e-5
            f = full(np.concatenate([z[None], z + step * np.eye(len(z))]))
            r = residual(f, self.fk(f))
            return ((r[1:] - r[0]) / step).T

        found = least_squares(value, np.clip(q[free], low + 1e-6, high - 1e-6), jacobian, bounds=(low, high), **options)
        return full(found.x[None])[0], found


class Grips:
    """The hands' postures on the fruit: ``at`` is the fruit's centre in the world, ``radius`` its outer radius by
    direction in its own frame."""

    def __init__(self, robot: Robot, radius, config: dict):
        self.robot, self.radius, self.c = robot, radius, config
        work = Rotation.from_matrix(np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
        # Tilt the line joining the hands about the thumb-to-index axis. A positive
        # angle raises the right grip. Fruit orientation and gravity are independent.
        tilt = Rotation.from_euler("y", -float(config["grip"].get("tilt_deg", 0)), degrees=True)
        yaw = Rotation.from_euler("z", float(config["fruit"].get("yaw_deg", 0)), degrees=True)
        self.R = work * yaw
        self.grip_frame = work * tilt
        grip_from_fruit = tilt.inv() * yaw
        self.fruit_from_grip = grip_from_fruit.inv()
        self.grip_x = grip_from_fruit.as_matrix()[0]
        self.at = np.asarray(config["fruit"]["at"], float)
        self.samples = {}
        for side in SIDES:          # a few points of every collision mesh, to keep them out of the fruit and apart
            parts = []
            for name, of, body, v, _ in robot.solids:
                if of == side:
                    rng = np.random.default_rng(0)
                    pick = v[rng.permutation(len(v))[:40]]
                    parts.append((body, np.c_[pick, np.ones(len(pick))], "elastomer" in name))
            self.samples[side] = parts

    def start(self):
        """Joint coordinates the grip search starts from: the configured arm posture, mirrored, and relaxed hands."""
        q = np.zeros(self.robot.n)
        for side in SIDES:
            q[self.robot.arm[side]] = self.arm(side)
            q[self.robot.hand[side]] = self.relaxed(side)
        return q

    def arm(self, side):
        return np.asarray(self.c["grip"]["arm"], float) * (1.0 if side == "left" else MIRROR)

    def relaxed(self, side):
        names = (self.robot.names[i].split("_", 1)[1] for i in self.robot.hand[side])
        return np.array([self.c["grip"]["relaxed"][name] for name in names])

    def to_world(self, points):
        return self.R.apply(np.reshape(points, (-1, 3))).reshape(np.shape(points)) + self.at

    def to_fruit(self, points):
        shape = points.shape
        return self.R.inv().apply((points - self.at).reshape(-1, 3)).reshape(shape)

    def surface(self, direction, lift=0.0):
        """The fruit's surface point along a direction and its outward normal, in the fruit frame."""
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        a = np.cross(d, [0.3, 0.5, 0.8])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        e = 1.0e-3
        ring = np.array([d, d + e * a, d - e * a, d + e * b, d - e * b])
        ring /= np.linalg.norm(ring, axis=1, keepdims=True)
        p = ring * self.radius(ring)[:, None]
        n = np.cross(p[1] - p[2], p[3] - p[4])
        n /= np.linalg.norm(n)
        n *= np.sign(n @ d)
        return p[0] + lift * n, n

    def targets(self, side, lift):
        mirror = np.array([-1.0 if side == "left" else 1.0, 1.0, 1.0])
        return {finger: self.surface(self.fruit_from_grip.apply(np.asarray(d, float) * mirror),
                                     lift[finger] if isinstance(lift, dict) else lift)
                for finger, d in self.c["grip"]["pads"].items()}

    def residual(self, side, lift, weights):
        robot, c = self.robot, self.c["grip"]
        goals = self.targets(side, lift)
        relaxed, arm = self.relaxed(side), self.arm(side)
        sign = 1.0 if side == "left" else -1.0
        press = min(0.0, min(lift.values()) if isinstance(lift, dict) else lift)     # the rind gives way with the pads

        def residual(q, x):
            out = [weights["hand"] * (q[:, robot.hand[side]] - relaxed), weights["arm"] * (q[:, robot.arm[side]] - arm)]
            for finger, (point, normal) in goals.items():
                body, p, n = robot.pads[side, finger]
                out.append((self.to_fruit(x[:, body, :3, :3] @ p + x[:, body, :3, 3]) - point) / 3.0e-4)
                world = self.R.inv().apply(x[:, body, :3, :3] @ n)
                out.append(c["facing"][finger] * (world + normal))
            for body, points, pad in self.samples[side]:
                f = self.to_fruit((points @ np.swapaxes(x[:, body], -1, -2))[..., :3])
                far = np.linalg.norm(f, axis=-1)
                room = far - self.radius((f / far[..., None]).reshape(-1, 3)).reshape(far.shape)
                room -= press - 2.0e-3 if pad else 0.35 * press + 1.0e-3
                out.append(np.minimum(room, 0.0) / (1.0e-3 if pad else 3.0e-4))
                out.append(np.minimum(-sign * (f @ self.grip_x) - c["half_gap_m"], 0.0) / 1.0e-3)
                out.append(np.minimum(f[..., 2] + c["lowest_m"], 0.0) / 1.0e-2)
            return np.concatenate(out, axis=1)

        return residual

    def solve(self, side, q, lift=0.0, arm=True):
        weights = dict(hand=0.6, arm=0.8 if arm else 0.0)
        robot = self.robot
        free = np.r_[robot.arm[side], robot.hand[side]] if arm else robot.hand[side]
        return robot.solve(self.residual(side, lift, weights), q, free, max_nfev=120, x_scale=0.2)


class Motion:
    """Joint angles and collision-mesh poses of the whole shot, ``fps`` frames a second, from ``-preroll_s``.

    Every hand has a posture for each entry of ``lifts`` (how far its pads are off the rind, negative pressing it in),
    solved with its palm in one place. The fingers move between them, and the palm is carried by ``moves``: each a
    smooth turn about a point and a shift (grip frame) over a time window, one after another."""

    def __init__(self, grips: Grips, duration_s: float, fps: float):
        c, robot = grips.c["motion"], grips.robot
        self.grips, self.robot, self.fps = grips, robot, fps
        self.preroll = int(round(float(c["preroll_s"]) * fps))
        count = self.preroll + int(round(duration_s * fps)) + 1
        self.t = (np.arange(count) - self.preroll) / fps
        q = grips.start()
        self.postures = {}
        for side in SIDES:
            q, _ = grips.solve(side, q)
            for name, lift in c["lifts"].items():
                self.postures[side, name] = grips.solve(side, q, lift=lift, arm=False)[0][robot.hand[side]]
        self.q0 = q
        palms = {side: robot.fk(q)[0, robot.palm[side]] for side in SIDES}
        knots = np.linspace(self.t[0], self.t[-1], int(np.ceil((self.t[-1] - self.t[0]) * 30.0)) + 1)
        track = np.tile(q, (len(knots), 1))
        self.error = 0.0
        for side in SIDES:
            goal = [self.carried(side, t) @ palms[side] for t in knots]
            now = q.copy()
            start = int(np.argmin(np.abs(knots - float(c["grip_time_s"]))))
            for order in (range(start, len(knots)), range(start, -1, -1)):
                now[robot.arm[side]] = q[robot.arm[side]]
                for k in order:
                    now, miss = self._follow(side, now, goal[k])
                    self.error = max(self.error, miss)
                    track[k, robot.arm[side]] = now[robot.arm[side]]
        self.q = CubicSpline(knots, track)(self.t)
        for side in SIDES:
            self.q[:, robot.hand[side]] = self.fingers(side, self.t)
        self.bodies = robot.fk(self.q)
        low = np.minimum(self.q - robot.lower, robot.upper - self.q)
        self.margin = {robot.names[i]: float(low[:, i].min()) for s in SIDES for i in robot.arm[s]}

    def with_squeeze(self, scale):
        """Reuse the IK solutions, varying only the squeeze portion of the finger plan.

        Zero holds the initial grasp with both wrists still. Positive scales
        retain the configured release and lift. Recompute FK for the actual
        joints so every collision part stays on its link.
        """
        if scale == 1.0:
            return self
        motion = copy(self)
        motion.q = self.q.copy()
        for side in SIDES:
            if scale == 0.0:
                arm = self.robot.arm[side]
                motion.q[:, arm] = self.q0[arm]
            motion.q[:, self.robot.hand[side]] = self.fingers(side, self.t, scale)
        motion.bodies = self.robot.fk(motion.q)
        if scale == 0.0:
            motion.error = 0.0
            low = np.minimum(motion.q - self.robot.lower, self.robot.upper - motion.q)
            motion.margin = {self.robot.names[i]: float(low[:, i].min()) for s in SIDES for i in self.robot.arm[s]}
        return motion

    def fingers(self, side, t, scale=1.0):
        """Blends through the side's postures: [(start, end, posture)], each reached at its end."""
        keys = self.grips.c["motion"]["fingers"][side]
        q = np.tile(self.postures[side, keys[0]], (len(t), 1))
        for start, end, name in keys[1:]:
            u = ease((t - start) / (end - start))[:, None]
            target = self.postures[side, name]
            if scale != 1.0 and name in ("brace", "squeeze"):
                hold = self.postures[side, "hold"]
                target = hold + scale * (target - hold)
            q = (1.0 - u) * q + u * target
            if scale == 0.0 and name == "hold":
                break
        return q

    def carried(self, side, t):
        """The palm's world displacement at time t."""
        g, total = self.grips, np.eye(4)
        for move in self.grips.c["motion"]["moves"][side]:
            u = float(ease((t - move["from"]) / (move["to"] - move["from"])))
            if move.get("arriving"):            # the shift it starts with and loses
                u = 1.0 - u
            about = np.asarray(move.get("about", (0.0, 0.0, 0.0)), float)
            turn = Rotation.from_rotvec(u * np.radians(np.asarray(move.get("turn_deg", (0.0, 0.0, 0.0)), float)))
            step = np.eye(4)
            step[:3, :3] = turn.as_matrix()
            step[:3, 3] = about - turn.apply(about) + u * np.asarray(move.get("shift", (0.0, 0.0, 0.0)), float)
            total = step @ total
        world = np.eye(4)
        world[:3, :3], world[:3, 3] = g.grip_frame.as_matrix(), g.at
        return world @ total @ np.linalg.inv(world)

    def _follow(self, side, q, goal):
        robot, body, arm = self.robot, self.robot.palm[side], self.robot.arm[side]
        previous = q[arm].copy()

        def residual(f, x):
            m = x[:, body]
            slip = (m[:, :3, 3] - goal[:3, 3]) / 1.0e-3
            turn = 0.5 * np.cross(np.broadcast_to(goal[:3, :3].T, (len(f), 3, 3)), np.swapaxes(m[:, :3, :3], 1, 2)
                                  ).sum(axis=1) / 2.0e-2
            return np.concatenate([slip, turn, 0.05 * (f[:, arm] - previous)], axis=1)

        q, _ = robot.solve(residual, q, arm, margin=0.02, max_nfev=40, x_scale=1.0)
        return q, float(np.linalg.norm(robot.fk(q)[0, body, :3, 3] - goal[:3, 3]))

    def solids(self):
        """The hands' collision meshes (name, vertices, faces) and their (K, B, 7) poses in the fruit frame."""
        g = self.grips
        world = np.eye(4)
        world[:3, :3], world[:3, 3] = g.R.as_matrix(), g.at
        local = np.linalg.inv(world) @ self.bodies
        parts = self.robot.solids
        return ([(name, v, f) for name, _, _, v, f in parts],
                np.stack([pose_vectors(local[:, body]) for _, _, body, _, _ in parts], axis=1))
