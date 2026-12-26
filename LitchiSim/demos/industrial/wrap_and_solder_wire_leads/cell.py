"""Workcell on Newton: the shared dual FR3 + Sharpa Wave robot (``model.build_robot_xml``), the jig, the device with
its leads and the terminal block (``fixture.py``), and the tools in the hands, as one Newton model
(``model.build_model``) stepped by ``dynamics.Dynamics``.

Dynamic: the leads (elastoplastic capsule chains, ``wire.WireSet``), the tweezers' two leaf legs (hinges with the
leaf spring and the fingers' squeeze), both arms (the FR3 under joint impedance control: PD servos at its default
joint stiffness with gravity and inertia feed-forward, the shared torque limits, so a tool pressed against the work
yields as the real arm does) and, in the wrap, the left thumb and index (the shared assembly's torque-limited joint
servos, with the hand model's armature, damping and joint friction), whose pads hold a lead only by contact and
friction. The other hand joints follow their references (posed). The tweezers handle, the iron and the solder stick
are fixed in their hand (hand-tool contacts off).
"""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import warp as wp

import newton

from .dynamics import Dynamics, Joints
from .fixture import Fixture
from .model import (FR3_SPEED, TCP_OFFSET, Chain, build_model, build_robot_xml, descendants, place_mounts,
                    pose_matrix, servo_gains)
from .soldering import Iron, SolderStick
from .tweezers import Tweezers
from .wire import WireSet, matrix_quat, vec

ROOT = Path(__file__).resolve().parents[3]
SIDES = ("left", "right")
# The glue demo's thumb-index pinch (middle, ring and pinky curled) and its closing direction, per hand joint in
# the assembly's joint order; the right hand uses the same joint values (the hand models mirror each other).
PINCH_NOMINAL = np.array([1.0017, 0.09, -0.2426, -0.124, 0.001, 0.81232, -0.349, 0.75756, 0.35226, 1.57, 0, 1.74,
                          1.39, 1.57, 0, 1.74, 1.39, 0, 1.57, 0, 1.74, 1.39])
PINCH_DELTA = np.zeros(22)
PINCH_DELTA[:9] = [.515, 0, .33, 0, 0, .144, 0, .202, .067]
PINCH_JOINTS = ("thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP", "index_MCP_FE",
                "index_MCP_AA", "index_PIP", "index_DIP")
TOOL_PREFIXES = ("tw_", "iron_", "sw_")
REVOLUTE = int(newton.JointType.REVOLUTE)


def frame(x, z) -> np.ndarray:
    """Right-handed rotation matrix with columns x, y = z cross x, z (z orthogonalised against x)."""
    x = np.asarray(x, float) / np.linalg.norm(x)
    z = np.asarray(z, float) - np.dot(z, x) * x
    z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z], 1)


def rigid_roots(model: newton.Model) -> np.ndarray:
    """Per body (and the world at [-1]): the body it is welded to through fixed joints only (-1: the world)."""
    parent, child, jt = model.joint_parent.numpy(), model.joint_child.numpy(), model.joint_type.numpy()
    joint_of = {int(c): j for j, c in enumerate(child)}
    out = np.full(model.body_count + 1, -1)
    for b in range(model.body_count):
        r = b
        while r >= 0 and jt[joint_of[r]] == int(newton.JointType.FIXED):
            r = int(parent[joint_of[r]])
        out[b] = r
    return out


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def log_jacobian_inv(phi: np.ndarray) -> np.ndarray:
    """Inverse left Jacobian of SO(3) at rotation vector phi: d log(E) = J^-1 w for a left perturbation w of E."""
    th = float(np.linalg.norm(phi))
    k = _skew(phi)
    if th < 1e-6:
        return np.eye(3) - 0.5 * k + k @ k / 12.0
    return np.eye(3) - 0.5 * k + (1.0 / th ** 2 - (1.0 + np.cos(th)) / (2.0 * th * np.sin(th))) * (k @ k)


class Grip:
    """A thumb-index pinch calibrated on the hand meshes, in the TCP frame: the pinch point
    ``p0``, the squeeze axis ``s`` (thumb pad to index pad) and the direction ``g`` towards the rest of the hand."""

    def __init__(self, cfg: dict):
        self.closure = float(cfg["closure"])
        self.p0 = np.asarray(cfg["p0"], float)
        self.s = np.asarray(cfg["s"], float)
        g = np.asarray(cfg["g"], float)
        self.g = g - np.dot(g, self.s) * self.s
        self.g /= np.linalg.norm(self.g)

    def tcp_for(self, point, squeeze, hand_side) -> tuple[np.ndarray, Rotation]:
        """TCP pose that puts the pinch at ``point`` with the squeeze axis along ``squeeze`` and the hand on
        ``hand_side`` (world)."""
        local = frame(self.s, self.g)
        world = frame(squeeze, hand_side)
        r = Rotation.from_matrix(world @ local.T)
        return np.asarray(point, float) - r.apply(self.p0), r


class Cell:
    """phase "wrap": tweezers in the right hand, the left hand pinches the leads; phase "solder": the iron in the
    right hand, a stick of solder wire in the left."""

    def __init__(self, cfg: dict, phase: str = "wrap"):
        self.cfg = cfg
        self.phase = phase
        self.dt = float(cfg["sim"]["dt"])
        self.fixture = Fixture(cfg)
        g = cfg["grips"]
        if phase == "wrap":
            self.tweezers = Tweezers(cfg["tweezers"])
            self.grip = {s: Grip(g[s]) for s in SIDES}
            self.tool_local = self._tool_in_tcp(float(cfg["tweezers"]["grip_from_tip"]), float(g["tweezers_roll_deg"]))
        else:
            self.iron, self.stick = Iron(cfg["iron"]), SolderStick(cfg["solder_wire"])
            self.grip = {"left": Grip(g["left_solder"]), "right": Grip(g["right_iron"])}
            self.tool_local = self._tool_in_tcp(self.iron.grip_from_tip, float(g["iron_roll_deg"]))
            gl = self.grip["left"]
            axis = float(g["stick_sign"]) * np.cross(gl.s, gl.g)
            self.stick_local = (gl.p0, frame(gl.s, axis))     # stick frame (pinch origin, z to the free end)
        root = build_robot_xml(ROOT / "demos", self._add_scene)
        self.model, self.index = model, index = build_model(ET.tostring(root, encoding="unicode"), cfg["sim"]["device"])
        jn = [str(label).split("/")[-1] for label in model.joint_label]
        jt = model.joint_type.numpy()
        robot = np.array([j for j, n in enumerate(jn) if n.startswith(SIDES) and jt[j] == REVOLUTE])
        self.names = [jn[j] for j in robot]
        self.robot_nu = len(robot)
        self.qadr, self.vadr = index.q_start[robot], index.qd_start[robot]
        self.arm = {s: np.array([self.names.index(f"{s}_fr3v2_joint{i}") for i in range(1, 8)]) for s in SIDES}
        self.hand = {s: np.array([i for i, n in enumerate(self.names) if n.startswith(s + "_") and "fr3" not in n])
                     for s in SIDES}
        self.lo = model.joint_limit_lower.numpy()[self.vadr].astype(np.float64)
        self.hi = model.joint_limit_upper.numpy()[self.vadr].astype(np.float64)
        self.chain = {s: Chain(model, index.body[f"{s}_hand_C_MC"]) for s in SIDES}
        for s in SIDES:
            assert np.array_equal(self.chain[s].coords, self.qadr[self.arm[s]]), "arm chain is not joints 1-7"
        self.target = np.zeros(self.robot_nu)
        self.target_velocity = np.zeros(self.robot_nu)
        self.target_acceleration = np.zeros(self.robot_nu)

        # dynamic joints: the leads, the arms' servos; in the wrap the tweezers legs and the left pinch servos
        self.wires = WireSet(self.fixture.wires, index, cfg["wire_material"])
        dyn_joints = [int(j) for w in self.fixture.wires for j in w.joints]
        self.arm_rows = np.r_[self.arm["left"], self.arm["right"]]
        self.servo_rows = self.arm_rows.copy()
        if phase == "wrap":
            self.tw_joints = np.array([index.joint[f"tw_hinge_{j}"] for j in "ab"])
            self.tw_hinge, self.tw_dofs = index.q_start[self.tw_joints], index.qd_start[self.tw_joints]
            self.servo_rows = np.r_[self.servo_rows, [self.names.index(f"left_{n}") for n in PINCH_JOINTS]]
            dyn_joints += list(self.tw_joints)
            self.tool_body = "tw"
        else:
            self.stick_shape = index.shape["sw_free"]
            self.tool_body = "iron"
        dyn_joints += [int(robot[i]) for i in self.servo_rows]
        gains = np.array([servo_gains(self.names[i]) for i in self.servo_rows])
        self.servo_kp, self.servo_kv, self.servo_f = gains.T.copy()
        # the arms at the FR3's default joint impedance (libfranka setJointImpedance), damping scaled by the root
        n_arm = len(self.arm_rows)
        stiff = np.tile(np.asarray(cfg["robot"]["arm_stiffness"], float), 2)
        self.servo_kv[:n_arm] *= np.sqrt(stiff / self.servo_kp[:n_arm])
        self.servo_kp[:n_arm] = stiff
        self.kin_rows = np.setdiff1d(np.arange(self.robot_nu), self.servo_rows)
        qd_start = index.qd_start
        dofs = np.concatenate([np.arange(qd_start[j], qd_start[j + 1]) for j in dyn_joints])
        # contact pairs: Newton's candidates (MJCF masks, excludes). Simulated: those with a moving part, except
        # robot-robot pairs (the hand poses are calibrated pinches, the arms are planned apart); checked each frame:
        # the posed parts against the fixture and the two sides against each other
        everything = model.shape_contact_pairs.numpy()[: int(model.shape_contact_pair_count)]
        body = model.shape_body.numpy()
        names = [index.body_name.get(i, "") for i in range(model.body_count)] + [""]    # [-1]: the world
        robot_body = np.array([n.startswith(SIDES) for n in names])
        side = np.array([n.split("_")[0] if n.startswith(SIDES) else "" for n in names])
        mov = np.zeros(model.body_count + 1, bool)
        mov[descendants(model, dyn_joints)] = True
        b0, b1 = body[everything[:, 0]], body[everything[:, 1]]
        rigid = rigid_roots(model)                   # bodies welded together never move against each other
        robot_pair = robot_body[b0] & robot_body[b1]
        simulated = (mov[b0] | mov[b1]) & ~robot_pair
        work = mov & ~robot_body                     # leads, tweezers legs
        checked = ~simulated & ~work[b0] & ~work[b1] & (rigid[b0] != rigid[b1]) \
            & ~(robot_pair & (side[b0] == side[b1]))
        c = cfg["contact"]
        self.dyn = Dynamics(model, dofs, everything[simulated], self._shape_stiffness(), eps_v=float(c["eps_v"]),
                            gap=float(c["gap"]), limit_stiffness=float(c["limit_stiffness"]),
                            mass_every=int(cfg["sim"]["mass_every"]), collide_every=int(cfg["sim"]["collide_every"]),
                            max_contacts=16384)
        self.check_pairs = everything[checked]
        self.check_pipe = newton.CollisionPipeline(
            model, broad_phase="explicit", rigid_contact_max=8192,
            shape_pairs_filtered=wp.array(self.check_pairs.astype(np.int32), dtype=wp.vec2i, device=model.device))
        self.check_contacts = self.check_pipe.contacts()
        self.shape_body = body
        self.squeeze_force = 0.0
        self.peak_arm_speed_ratio = 0.0
        self.max_pen, self.pen_at = 0.0, None
        self.posed_pen, self.posed_pen_at = 0.0, None
        if phase == "wrap":
            self.dyn.q[self.tw_hinge] = self.tweezers.open_angle
        self.forward()

    # ------------------------------------------------------------------ MJCF
    def _tool_in_tcp(self, grip_from_tip: float, roll_deg: float) -> tuple[np.ndarray, np.ndarray]:
        """Pen grip: the tool's x is the squeeze axis, it runs from the pads towards the web of the hand (rolled by
        roll_deg about the squeeze axis), and the pads hold it grip_from_tip from its tip."""
        g = self.grip["right"]
        roll = Rotation.from_rotvec(np.radians(roll_deg) * g.s)
        r = frame(g.s, roll.apply(g.g))
        return g.p0 - grip_from_tip * r[:, 2], r

    def _add_scene(self, root):
        cfg = self.cfg
        world = root.find("worldbody")
        place_mounts(world, cfg["robot"]["source_mounts"])
        self.fixture.add_to(world, root.find("contact"))
        palm = world.find('.//body[@name="right_hand_C_MC"]')
        tip, r = self.tool_local
        body = ET.SubElement(palm, "body", name="tw" if self.phase == "wrap" else "iron",
                             pos=vec(tip + [0.0, 0.0, TCP_OFFSET]), quat=vec(matrix_quat(r)))
        if self.phase == "wrap":
            self.tweezers.add_to(body, "tw")
        else:
            self.iron.add_to(body, "iron")
            p0, rs = self.stick_local
            left = world.find('.//body[@name="left_hand_C_MC"]')
            sw = ET.SubElement(left, "body", name="sw", pos=vec(p0 + [0.0, 0.0, TCP_OFFSET]), quat=vec(matrix_quat(rs)))
            self.stick.add_to(sw, "sw")

    def _shape_stiffness(self) -> np.ndarray:
        """Contact stiffness per shape (config ``contact.stiffness``): lead jacket and strands, fingertip pads, and
        hard parts."""
        k = self.cfg["contact"]["stiffness"]
        out = np.full(self.model.shape_count, float(k["default"]))
        for w in self.fixture.wires:
            out[w.geoms] = [float(k[kind]) for kind in w.kinds]
        for name, i in self.index.shape.items():
            if "elastomer" in name:
                out[i] = float(k["pad"])
        return out

    # ------------------------------------------------------------------ state hand-over
    def save_wire_state(self, path):
        """The leads' configuration and their plastic rest shape, by joint name."""
        names = [f"{b}_j" for w in self.fixture.wires for b in w.body_names]
        np.savez(path, names=np.array(names), q=self.dyn.q[self.wires.qadr], rest=self.wires.rest)

    def load_wire_state(self, path):
        """Put the leads as a previous phase left them (the tool change happens at a camera cut)."""
        z = np.load(path)
        row = {str(n): i for i, n in enumerate(z["names"])}
        names = [f"{b}_j" for w in self.fixture.wires for b in w.body_names]
        take = np.array([row[n] for n in names])
        self.dyn.q[self.wires.qadr] = z["q"][take]
        self.dyn.qd[self.wires.dofs] = 0.0
        self.wires.rest = z["rest"][take].copy()
        self.forward()

    def stick_free_length(self, length: float):
        SolderStick.set_free_length(self.model, self.stick_shape, length, self.stick.radius)

    # ------------------------------------------------------------------ poses
    @property
    def body_q(self) -> np.ndarray:
        """Body poses (x, y, z, qx, qy, qz, qw) of the current state."""
        return self.dyn.body_q

    def body_pose(self, name: str) -> np.ndarray:
        return pose_matrix(self.dyn.body_q[self.index.body[name]])

    def tool_tip(self) -> tuple[np.ndarray, Rotation]:
        m = self.body_pose(self.tool_body)
        return m[:3, 3].copy(), Rotation.from_matrix(m[:3, :3])

    def stick_pose(self) -> tuple[np.ndarray, Rotation]:
        """Solder stick frame (pinch point, z towards the free end)."""
        m = self.body_pose("sw")
        return m[:3, 3].copy(), Rotation.from_matrix(m[:3, :3])

    def legs(self) -> np.ndarray:
        """Tweezers leg angles from their closed position (rad)."""
        return self.dyn.q[self.tw_hinge].copy()

    def tcp_for_stick(self, pinch, r_stick: Rotation) -> tuple[np.ndarray, Rotation]:
        """Left TCP pose that holds the stick's pinch point at ``pinch`` with orientation ``r_stick``."""
        t_local, r_local = self.stick_local
        r = r_stick * Rotation.from_matrix(r_local).inv()
        return np.asarray(pinch, float) - r.apply(t_local), r

    def tcp_for_tool(self, tip, r_tool: Rotation) -> tuple[np.ndarray, Rotation]:
        """Right TCP pose that puts the tool tip at ``tip`` with orientation ``r_tool``."""
        t_local, r_local = self.tool_local
        r = r_tool * Rotation.from_matrix(r_local).inv()
        return np.asarray(tip, float) - r.apply(t_local), r

    def pinch_q(self, closure: float) -> np.ndarray:
        return PINCH_NOMINAL + closure * PINCH_DELTA

    def ready_q(self, left_closure: float) -> np.ndarray:
        """Both arms in the ready pose, the left hand at ``left_closure``, the right hand on its tool."""
        q = np.zeros(self.robot_nu)
        for s in SIDES:
            q[self.arm[s]] = self.cfg["robot"]["home_arm_q"]
        q[self.hand["left"]] = self.pinch_q(left_closure)
        q[self.hand["right"]] = self.pinch_q(self.grip["right"].closure)
        return q

    # ------------------------------------------------------------------ IK on the model's kinematics
    def _arm_q(self, side, arm, q):
        full = self.dyn.q.copy()
        full[self.qadr] = q
        full[self.qadr[self.arm[side]]] = arm
        return full

    def tcp_pose(self, side, q) -> np.ndarray:
        """4x4 TCP pose of ``side`` for robot joint values q."""
        m = self.chain[side].pose(self._arm_q(side, q[self.arm[side]], q))
        m[:3, 3] += m[:3, 2] * TCP_OFFSET
        return m

    def solve(self, side, p, r: Rotation, q, iters: int = 300):
        """Bounded pose IK warm-started along a continuous path; returns (arm q, error m + rad/20)."""
        ids = self.arm[side]
        lo, hi = self.lo[ids], self.hi[ids]
        margin = float(self.cfg["sim"]["ik_margin"]) * (hi - lo)
        lo, hi = lo + margin, hi - margin
        chain, full = self.chain[side], self._arm_q(side, q[ids], q)
        r_goal, p = r.as_matrix(), np.asarray(p, float)
        q_prev, mid, span = q[ids].copy(), 0.5 * (lo + hi), hi - lo
        cache = {}

        def evaluate(arm):
            key = arm.tobytes()
            if key not in cache:
                cache.clear()
                full[chain.coords] = arm
                m, axes, origins = chain.pose(full, with_axes=True)
                tcp = m[:3, 3] + m[:3, 2] * TCP_OFFSET
                e_rot = r_goal @ m[:3, :3].T
                phi = Rotation.from_matrix(e_rot).as_rotvec()
                res = np.r_[p - tcp, 0.15 * phi, 1e-5 * (arm - mid) / span, 3e-4 * (arm - q_prev)]
                jac = np.zeros((len(res), len(ids)))
                jac[:3] = -np.cross(axes, tcp - origins).T
                jac[3:6] = -0.15 * log_jacobian_inv(phi) @ (e_rot @ axes.T)
                jac[6:6 + len(ids)] = np.diag(1e-5 / span)
                jac[6 + len(ids):] = 3e-4 * np.eye(len(ids))
                cache[key] = (res, jac)
            return cache[key]

        fit = least_squares(lambda a: evaluate(a)[0], np.clip(q[ids], lo + 1e-8, hi - 1e-8),
                            jac=lambda a: evaluate(a)[1], bounds=(lo, hi), max_nfev=iters,
                            ftol=1e-10, xtol=1e-10, gtol=1e-10)
        e = evaluate(fit.x)[0][:6]
        return fit.x, float(np.linalg.norm(e[:3]) + np.linalg.norm(e[3:]) / 3.0)

    def global_solve(self, side, p, r: Rotation, q, n: int = 400, k: int = 16, seed: int = 0):
        """IK refined from the k of n random configurations nearest the pose; the exact solution (0.5 mm)
        farthest from the joint limits wins."""
        rng = np.random.default_rng(seed)
        ids = self.arm[side]
        lo, hi = self.lo[ids], self.hi[ids]
        mg = float(self.cfg["sim"]["ik_margin"]) * (hi - lo)
        samples = rng.uniform(lo + mg, hi - mg, size=(n, len(ids)))
        full = q.copy()
        score = []
        for arm in samples:
            full[ids] = arm
            m = self.tcp_pose(side, full)
            ang = (r * Rotation.from_matrix(m[:3, :3]).inv()).magnitude()
            score.append(np.linalg.norm(m[:3, 3] - p) + 0.1 * ang)
        best = None
        for i in np.argsort(score)[:k]:
            full[ids] = samples[i]
            sol, err = self.solve(side, p, r, full, iters=400)
            full[ids] = sol
            margin = float(self.joint_margin(full)[0 if side == "left" else 7:][:7].min())
            key = (err > 0.0005, -margin if err <= 0.0005 else err)
            if best is None or key < best[0]:
                best = (key, sol.copy(), err)
        return best[1], best[2]

    def point_jacobian(self, side, point) -> np.ndarray:
        """6 x 7 Jacobian (point velocity, angular velocity) of a point fixed to ``side``'s palm over its arm
        joints, at the current state."""
        _, axes, origins = self.chain[side].pose(self.dyn.q, with_axes=True)
        return np.vstack([np.cross(axes, np.asarray(point) - origins).T, axes.T])

    # ------------------------------------------------------------------ stepping
    def set_q(self, q):
        """Pose the robot at q, at rest."""
        self.dyn.q[self.qadr] = q
        self.dyn.qd[self.vadr] = 0.0
        self.target[:] = q
        self.target_velocity[:] = 0.0
        self.target_acceleration[:] = 0.0

    def squeeze(self, finger_force: float):
        self.squeeze_force = float(finger_force)

    def forward(self):
        self.dyn.forward()

    def _joints(self, dyn) -> Joints:
        bi, k, d, e = self.wires.joints(dyn.q, dyn.pos_of)
        jf = Joints(ball_idx=bi, ball_k=k, ball_d=d, ball_e=e)
        if self.phase == "wrap":
            tw = self.tweezers
            f = float(np.clip(self.squeeze_force, 0.0, float(tw.cfg["max_finger_force"])))
            jf.idx = dyn.pos_of[self.tw_dofs]
            jf.k, jf.d = np.full(2, tw.stiffness), np.zeros(2)
            jf.e = dyn.q[self.tw_hinge] - tw.open_angle
            jf.tau = np.full(2, -tw.lever * f)
        rows = self.servo_rows
        idx = dyn.pos_of[self.vadr[rows]]
        jf.servo_idx = idx
        jf.servo_q = dyn.q[self.qadr[rows]]
        jf.servo_ref, jf.servo_vref = self.target[rows], self.target_velocity[rows]
        jf.servo_kp, jf.servo_kv, jf.servo_f = self.servo_kp, self.servo_kv, self.servo_f
        # arm feed-forward (computed torque): cancel gravity and the posed joints' reaction, add M qdd_ref
        ff = np.zeros(len(rows))
        n_arm = len(self.arm_rows)
        a_idx = idx[:n_arm]
        ff[:n_arm] = -dyn.tau[a_idx] + dyn.M[np.ix_(a_idx, a_idx)] @ self.target_acceleration[self.arm_rows]
        jf.servo_ff = ff
        return jf

    def step(self, t: float):
        """Advance by dt. ``target`` (and its velocity and acceleration) is the robot's reference at t + dt: the
        posed joints reach it over the step, the servos pull towards it."""
        h, dyn = self.dt, self.dyn
        kin = self.kin_rows
        ca, va = self.qadr[kin], self.vadr[kin]
        dyn.qd[va] = (self.target[kin] - dyn.q[ca]) / h
        dyn.qdd[va] = self.target_acceleration[kin]
        cs = dyn.step(h, self._joints)
        dyn.q[ca] = self.target[kin]
        self.wires.update(dyn.q)
        if cs is not None and len(cs["d"]):
            i = int(np.argmin(cs["gap"]))
            name = self.index.shape_name
            if -cs["gap"][i] > self.max_pen:
                self.max_pen = float(-cs["gap"][i])
                self.pen_at = [round(t, 4), name.get(int(cs["s0"][i]), "?"), name.get(int(cs["s1"][i]), "?")]
        self.peak_arm_speed_ratio = max(self.peak_arm_speed_ratio,
                                        float(np.max(np.abs(dyn.qd[self.vadr[self.arm_rows]]) / np.tile(FR3_SPEED, 2))))
        dyn.forward()

    def check_posed(self, t: float) -> tuple[float, str, str]:
        """Closest approach among the posed parts (robot, tools) and the fixture within the contact gap:
        (distance m, shapes); the deepest overlap is kept in ``posed_pen``."""
        self.check_pipe.collide(self.dyn.state, self.check_contacts)
        c = self.check_contacts
        nc = int(c.rigid_contact_count.numpy()[0])
        if nc == 0:
            return np.inf, "", ""
        s0, s1 = c.rigid_contact_shape0.numpy()[:nc], c.rigid_contact_shape1.numpy()[:nc]
        n = c.rigid_contact_normal.numpy()[:nc].astype(np.float64)
        w0 = self.dyn.world_point(self.shape_body[s0], c.rigid_contact_point0.numpy()[:nc].astype(np.float64))
        w1 = self.dyn.world_point(self.shape_body[s1], c.rigid_contact_point1.numpy()[:nc].astype(np.float64))
        d = np.einsum("ki,ki->k", n, w1 - w0) - c.rigid_contact_margin0.numpy()[:nc] \
            - c.rigid_contact_margin1.numpy()[:nc]
        i = int(np.argmin(d))
        name = self.index.shape_name
        out = (float(d[i]), name.get(int(s0[i]), "?"), name.get(int(s1[i]), "?"))
        if -out[0] > self.posed_pen:
            self.posed_pen, self.posed_pen_at = -out[0], [round(t, 4), out[1], out[2]]
        return out

    def actuated_q(self):
        return self.dyn.q[self.qadr].copy()

    def joint_margin(self, q=None):
        q = self.actuated_q() if q is None else q
        out = []
        for side in SIDES:
            ids = self.arm[side]
            lo, hi = self.lo[ids], self.hi[ids]
            out.append(np.minimum(q[ids] - lo, hi - q[ids]) / (hi - lo))
        return np.concatenate(out)

    def contacts_of(self, shapes) -> list[tuple[str, str, float, float]]:
        """The last step's contacts touching ``shapes``: (shape, other, gap m, normal force N)."""
        cs = self.dyn.last
        if cs is None:
            return []
        shapes, name, out = set(int(s) for s in shapes), self.index.shape_name, []
        for a, b, gap, f in zip(cs["s0"], cs["s1"], cs["gap"], cs["force"]):
            if int(a) in shapes or int(b) in shapes:
                out.append((name.get(int(a), "?"), name.get(int(b), "?"), float(gap), float(f)))
        return out
