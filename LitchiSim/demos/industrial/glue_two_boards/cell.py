"""MuJoCo workcell: the shared dual FR3 + Sharpa Wave robot (``dynamic_dual_sharpa.build_robot``), a bench, a
Moxon vise clamping board A edge-up, the free board B and a held glue bottle.

Board B is a free body with mass, inertia and gravity, held only through native fingertip contact and friction.
The bottle is a rigid tool attached to the right palm (the mopping demo's held-tool convention). The arms track IK
references with the shared PD position actuators plus gravity and reference-velocity feed-forward. Board A is a
static collider during pressing. The released model has a free lower board and a retractable vise jaw.
The joint film applies its impulse after each native rigid step.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from litchisim.engine.robot.dynamic_dual_sharpa import Adapter, build_robot, endpoints

ROOT = Path(__file__).resolve().parents[3]
SIDES = ("left", "right")
FR3_SPEED = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])   # rad/s, FR3 datasheet
TCP_OFFSET = 0.0695   # m, palm frame (hand_C_MC) to the tool centre point along its z axis


def robot_kinematics(cfg: dict):
    """Visual-mesh kinematics of the same robot (pinch calibration and rendering)."""
    from demos.household.courier_bag.tools.previz_robot import DualWaveKinematics

    robot = dict(cfg["robot"])
    for key in ("carrier_mjcf", "sharpa_mjcf", "fr3_visual_mesh_dir"):
        robot[key] = str(ROOT / robot[key]) if not Path(robot[key]).is_absolute() else robot[key]
    return DualWaveKinematics(robot)


def vec(values) -> str:
    return " ".join(f"{float(x):.9g}" for x in values)


def ease(s):
    """Minimum-jerk 0..1 profile."""
    s = np.clip(s, 0.0, 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


@dataclass
class Segment:
    t0: float
    t1: float
    p0: np.ndarray
    p1: np.ndarray
    r0: Rotation
    r1: Rotation
    profile: str = "ease"        # "ease" or "cruise" (trapezoidal speed with `ramp` seconds)
    ramp: float = 0.3


class Track:
    """Piecewise TCP path (position and orientation) over time, starting at t = 0."""

    def __init__(self, p, r: Rotation):
        self.segments: list[Segment] = []
        self.p, self.r, self.t = np.asarray(p, float), r, 0.0

    def to(self, t1, p=None, r=None, *, profile="ease", ramp=0.3):
        p1 = self.p if p is None else np.asarray(p, float)
        r1 = self.r if r is None else r
        self.segments.append(Segment(self.t, t1, self.p, p1, self.r, r1, profile, ramp))
        self.p, self.r, self.t = p1, r1, t1
        return self

    @staticmethod
    def _s(seg, t):
        u = (t - seg.t0) / max(seg.t1 - seg.t0, 1e-9)
        if seg.profile == "ease":
            return float(ease(u))
        # trapezoidal speed: accelerate over ramp, cruise, decelerate (normalised to reach 1 at t1)
        T, a = seg.t1 - seg.t0, min(seg.ramp, 0.5 * (seg.t1 - seg.t0))
        tau = np.clip(t - seg.t0, 0.0, T)
        v = 1.0 / (T - a)
        if tau < a:
            return float(0.5 * v * tau * tau / a)
        if tau > T - a:
            r = T - tau
            return float(1.0 - 0.5 * v * r * r / a)
        return float(v * (tau - 0.5 * a))

    def __call__(self, t):
        seg = next((s for s in self.segments if s.t0 <= t < s.t1), None)
        if seg is None:   # past the last waypoint
            return self.p, self.r
        s = float(np.clip(self._s(seg, t), 0.0, 1.0))
        p = seg.p0 + s * (seg.p1 - seg.p0)
        return p, Slerp([0.0, 1.0], Rotation.concatenate([seg.r0, seg.r1]))(s)


class Cell:
    """MuJoCo model, robot control and object poses."""

    def __init__(self, cfg: dict, *, release_vise=False):
        self.cfg = cfg
        self.release_vise = release_vise
        self.dt = float(cfg["sim"]["mj_dt"])
        root = build_robot(ROOT / "demos", self._add_scene)
        root.find("option").set("timestep", str(self.dt))
        root.find("option").set("integrator", "implicitfast")
        xml = ET.tostring(root, encoding="unicode")
        ik_model = mj.MjModel.from_xml_string(xml)   # kinematics only; press gains change on the device model
        self.robot_nu = ik_model.nu
        self.model = m = mj.MjModel.from_xml_string(xml)
        self.data = mj.MjData(m)
        self.act_joint = m.actuator_trnid[:self.robot_nu, 0]
        self.qadr = m.jnt_qposadr[self.act_joint]
        self.vadr = m.jnt_dofadr[self.act_joint]
        self.names = names = [m.joint(i).name for i in self.act_joint]
        self.arm = {s: np.array([names.index(f"{s}_fr3v2_joint{i}") for i in range(1, 8)]) for s in SIDES}
        self.hand = {s: np.array([i for i, n in enumerate(names) if n.startswith(s + "_") and "fr3" not in n])
                     for s in SIDES}
        self.kp = m.actuator_gainprm[:self.robot_nu, 0].copy()
        self.kv = -m.actuator_biasprm[:self.robot_nu, 2].copy()
        self.base_kp, self.base_kv = self.kp.copy(), self.kv.copy()
        self.lo, self.hi = m.actuator_ctrlrange[:self.robot_nu].T.copy()
        self.board = m.body("board_b").id
        self.bottle = m.body("bottle").id
        self.board_jnt = m.jnt_qposadr[m.body_jntadr[self.board]]
        self.board_dof = m.jnt_dofadr[m.body_jntadr[self.board]]
        self.left_bodies = {i for i in range(m.nbody) if m.body(i).name.startswith("left_")}
        self.upper_grip_z = m.geom("board_b_geom").size[2] - 0.025   # board-B frame: the top 25 mm of the board
        self.ik = Adapter(ik_model, np.zeros(self.robot_nu))
        self.target = np.zeros(self.robot_nu)
        self.target_velocity = np.zeros(self.robot_nu)
        self.ext_wrench = np.zeros(6)       # MPM glue wrench on board B (force, torque at the COM)
        self.film = None                    # set once the glue exists; the preroll runs without it
        self.film_wrench = np.zeros(6)
        # measured in the last rigid step: left-hand contact on board B
        self.integrated_finger_normal_N = 0.0
        self.integrated_hand_force = np.zeros(3)      # force of the hand on the board, world frame
        self.integrated_upper_grip_normal_N = 0.0
        self.peak_arm_speed_ratio = 0.0
        self.tip_local = np.array([0.0, 0.0, float(cfg["scene"]["bottle"]["tip_z"])])

    # ------------------------------------------------------------------ MJCF
    def _add_scene(self, root):
        cfg, sc = self.cfg, self.cfg["scene"]
        world = root.find("worldbody")
        old_base = np.fromstring(world.find('.//body[@name="base_link"]').get("pos"), sep=" ")
        mounts = cfg["robot"]["source_mounts"]
        world.find('body[@name="support_box"]').set("pos", vec(np.asarray(mounts["base_link"]["pos"]) - old_base))
        for name, mount in mounts.items():
            body = world.find(f'.//body[@name="{name}"]')
            body.set("pos", vec(mount["pos"]))
            body.set("quat", vec(np.asarray(mount["quat_xyzw"])[[3, 0, 1, 2]]))
        contact = root.find("contact")
        for side in SIDES:   # opposing fingertips may touch each other when a pinch closes in air
            for ex in list(contact.findall("exclude")):
                if {ex.get("body1"), ex.get("body2")} == {side + "_thumb_DP", side + "_index_DP"}:
                    contact.remove(ex)

        def box(parent, name, lo, hi, **kw):
            lo, hi = np.asarray(lo, float), np.asarray(hi, float)
            return ET.SubElement(parent, "geom", name=name, type="box", pos=vec((lo + hi) / 2),
                                 size=vec((hi - lo) / 2), **kw)

        b = sc["bench"]
        box(world, "bench", [b["x"][0], b["y"][0], -0.04], [b["x"][1], b["y"][1], 0.0], friction="0.5 0.005 0.0001")
        v = sc["vise"]
        t, h, L, z = v["jaw_thickness"], v["jaw_height"], v["jaw_length"], v["base_z"]
        a = sc["board_a"]
        ax0, ax1 = a["center"][0] - a["size"][0] / 2, a["center"][0] + a["size"][0] / 2
        box(world, "jaw_rear", [ax0 - t, -L / 2, z], [ax0, L / 2, z + h], friction="0.6 0.005 0.0001")
        jaw = ET.SubElement(world, "body", name="moving_jaw", mocap="true") if self.release_vise else world
        box(jaw, "jaw_front", [ax1, -L / 2, z], [ax1 + t, L / 2, z + h], friction="0.6 0.005 0.0001")
        for k, y in enumerate(v["screw_y"]):
            ET.SubElement(jaw, "geom", name=f"screw_{k}", type="cylinder", size=vec([v["screw_radius"],
                          (2 * t + a["size"][0] + 2 * v["screw_overhang"]) / 2]),
                          pos=vec([a["center"][0], y, v["screw_z"]]), quat=vec([0.70710678, 0, 0.70710678, 0]))
        c, s = np.asarray(a["center"], float), np.asarray(a["size"], float)
        wood = vec([sc["wood_friction"], 0.005, 0.0001])
        if self.release_vise:
            lower = ET.SubElement(world, "body", name="lower_board", pos=vec(c))
            ET.SubElement(lower, "freejoint", name="lower_board_free")
            box(lower, "board_a", -s/2, s/2, density=str(sc["wood_density"]), friction=wood)
        else:
            box(world, "board_a", c - s / 2, c + s / 2, friction=wood)
        bb = sc["board_b"]
        body = ET.SubElement(world, "body", name="board_b", pos=vec(bb["center"]))
        ET.SubElement(body, "freejoint", name="board_b_free")
        ET.SubElement(body, "geom", name="board_b_geom", type="box", size=vec(np.asarray(bb["size"]) / 2),
                      density=str(sc["wood_density"]), friction=wood)
        ET.SubElement(contact, "pair", geom1="board_a", geom2="board_b_geom",
                      solref="0.002 1", solimp="0.999 0.9999 0.0001",
                      friction=vec([sc["wood_friction"]] * 2 + [0.005, 0.0001, 0.0001]))
        # Finite rubber-pad compliance, order 30 kN/m for a 2 MPa, 50 mm^2, 3 mm thick pad (an estimate, not a
        # measured Sharpa property). The generic 20 ms rigid contact is too compliant for this small free board.
        for finger in ("thumb", "index", "middle"):
            ET.SubElement(contact, "pair", geom1=f"left_{finger}_elastomer", geom2="board_b_geom",
                          solref="0.002 1", solimp="0.95 0.99 0.0001",
                          friction="1.05 1.05 0.004 0.0001 0.0001")
        for fixture in sc["guides"]:
            c, s = np.asarray(fixture["center"]), np.asarray(fixture["size"]) / 2
            box(world, fixture["name"], c - s, c + s, friction="0.3 0.005 0.0001")
        # Held rigid tool, as the attached shaft in mopping/physics.py: its mass and inertia load the arm.
        bo = sc["bottle"]
        palm = world.find('.//body[@name="right_hand_C_MC"]')
        body = ET.SubElement(palm, "body", name="bottle", pos=vec(bo["palm_position"]),
                             quat=vec(bo["palm_quat_wxyz"]))
        for hand_body in palm.iter("body"):
            if hand_body.get("name", "").startswith("right_"):
                ET.SubElement(contact, "exclude", body1="bottle", body2=hand_body.get("name"))
        r, z0, z1 = bo["radius"], bo["body_z"][0], bo["body_z"][1]
        ET.SubElement(body, "geom", name="bottle_body", type="cylinder", size=vec([r, (z1 - z0) / 2]),
                      pos=vec([0, 0, (z0 + z1) / 2]), mass=str(bo["mass"]), friction="0.7 0.005 0.0001")
        ET.SubElement(body, "geom", name="bottle_shoulder", type="cylinder", size=vec([bo["cap_radius"], 0.0125]),
                      pos=vec([0, 0, z1 + 0.0125]), mass="0.012", friction="0.7 0.005 0.0001")
        ET.SubElement(body, "geom", name="bottle_nozzle", type="capsule", size=vec([0.004, 0.012]),
                      pos=vec([0, 0, bo["tip_z"] - 0.016]), mass="0.004", contype="0", conaffinity="0")

    # ------------------------------------------------------------------ state
    def body_pose(self, body: int) -> tuple[np.ndarray, Rotation]:
        d = self.data
        return d.xpos[body].copy(), Rotation.from_matrix(d.xmat[body].reshape(3, 3))

    def body_velocity(self, body: int) -> tuple[np.ndarray, np.ndarray]:
        """World linear velocity of the COM and world angular velocity."""
        return self.gpu.velocity(body)

    def tcp(self, side) -> tuple[np.ndarray, Rotation]:
        b = self.data.body(side + "_hand_C_MC")
        r = Rotation.from_matrix(b.xmat.reshape(3, 3))
        return b.xpos + r.apply([0.0, 0.0, TCP_OFFSET]), r

    def tip(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nozzle tip position, outward axis and velocity."""
        p, r = self.body_pose(self.bottle)
        v, w = self.body_velocity(self.bottle)
        tip = p + r.apply(self.tip_local)
        com = self.data.xipos[self.bottle]
        return tip, r.apply([0.0, 0.0, 1.0]), v + np.cross(w, tip - com)

    def hand_q(self, side, preset, closure):
        s, e = endpoints(preset)
        idx = self.hand[side]
        return np.clip(s + closure * (e - s), self.lo[idx], self.hi[idx])

    def solve(self, side, p, r: Rotation, q, iters: int = 300):
        """Bounded pose IK, warm-started along a continuous task path. Returns (arm q, error)."""
        ids = self.arm[side]
        lo, hi = self.model.jnt_range[self.act_joint[ids]].T.copy()
        margin = float(self.cfg["sim"].get(side + "_ik_margin", self.cfg["sim"]["ik_margin"])) * (hi - lo)
        lo, hi = lo + margin, hi - margin
        full = q.copy()

        def residual(arm):
            full[ids] = arm
            self.ik._forward(full)
            pose = self.ik._pose(side)
            return np.r_[p - pose[:3], 0.15 * (r * Rotation.from_quat(pose[3:]).inv()).as_rotvec(),
                         0.00001 * (arm - 0.5 * (lo + hi)) / (hi - lo),
                         0.0003 * (arm - q[ids])]

        fit = least_squares(residual, np.clip(q[ids], lo + 1e-8, hi - 1e-8),
                            bounds=(lo, hi), max_nfev=iters, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        e = residual(fit.x)[:6]
        return fit.x, float(np.linalg.norm(e[:3]) + np.linalg.norm(e[3:]) / 3.0)

    # ------------------------------------------------------------------ stepping
    def set_q(self, q):
        self.data.qpos[self.qadr] = q
        self.data.qvel[self.vadr] = 0.0
        self.target[:] = q
        self.target_velocity[:] = 0.0

    def set_press_gain(self, fraction):
        """Ramp the left arm and hand PD gains to press_impedance.kp_scale; every native torque limit is kept."""
        scale = 1 + (self.cfg["shot"]["press_impedance"]["kp_scale"] - 1) * fraction
        ids = np.r_[self.arm["left"], self.hand["left"]]
        self.kp[ids] = self.base_kp[ids] * scale
        self.kv[ids] = self.base_kv[ids] * np.sqrt(scale)

    def bind(self):
        from .device_rigid import Fixture
        import warp as wp
        self.gpu = Fixture(self, wp.get_device())

    def step(self):
        self.gpu.append()

    def actuated_q(self):
        return self.data.qpos[self.qadr].copy()

    def joint_margin(self, q=None):
        """Smallest arm-joint distance to a limit, as a fraction of the range."""
        q = self.actuated_q() if q is None else q
        out = []
        for side in SIDES:
            ids = self.arm[side]
            lo, hi = self.model.jnt_range[self.act_joint[ids]].T
            out.append(np.minimum(q[ids] - lo, hi - q[ids]) / (hi - lo))
        return np.concatenate(out)
