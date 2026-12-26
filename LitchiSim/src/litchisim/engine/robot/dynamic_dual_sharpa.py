"""Dynamic FR3/Sharpa assembly and 24 Hz actuator command adapter."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf


def vec(values):
    return " ".join(f"{x:.12g}" for x in values)


def _require_hydrated(path: Path) -> Path:
    with path.open("rb") as stream:
        if stream.readline().startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(
                f"Git LFS pointer is not fetched: {path}. "
                "Run `litchisim demo assets <demo> --fetch` (for example `courier-bag`, `wax-apple-cut`, or `screw-nut`)."
            )
    return path


def build_robot(demos: Path, add_scene=None):
    """Build a fixed dual-arm MJCF; add_scene(root) may append task geometry."""
    demos_root = Path(demos).resolve()
    assets = demos_root.parent / "data/runtime"
    carrier = _require_hydrated(assets / "robots/dual_fr3_linker_l20/model.collision.xml")
    left = _require_hydrated(
        assets / "robots/sharpa_wave_official/wave_01/left_sharpa_wave/left_sharpa_wave_with_flange.xml"
    )
    right = demos_root / "household/courier_bag/mjcf/right_sharpa_wave_with_flange.xml"
    root = ET.parse(carrier).getroot()
    world, asset, contact = (root.find(k) for k in ("worldbody", "asset", "contact"))
    for k in ("actuator", "equality", "keyframe"):
        root.remove(root.find(k))
    actuators = ET.SubElement(root, "actuator")
    root.find("option").set("timestep", str(1 / 240))
    root.find("option").attrib.update(cone="elliptic", impratio="10")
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
                    geom.set("solref", "0.012 1")
            if "name" in geom.attrib and not geom.get("name").startswith(side):
                geom.set("name", side + "_" + geom.get("name"))
        contact.extend(hand.findall("contact/exclude"))
        # Exclude only the two opposing distal bodies, independent of object contacts.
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
            if geom.get("contype") == "0" and geom.get("conaffinity") == "0":
                body.remove(geom)
    used = {geom.get("mesh") for geom in world.iter("geom")}
    for mesh in list(asset):
        if mesh.get("name") not in used:
            asset.remove(mesh)
        else:
            mesh.set("file", str(_require_hydrated(carrier.parent / mesh.get("file"))))
    for joint in world.iter("joint"):
        name = joint.get("name")
        distal = name.endswith(("_IP", "_PIP", "_DIP"))
        if "fr3" in name:
            proximal = int(name[-1]) <= 4
            kp, kv, limit = (220, 28, 87) if proximal else (70, 5, 12)
        else:
            kp, kv, limit = (2, 0.07, 1) if distal else (5, 0.22, 3)
        ET.SubElement(
            actuators,
            "position",
            name=name + "_pd",
            joint=name,
            kp=str(kp),
            kv=str(kv),
            forcelimited="true",
            forcerange=vec([-limit, limit]),
            ctrllimited="true",
            ctrlrange=joint.get("range"),
        )
    if add_scene is not None:
        add_scene(root)
        # Freeze carrier mesh-derived inertia into explicit MJCF for both engines.
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    for body in world.iter("body"):
        body_id = model.body(body.get("name")).id
        if body.find("inertial") is None and model.body_mass[body_id] > 0:
            ET.SubElement(
                body,
                "inertial",
                pos=vec(model.body_ipos[body_id]),
                quat=vec(model.body_iquat[body_id]),
                mass=str(model.body_mass[body_id]),
                diaginertia=vec(model.body_inertia[body_id]),
            )
    return root


Side = Literal["left", "right"]
Finger = Literal["thumb", "index", "middle", "ring", "pinky"]
Preset = Literal["open", "flat_press", "pinch_ti", "tripod", "power_wrap", "hook"]
SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
DT = 1 / 24
FORCE_LIMIT_N = 15.0
TCP_OFFSET = np.array([0, 0, 0.0695])
HARD_SAFETY_SUFFIXES = (
    "workspace",
    "clearance",
    "surface_clearance",
    "infeasible_limits",
    "bias_ctrlrange",
    "bias_tracking",
    "force_veto",
    "force_veto_conflict",
)


def is_hard_safety_event(event: str) -> bool:
    """Return True for hard safety violations; exclude normal rate/bound clamping."""
    return event.rsplit(".", 1)[-1] in HARD_SAFETY_SUFFIXES


def vector(value, size):
    value = np.asarray(value, dtype=float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"Expected {size} finite coordinates")
    return value.copy()


@dataclass(frozen=True)
class ArmCmd:
    tcp_pose_w: np.ndarray
    max_lin_mps: float = 0.10
    max_ang_rps: float = 0.8

    def __post_init__(self):
        pose = vector(self.tcp_pose_w, 7)
        if not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-5):
            raise ValueError("Expected unit xyzw quaternion")
        object.__setattr__(self, "tcp_pose_w", pose)
        if not all(np.isfinite(x) and x > 0 for x in (self.max_lin_mps, self.max_ang_rps)):
            raise ValueError("Expected positive finite TCP rates")


@dataclass(frozen=True)
class PresetHand:
    preset: Preset
    closure: float
    force_n: Mapping[Finger, float] = field(default_factory=dict)
    max_closure_rate: float = 1.0

    def __post_init__(self):
        if self.preset not in ("open", "flat_press", "pinch_ti", "tripod", "power_wrap", "hook"):
            raise ValueError("Unknown preset")
        if not 0 <= self.closure <= 1 or not np.isfinite(self.max_closure_rate) or self.max_closure_rate < 0:
            raise ValueError("Invalid closure or closure rate")
        if any(f not in FINGERS or not np.isfinite(v) or v < 0 for f, v in self.force_n.items()):
            raise ValueError("Invalid force setpoint")


@dataclass(frozen=True)
class JointHand:
    q_target: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "q_target", vector(self.q_target, 22))


@dataclass(frozen=True)
class Action:
    arms: Mapping[Side, ArmCmd | None]
    hands: Mapping[Side, PresetHand | JointHand]

    def __post_init__(self):
        if any(cmd is not None and not isinstance(cmd, ArmCmd) for cmd in self.arms.values()):
            raise ValueError("Expected ArmCmd or None")
        if any(not isinstance(cmd, (JointHand, PresetHand)) for cmd in self.hands.values()):
            raise ValueError("Expected JointHand or PresetHand")
        if (set(self.arms) | set(self.hands)) - set(SIDES):
            raise ValueError("Unknown robot side")


@dataclass(frozen=True)
class Obs:
    t: float
    tick: int
    q: np.ndarray
    dq: np.ndarray
    q_target_applied: np.ndarray
    tcp_pose: dict[Side, np.ndarray]
    tcp_err: dict[Side, np.ndarray]
    finger_force_n: dict[Side, dict[Finger, float]]
    finger_contact: dict[Side, dict[Finger, Literal["unknown", "none", "object", "film", "other"]]]
    safety_events: tuple[str, ...]
    oracle: dict | None


@dataclass(frozen=True)
class Verdict:
    passed: bool
    first_failure_tick: int | None
    failed_predicate: str | None
    metrics: dict[str, Any]


# Ordered by the official 22-axis hand MJCF. Pinch endpoints are the
# opposed 85 mm and 28 mm apertures measured on the M1 collision geometry.
PINCH_OPEN = np.array(
    [
        0.829911,
        -0.3491,
        0.900762,
        -0.266099,
        0.773193,
        0.480882,
        0.03,
        0.136088,
        0.756978,
        1.32,
        0,
        1.32,
        1.32,
        1.32,
        0,
        1.32,
        1.32,
        0,
        1.32,
        0,
        1.32,
        1.32,
    ]
)
PINCH_SHUT = PINCH_OPEN.copy()
PINCH_SHUT[:9] = [0.957368, -0.04831, 0.611616, -0.12317, 0.549908, 0.466762, 0.016046, 0.803891, 0.707485]
GROUPS = dict(
    zip(FINGERS, (slice(0, 5), slice(5, 9), slice(9, 13), slice(13, 17), slice(17, 22)), strict=True)
)


def endpoints(preset):
    start = np.zeros(22)
    end = start.copy()
    if preset in ("pinch_ti", "tripod"):
        start, end = PINCH_OPEN.copy(), PINCH_SHUT.copy()
        if preset == "tripod":
            start[9:13] = [0, 0, 0, 0]
            end[9:13] = [0.65, 0, 0.8, 0.55]
    elif preset != "open":
        end[:5] = [0.65, 0, 0.6, 0, 0.65]
        for f in FINGERS[1:]:
            flex = {
                "power_wrap": [1.1, 0, 1.3, 1.1],
                "hook": [0.15, 0, 1.45, 1.25],
                "flat_press": [0.35, 0, 0.06, 0.04],
            }[preset]
            end[GROUPS[f].stop - 4 : GROUPS[f].stop] = flex
    return start, end


def limited(delta, maximum):
    return delta * min(1.0, maximum / max(np.linalg.norm(delta), 1e-12))


class Adapter:
    """All targets and robot observations use MJCF actuator order, radians.

    ``target`` stores the pre-gravity-compensation command; ``applied_ctrl``
    stores the actual gravity-compensated actuator control returned by
    ``gravity_ctrl()`` and exposed as ``Obs.q_target_applied``.
    """

    e_max = 0.55
    slew_rad_s = 3.0
    workspace = np.array([[-0.85, -1.25, 0.65], [1.1, 1.25, 2.1]])
    clearance_m = 0.16

    def __init__(self, model, q):
        self.model = model
        self.data = mj.MjData(model)
        self.ids = model.actuator_trnid[:, 0]
        self.qa = model.jnt_qposadr[self.ids]
        self.va = model.jnt_dofadr[self.ids]
        names = [model.joint(i).name for i in self.ids]
        self.arm = {s: np.array([names.index(f"{s}_fr3v2_joint{i}") for i in range(1, 8)]) for s in SIDES}
        self.hand = {
            s: np.array([i for i, n in enumerate(names) if n.startswith(s + "_") and i not in self.arm[s]])
            for s in SIDES
        }
        self.arm_geoms = {
            s: np.array(
                [i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name.startswith(s + "_")]
            )
            for s in SIDES
        }
        self.target = vector(q, model.nu)
        self.applied_ctrl = self.target.copy()
        self.bias_events: tuple[str, ...] = ()
        self.goals = self.poses(q)

    def _forward(self, q):
        self.data.qpos[self.qa] = q
        mj.mj_kinematics(self.model, self.data)
        mj.mj_comPos(self.model, self.data)

    def _pose(self, side):
        body = self.data.body(side + "_hand_C_MC")
        rot = Rotation.from_matrix(body.xmat.reshape(3, 3))
        return np.r_[body.xpos + rot.apply(TCP_OFFSET), rot.as_quat()]

    def poses(self, q):
        self._forward(q)
        return {s: self._pose(s) for s in SIDES}

    def _ik(self, side, goal, q):
        # Seeded 6-DoF DLS IK on the assembled dual-arm+Sharpa model.
        # workcell.kinematics (solve_left_tcp / solve_right_tcp) solves on the
        # unmounted carrier model; keeping IK on the unified assembled model
        # shares the exact 69.5 mm TCP_OFFSET and palm flange quat="0 0 0 1".
        ids = self.arm[side]
        jac = np.zeros((6, self.model.nv))
        for _ in range(20):
            self._forward(q)
            pose = self._pose(side)
            err = np.r_[
                goal[:3] - pose[:3],
                (Rotation.from_quat(goal[3:]) * Rotation.from_quat(pose[3:]).inv()).as_rotvec(),
            ]
            if np.linalg.norm(err) < 1e-6:
                break
            mj.mj_jac(
                self.model, self.data, jac[:3], jac[3:], pose[:3], self.data.body(side + "_hand_C_MC").id
            )
            j = jac[:, self.va[ids]]
            q[ids] += limited(j.T @ np.linalg.solve(j @ j.T + 0.006**2 * np.eye(6), err), 0.08)

    def _clear(self, q):
        """Check inter-arm collider surface distance with a bounding-sphere prefilter."""
        self._forward(q)
        left, right = self.arm_geoms.values()
        centers = self.data.geom_xpos
        radii = self.model.geom_rbound
        delta = centers[left, None, :] - centers[right]
        radius = radii[left, None] + radii[right] + self.clearance_m
        for a, b in np.argwhere(np.sum(delta**2, axis=2) < radius**2):
            # The immobile base pair is 152 mm apart by construction.
            if not any(self.model.body_weldid[self.model.geom_bodyid[[left[a], right[b]]]]):
                continue
            if (
                mj.mj_geomDistance(self.model, self.data, left[a], right[b], self.clearance_m, None)
                < self.clearance_m
            ):
                return False
        return True

    def _apply_force_veto(self, result, q, forces, joint_lo, joint_hi, lower, upper, events):
        for s in SIDES:
            for f, g in GROUPS.items():
                if forces[s][f] < FORCE_LIMIT_N:
                    continue
                ids = self.hand[s][g]
                # Use the same aperture measure for either command interface.
                # For thumb/index this is pad separation; for the other digits
                # it is reach from the palm. Evaluate just this finger's motion.
                self._forward(q)
                other = s + "_index_elastomer" if f == "thumb" else s + "_thumb_elastomer"
                reference = (
                    self.data.geom(other).xpos
                    if f in ("thumb", "index")
                    else self.data.body(s + "_hand_C_MC").xpos
                ).copy()
                pad = self.data.geom(s + "_" + f + "_elastomer")
                aperture = np.linalg.norm(pad.xpos - reference)
                proposal = q.copy()
                proposal[ids] = result[ids]
                self._forward(proposal)
                if np.linalg.norm(pad.xpos - reference) < aperture - 1e-9:
                    veto_event = f"{s}.{f}.force_veto"
                    if veto_event not in events:
                        events.append(veto_event)
                    # Force veto strictly overrides slew/rollback toward a closing target:
                    # freeze at measured q (bounded only by actuator ctrlrange).
                    vetoed = np.clip(q[ids], joint_lo[ids], joint_hi[ids])
                    proposal[ids] = vetoed
                    self._forward(proposal)
                    vetoed_aperture = np.linalg.norm(pad.xpos - reference)
                    if np.any((vetoed < lower[ids]) | (vetoed > upper[ids])) or vetoed_aperture < aperture - 1e-9:
                        conflict_event = f"{s}.{f}.force_veto_conflict"
                        if conflict_event not in events:
                            events.append(conflict_event)
                    result[ids] = vetoed

    def command(self, action, q, forces):
        old = self.target
        result = old.copy()
        events = []
        poses = self.poses(old)
        goals = {s: p.copy() for s, p in poses.items()}
        for s, cmd in action.arms.items():
            if cmd is None:
                continue
            pose = poses[s]
            pos = np.clip(cmd.tcp_pose_w[:3], *self.workspace)
            if not np.array_equal(pos, cmd.tcp_pose_w[:3]):
                events.append(s + ".workspace")
            dp = pos - pose[:3]
            rot = Rotation.from_quat(pose[3:])
            dr = (Rotation.from_quat(cmd.tcp_pose_w[3:]) * rot.inv()).as_rotvec()
            goals[s] = np.r_[
                pose[:3] + limited(dp, cmd.max_lin_mps * DT),
                (Rotation.from_rotvec(limited(dr, cmd.max_ang_rps * DT)) * rot).as_quat(),
            ]
            if np.linalg.norm(dp) > cmd.max_lin_mps * DT or np.linalg.norm(dr) > cmd.max_ang_rps * DT:
                events.append(s + ".tcp_rate")
        if np.linalg.norm(goals["left"][:3] - goals["right"][:3]) < self.clearance_m:
            events.append("dual.clearance")
            goals = poses
        for s in SIDES:
            if not np.array_equal(goals[s], poses[s]):
                self._ik(s, goals[s], result)
        self.goals = goals
        for s, cmd in action.hands.items():
            ids = self.hand[s]
            if isinstance(cmd, JointHand):
                result[ids] = cmd.q_target
                continue
            start, end = endpoints(cmd.preset)
            direction = end - start
            for f, group in GROUPS.items():
                d = direction[group]
                # Seed the integrator from the *applied* previous command,
                # including after a veto or a switch from direct joint control.
                if d @ d < 1e-12:
                    result[ids[group]] = start[group]
                    continue
                prev = float(np.clip((old[ids[group]] - start[group]) @ d / (d @ d), 0, 1))
                delta = 0.4 * (cmd.force_n[f] - forces[s][f]) * DT if f in cmd.force_n else cmd.closure - prev
                cap = cmd.max_closure_rate * DT
                level = np.clip(prev + np.clip(delta, -cap, cap), 0, 1)
                if abs(delta) > cap or not 0 <= prev + np.clip(delta, -cap, cap) <= 1:
                    events.append(f"{s}.{f}.closure_limit")
                result[ids[group]] = start[group] + level * (end - start)[group]
        joint_lo, joint_hi = self.model.actuator_ctrlrange.T
        lower = np.maximum.reduce((joint_lo, old - self.slew_rad_s * DT, q - self.e_max))
        upper = np.minimum.reduce((joint_hi, old + self.slew_rad_s * DT, q + self.e_max))
        infeasible = lower > upper
        if np.any(infeasible):
            # External contact can move measured q beyond the slew envelope.
            # Recover toward measured q and expose the unsatisfiable contract.
            events.append("robot.infeasible_limits")
            recovery = np.clip(q, joint_lo, joint_hi)
            lower[infeasible] = upper[infeasible] = recovery[infeasible]
        for label, lo, hi in (
            ("ctrlrange", *self.model.actuator_ctrlrange.T),
            ("slew", old - self.slew_rad_s * DT, old + self.slew_rad_s * DT),
            ("tracking", q - self.e_max, q + self.e_max),
        ):
            clipped = np.clip(result, lo, hi)
            events.extend(f"{self.model.actuator(i).name}.{label}" for i in np.flatnonzero(result != clipped))
            result = clipped
        result = np.clip(result, lower, upper)
        self._apply_force_veto(result, q, forces, joint_lo, joint_hi, lower, upper, events)
        if not self._clear(result):
            events.append("dual.surface_clearance")
            result = np.clip(old, lower, upper)
            self._apply_force_veto(result, q, forces, joint_lo, joint_hi, lower, upper, events)
            if not self._clear(result):
                events.append("dual.infeasible_limits")
        self.target = result
        return result.copy(), tuple(events)

    def gravity_ctrl(self, q=None):
        self.data.qpos[self.qa] = self.target
        self.data.qvel[:] = 0
        mjcf.kinematics(self.model, self.data)
        ctrl = self.target.copy()
        for ids in self.arm.values():
            ctrl[ids] += self.data.qfrc_bias[self.va[ids]] / self.model.actuator_gainprm[ids, 0]
        events = []
        joint_lo, joint_hi = self.model.actuator_ctrlrange.T
        clipped = np.clip(ctrl, joint_lo, joint_hi)
        events.extend(f"{self.model.actuator(i).name}.bias_ctrlrange" for i in np.flatnonzero(ctrl != clipped))
        q_vec = self.target if q is None else vector(q, self.model.nu)
        lo = np.maximum(joint_lo, q_vec - self.e_max)
        hi = np.minimum(joint_hi, q_vec + self.e_max)
        infeasible = lo > hi
        if np.any(infeasible):
            events.append("robot.infeasible_limits")
            recovery = np.clip(q_vec, joint_lo, joint_hi)
            lo[infeasible] = hi[infeasible] = recovery[infeasible]
        bounded = np.clip(clipped, lo, hi)
        events.extend(
            f"{self.model.actuator(i).name}.bias_tracking" for i in np.flatnonzero(clipped != bounded)
        )
        clipped = bounded
        self.bias_events = tuple(events)
        self.applied_ctrl = clipped.copy()
        return clipped
