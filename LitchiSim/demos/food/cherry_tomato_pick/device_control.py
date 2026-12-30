"""Dual FR3 / Wuji2 control on the Newton device for the supported cluster.

The source MJCFs supply calibration, limits and initial poses at setup. No
host IK, contact reads or per-tick uploads are required to drive the hands.
"""

from __future__ import annotations

import mujoco
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.workcell.fr3_device import (
    Arm,
    D,
    Joints,
    arm_from_carrier,
    forward,
    solve,
)

from .press_motion import PHASES, _scripted_state

wp.set_module_options({"enable_backward": False})

Hand = wp.types.vector(length=20, dtype=D)
Digits = wp.types.vector(length=20, dtype=int)


@wp.struct
class Rig:
    arm: Arm
    mount: wp.transformd
    workspace_min: wp.vec3d
    workspace_max: wp.vec3d
    opened: Hand
    closed: Hand
    retention: Hand
    lower: Hand
    upper: Hand
    servo: Digits
    reference: Hand
    anchors: wp.array(dtype=wp.vec3d)
    axes: wp.array(dtype=wp.vec3d)
    geoms: wp.array(dtype=wp.transformd)
    path: wp.array2d(dtype=int)


@wp.struct
class Pose:
    goal: wp.transformd
    grip: D
    arm: Joints
    hand: Hand
    tcp: wp.transformd
    failed: int


@wp.struct
class Feedback:
    # The first three digits use independent force servos.
    ema: wp.vec3d
    closure: wp.vec3d
    released: int
    ticks: int
    release_time: D
    release_wrist: wp.transformd
    release_position: wp.vec3
    peak_force: float
    peak_load: float
    retention: int
    confirmed: int
    supported: int
    success: int
    max_distance: float


@wp.struct
class Motion:
    dt: D
    times: wp.array(dtype=D)
    poses: wp.array2d(dtype=wp.transformd)
    grips: wp.array2d(dtype=D)
    retreat: wp.vec3d
    duration: D
    force_control: int


@wp.func
def _script(m: Motion, t: D, side: int, fb: Feedback):
    # The only pre-planned inputs are the original phase endpoints.
    k = int(0)  # noqa: UP018, RUF046 - mutable Warp loop variable
    for j in range(1, m.times.shape[0] - 1):
        if t >= m.times[j]:
            k = j
    u = wp.clamp((t - m.times[k]) / (m.times[k + 1] - m.times[k]), D(0.0), D(1.0))
    grip_alpha = u * u * (D(3.0) - D(2.0) * u)
    grip = wp.lerp(m.grips[k, side], m.grips[k + 1, side], grip_alpha)
    alpha = wp.clamp(
        u * u * u * (D(10.0) + u * (D(-15.0) + D(6.0) * u)), D(0.0), D(1.0)
    )
    a = m.poses[k, side]
    b = m.poses[k + 1, side]
    p = wp.lerp(wp.transform_get_translation(a), wp.transform_get_translation(b), alpha)
    r = wp.quat_slerp(wp.transform_get_rotation(a), wp.transform_get_rotation(b), alpha)
    if side == 0 and fb.released != 0:
        # Retreat starts from the *measured event*, never a scheduled break.
        s = wp.clamp((t - fb.release_time) / m.duration, D(0.0), D(1.0))
        p = wp.transform_get_translation(fb.release_wrist) + m.retreat * (
            s * s * (D(3.0) - D(2.0) * s)
        )
        r = wp.transform_get_rotation(fb.release_wrist)
    return p, r, D(float(grip))


@wp.kernel
def _set_goal(current: wp.array(dtype=Pose), side: int, goal: wp.transformd, grip: D):
    a = current[side]
    a.goal = goal
    a.grip = grip
    current[side] = a


@wp.kernel
def _plan(
    rig: Rig,
    side: int,
    m: Motion,
    t: D,
    action: wp.array(dtype=float),
    fb: wp.array(dtype=Feedback),
    current: wp.array(dtype=Pose),
    planned: wp.array(dtype=Pose),
):
    world = wp.tid()
    slot = 2 * world + side
    a = current[slot]
    p = wp.transform_get_translation(a.goal)
    r = wp.transform_get_rotation(a.goal)
    grip = a.grip
    if t >= D(0.0):
        p, r, grip = _script(m, t, side, fb[world])
    else:
        idx = 5 * slot
        for j in range(3):
            p[j] += D(action[idx + j]) * m.dt
        yaw = wp.quat_from_axis_angle(
            wp.vec3d(D(0.0), D(0.0), D(1.0)), D(action[idx + 3]) * m.dt
        )
        r = wp.normalize(yaw * r)
        grip = wp.clamp(grip + D(action[idx + 4]) * m.dt, D(0.0), D(1.0))
    for j in range(3):
        p[j] = wp.clamp(p[j], rig.workspace_min[j], rig.workspace_max[j])
    a.goal = wp.transformd(p, r)
    a.grip = grip
    flange = a.goal * wp.transform_inverse(rig.mount)
    q, valid = solve(rig.arm, flange, a.arm, 180)
    a.arm = q
    a.failed = int(not valid)
    planned[slot] = a


@wp.kernel
def _joints(
    rig: Rig,
    side: int,
    m: Motion,
    retention: D,
    fb: wp.array(dtype=Feedback),
    planned: wp.array(dtype=Pose),
    current: wp.array(dtype=Pose),
):
    world = wp.tid()
    slot = 2 * world + side
    a = planned[slot]
    # Both arms hold their previous joint state on either IK failure.
    if planned[2 * world].failed != 0 or planned[2 * world + 1].failed != 0:
        a.arm = current[slot].arm
        a.failed = 1
    flange, _jac = forward(rig.arm, a.arm)
    # The original policy observes scipy's matrix-to-quaternion convention
    # on link8 *before* applying the mount. Keep the largest component positive.
    r = wp.transform_get_rotation(flange)
    dominant = r[0]
    for j in range(1, 4):
        if wp.abs(r[j]) > wp.abs(dominant):
            dominant = r[j]
    if dominant < D(0.0):
        r = -r
    a.tcp = wp.transformd(wp.transform_get_translation(flange), r) * rig.mount
    h = Hand()
    for j in range(20):
        amount = a.grip
        digit = rig.servo[j]
        if m.force_control != 0 and digit >= 0:
            amount = wp.clamp(fb[world].closure[digit], D(0.0), D(1.15) * a.grip)
        angle = rig.opened[j] + amount * (rig.closed[j] - rig.opened[j])
        if side == 0:
            angle += a.grip * retention * (rig.retention[j] - rig.closed[j])
        h[j] = wp.clamp(angle, rig.lower[j], rig.upper[j])
    a.hand = h
    current[slot] = a


@wp.func
def _hand_pose(g: Rig, a: Pose, geom: int):
    # Compose the calibrated MJCF hinges from the distal link to the wrist.
    x = g.geoms[geom]
    p = wp.transform_get_translation(x)
    r = wp.transform_get_rotation(x)
    for k in range(g.path.shape[1]):
        j = g.path[geom, k]
        if j < 0:
            break
        origin = g.anchors[j]
        dq = wp.quat_from_axis_angle(g.axes[j], a.hand[j] - g.reference[j])
        p = origin + wp.quat_rotate(dq, p - origin)
        r = dq * r
    return a.tcp * wp.transformd(p, wp.normalize(r))


@wp.kernel
def _boundaries(
    rig: Rig,
    side: int,
    current: wp.array(dtype=Pose),
    links: wp.array(dtype=wp.vec2i),
    dt: float,
    poses: wp.array2d(dtype=float),
    rates: wp.array2d(dtype=float),
):
    i = wp.tid()
    world = i // links.shape[0]
    link = links[i % links.shape[0]]
    if link[0] != side:
        return
    frame = _hand_pose(rig, current[2 * world + side], link[1])
    p = wp.vec3(wp.transform_get_translation(frame))
    r = wp.quat(wp.transform_get_rotation(frame))
    old = wp.quat(poses[i, 3], poses[i, 4], poses[i, 5], poses[i, 6])
    delta = wp.normalize(r * wp.quat_inverse(old))
    if delta[3] < 0.0:
        delta = -delta
    v = wp.vec3(delta[0], delta[1], delta[2])
    mag = wp.length(v)
    omega = v * (2.0 * wp.atan2(mag, delta[3]) / wp.max(mag, 1.0e-20) / dt)
    for j in range(3):
        rates[i, j] = (p[j] - poses[i, j]) / dt
        rates[i, j + 3] = omega[j]
        poses[i, j] = p[j]
    for j in range(4):
        poses[i, j + 3] = r[j]


def _rig(robot, side, device):
    kin = getattr(robot, side)
    m, data = kin.hand, kin.hand_data
    if (
        m.nq != 20
        or np.any(m.jnt_type != mujoco.mjtJoint.mjJNT_HINGE)
        or not np.array_equal(m.jnt_qposadr, np.arange(20))
    ):
        raise ValueError("Expected the official Wuji2 twenty-hinge hand")
    g = Rig()
    g.arm = arm_from_carrier(kin, side, device)
    g.mount = wp.transformd(
        wp.vec3d(*kin._mount_position), wp.quatd(*kin._mount_rotation.as_quat())
    )
    g.workspace_min = wp.vec3d(*robot.cfg[f"{side}_workspace_min"])
    g.workspace_max = wp.vec3d(*robot.cfg[f"{side}_workspace_max"])
    g.opened = Hand(*getattr(robot, f"{side}_open_q"))
    g.closed = Hand(*getattr(robot, f"{side}_closed_q"))
    g.retention = Hand(*robot.left_retention_q)
    limited = m.jnt_limited.astype(bool)
    g.lower = Hand(*np.where(limited, m.jnt_range[:, 0], -np.inf))
    g.upper = Hand(*np.where(limited, m.jnt_range[:, 1], np.inf))
    g.reference = Hand(*data.qpos)
    digits = np.full(20, -1, dtype=int)
    if side == "left":
        for name, idx in kin.canonical_qadr.items():
            for digit, prefix in enumerate(("thumb", "index", "middle")):
                if name.startswith(prefix):
                    digits[idx] = digit
    g.servo = Digits(*digits)
    paths = []
    for body in m.geom_bodyid:
        path = []
        while body:
            start = int(m.body_jntadr[body])
            path.extend(reversed(range(start, start + int(m.body_jntnum[body]))))
            body = m.body_parentid[body]
        paths.append(path)
    ancestors = np.full((len(paths), max(map(len, paths))), -1, dtype=np.int32)
    for i, path in enumerate(paths):
        ancestors[i, : len(path)] = path
    g.path = wp.array(ancestors, dtype=int, device=device)
    g.anchors = wp.array(data.xanchor, dtype=wp.vec3d, device=device)
    g.axes = wp.array(data.xaxis, dtype=wp.vec3d, device=device)
    quat = Rotation.from_matrix(data.geom_xmat.reshape(-1, 3, 3)).as_quat()
    g.geoms = wp.array(
        np.column_stack((data.geom_xpos, quat)), dtype=wp.transformd, device=device
    )
    return g


def _motion(scene):
    cfg, script = scene.cfg, scene.cfg["script"]
    times = [0.0] + [
        float(script[f"{phase}_end_s"])
        for phase in ("approach", "press", "reach", "close", "settle", "pull", "carry")
    ]
    if not np.all(np.diff(times) > 0) or len(times) != len(PHASES):
        raise ValueError("Expected strictly increasing press-and-pick phase times")
    frames = [_scripted_state(t, cfg, scene.robot) for t in times]
    device = scene.solver.model.device
    m = Motion()
    m.dt = scene.physics_dt
    m.times = wp.array(times, dtype=D, device=device)
    m.poses = wp.array(
        np.array([row[:2] for row in frames]), dtype=wp.transformd, device=device
    )
    m.grips = wp.array(np.array([row[2] for row in frames]), dtype=D, device=device)
    axis = np.asarray(script["pull_offset_m"], float)
    retreat = float(script.get("post_detach_retreat_m", 0))
    m.duration = float(script.get("post_detach_retreat_duration_s", 1.0))
    if m.duration <= 0 or (retreat and not np.linalg.norm(axis) > 0):
        raise ValueError(
            "Post-detach retreat needs a positive duration and pull direction"
        )
    m.retreat = wp.vec3d(*(axis * retreat / max(np.linalg.norm(axis), 1e-15)))
    m.force_control = int(scene.task_cfg.get("harvest_contact_control", False))
    return m, times, PHASES


class DeviceControl:
    """Device-side Cartesian, finger and IK state shared by the script and RL."""

    def __init__(self, scene):
        robot, solver = scene.robot, scene.solver
        if (
            scene.joint_control
            or robot.joint_demonstration is not None
            or robot.hand_clearance is not None
            or robot.left_tableware is not None
        ):
            raise ValueError(
                "The GPU cluster controller requires the Cartesian press-and-pick fixture"
            )
        self.release_position = None
        self.device = solver.model.device
        self.rigs = [_rig(robot, side, self.device) for side in ("left", "right")]
        self.motion, self.times, self.labels = _motion(scene)
        self.worlds = scene.worlds
        self.indices = scene.driven_indices
        self.poses, self.rates = solver.kinematic_buffers(self.indices)
        self.poses.assign(
            np.tile(np.column_stack((scene.previous_positions, scene.previous_quaternions)), (self.worlds, 1))
        )
        self.links = wp.array(
            [(int(p.side == "right"), p.source_id) for p in robot.collision_parts],
            dtype=wp.vec2i,
            device=self.device,
        )
        self.action = wp.zeros(10 * self.worlds, dtype=float, device=self.device)
        start = []
        for i, pose in enumerate(robot.tcp_poses()):
            a = Pose()
            a.tcp = wp.transformd(wp.vec3d(*pose[:3]), wp.quatd(*pose[3:]))
            a.goal = a.tcp
            a.arm = self.rigs[i].arm.reference
            a.hand = self.rigs[i].reference
            start.append(a)
        self.current = wp.array(start * self.worlds, dtype=Pose, device=self.device)
        self.planned = wp.empty_like(self.current)
        self.feedback = wp.zeros(self.worlds, dtype=Feedback, device=self.device)

    def phase_label(self, t):
        # For the recorder only. Controller transitions are evaluated on CUDA.
        from bisect import bisect_right

        return self.labels[bisect_right(self.times, t) - 1]

    def set_goals(self, left, right, grips):
        # Only reset or an explicitly supplied external pose goes through here.
        for i, pose in enumerate((left, right)):
            goal = wp.transformd(wp.vec3d(*pose[:3]), wp.quatd(*pose[3:]))
            wp.launch(
                _set_goal,
                dim=1,
                inputs=(self.current, i, goal, float(grips[i])),
                device=self.device,
            )
        self.action.zero_()

    def drive(self, scene, t):
        args = self.motion, t, self.action, self.feedback, self.current, self.planned
        for i, g in enumerate(self.rigs):
            wp.launch(_plan, dim=self.worlds, inputs=(g, i, *args), device=self.device)
        for i, g in enumerate(self.rigs):
            wp.launch(
                _joints,
                dim=self.worlds,
                inputs=(
                    g,
                    i,
                    self.motion,
                    scene.left_retention,
                    self.feedback,
                    self.planned,
                    self.current,
                ),
                device=self.device,
            )
            wp.launch(
                _boundaries,
                dim=self.worlds * len(self.indices),
                inputs=(g, i, self.current, self.links, scene.physics_dt),
                outputs=(self.poses, self.rates),
                device=self.device,
            )
        scene.solver.apply_kinematic_buffers(self.indices)
        scene.solver.sync_kinematics()
