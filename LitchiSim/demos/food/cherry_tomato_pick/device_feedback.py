"""GPU contact feedback, transition history and observations for supported bunches."""

from __future__ import annotations

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.tomato_attachment_failure import Failure
from litchisim.engine.robot.workcell.fr3_device import D

from .device_control import Feedback, Pose

wp.set_module_options({"enable_backward": False})

Forces = wp.types.vector(length=5, dtype=float)
ArmQ = wp.types.vector(length=7, dtype=float)
Both = wp.types.vector(length=10, dtype=float)


@wp.struct
class Task:
    dt: D
    target: int
    support: int
    branch: int
    child: int
    pressed: int
    start: wp.vec3
    support_offset: wp.vec3
    left_center: wp.vec3d
    right_center: wp.vec3d
    point: wp.vec3
    anchor: wp.vec3
    grip: float
    support_grip: float
    support_radius: float
    reach: float
    hold: float
    support_N: float
    pinch_N: float
    keep_N: float
    break_N: float
    break_Nm: float
    closing_N: D
    retention_N: D
    alpha: D
    lift: float
    retention_steps: int
    drop_z: float


@wp.struct
class Signals:
    # Packed float32 fields are also exposed to the policy as CUDA tensor views.
    left_arm_q: ArmQ
    right_arm_q: ArmQ
    left_tcp_pose: wp.transform
    right_tcp_pose: wp.transform
    hand_closure: wp.vec2
    tomato_to_left_hand: wp.vec3
    support_to_right_hand: wp.vec3
    tomato_pos: wp.vec3
    tomato_quat: wp.quat
    tomato_lin_vel: wp.vec3
    tomato_ang_vel: wp.vec3
    attachment_error: wp.vec3
    attachment_load: float
    attachment_raw_load: float
    attachment_force_N: float
    attachment_torque_Nm: float
    break_force_N: float
    break_torque_Nm: float
    detached: float
    support_ready: float
    grasped: float
    harvest_distance: float
    left_contact_force_N: Forces
    left_target_contact_force_N: Forces
    right_contact_force_N: Forces
    contact_force_N: Both
    ik_failed: float
    dropped: float
    success: float
    branch_pose: wp.transform
    cluster_offset: wp.vec3
    right_stem_contact_force_N: Forces
    cluster_clearance_m: float
    hand_collision_blocked: float
    interhand_distance_m: float


@wp.kernel
def _update(
    tasks: wp.array(dtype=Task),
    time: D,
    mask: wp.array(dtype=wp.bool),
    q: wp.array(dtype=wp.transform),
    qd: wp.array(dtype=wp.spatial_vector),
    arms: wp.array(dtype=Pose),
    bonds: wp.array(dtype=Failure),
    total: wp.array(dtype=wp.vec3),
    contact: wp.array2d(dtype=wp.vec3),
    rows: wp.array(dtype=int),
    columns: wp.array(dtype=int),
    feedback: wp.array(dtype=Feedback),
    readings: wp.array(dtype=Signals),
    fruit: wp.array2d(dtype=float),
):
    world = wp.tid()
    if mask and not mask[world]:
        return
    p = tasks[world]
    body = world * (q.shape[0] // tasks.shape[0])
    row = world * rows.shape[0]
    start = world * columns.shape[0]
    s = Signals()
    fb = feedback[world]
    a = arms[2 * world]
    b = arms[2 * world + 1]
    joint = bonds[start + p.target]
    wrong = int(0)  # noqa: UP018, RUF046 - mutable Warp loop variable
    for i in range(columns.shape[0]):
        fruit[start + i, 0] = float(bonds[start + i].detached)
        fruit[start + i, 1] = wp.where(bonds[start + i].detached != 0, 0.0, bonds[start + i].filtered)
        if i != p.target and bonds[start + i].detached != 0:
            wrong = 1
    position = wp.transform_get_translation(q[body + p.child])
    if time < D(0.0):
        fb.ticks += 1
    if joint.detached != 0 and fb.released == 0:
        fb.released = 1
        fb.release_position = position
        fb.release_wrist = a.goal
        fb.release_time = wp.where(time >= D(0.0), time + p.dt, D(fb.ticks) * p.dt)
    fb.peak_load = wp.max(fb.peak_load, joint.filtered)
    if joint.detached == 0:
        s.attachment_load = joint.filtered
        s.attachment_raw_load = joint.raw
        s.attachment_force_N = joint.force_N
        s.attachment_torque_Nm = joint.torque_Nm
    s.detached = float(joint.detached)
    s.break_force_N = p.break_N
    s.break_torque_Nm = p.break_Nm
    for i in range(7):
        s.left_arm_q[i] = float(a.arm[i])
        s.right_arm_q[i] = float(b.arm[i])
    s.left_tcp_pose = wp.transform(
        wp.vec3(wp.transform_get_translation(a.tcp)),
        wp.quat(wp.transform_get_rotation(a.tcp)),
    )
    s.right_tcp_pose = wp.transform(
        wp.vec3(wp.transform_get_translation(b.tcp)),
        wp.quat(wp.transform_get_rotation(b.tcp)),
    )
    s.hand_closure = wp.vec2(float(a.grip), float(b.grip))
    s.ik_failed = float(a.failed)
    s.branch_pose = q[body + p.branch]
    origin = wp.transform_get_translation(s.branch_pose)
    s.cluster_offset = origin - p.start
    s.tomato_to_left_hand = position - wp.vec3(wp.transform_point(a.tcp, p.left_center))
    right_center = wp.vec3(wp.transform_point(b.tcp, p.right_center))
    s.support_to_right_hand = wp.transform_get_translation(q[body + p.pressed]) - right_center
    s.tomato_pos = position
    s.tomato_quat = wp.transform_get_rotation(q[body + p.child])
    s.tomato_lin_vel = wp.spatial_top(qd[body + p.child])
    s.tomato_ang_vel = wp.spatial_bottom(qd[body + p.child])
    s.attachment_error = origin + p.anchor - wp.transform_point(q[body + p.child], p.point)
    right_max = float(0.0)  # noqa: UP018 - mutable Warp loop variable
    opposed = float(0.0)  # noqa: UP018 - mutable Warp loop variable
    for i in range(5):
        # Closure sees every contact. Only the selected pair of fruits can
        # establish the measured grasp and support used for task success.
        pad = row + rows[i]
        link = row + rows[5 + i]
        f = wp.length(total[pad]) + wp.length(total[link])
        target = wp.length(contact[pad, columns[p.target]]) + wp.length(
            contact[link, columns[p.target]]
        )
        support = wp.length(contact[row + rows[10 + i], columns[p.support]])
        s.left_contact_force_N[i] = f
        s.left_target_contact_force_N[i] = target
        s.right_contact_force_N[i] = support
        s.contact_force_N[i] = f
        s.contact_force_N[i + 5] = support
        fb.peak_force = wp.max(fb.peak_force, wp.max(f, support))
        right_max = wp.max(right_max, support)
        if i > 0:
            opposed = wp.max(opposed, target)
    opposed = wp.min(s.left_target_contact_force_N[0], opposed)
    desired = wp.where(joint.detached != 0, p.retention_N, p.closing_N)
    # Integrate from the closure actually allowed by this tick's gripper command.
    for j in range(3):
        avg = fb.ema[j] + p.alpha * (D(s.left_contact_force_N[j]) - fb.ema[j])
        rate = wp.clamp(D(0.015) * (desired - avg), D(-0.5), D(0.5))
        if avg < D(0.1):
            rate = D(0.5)
        fb.ema[j] = avg
        fb.closure[j] = wp.clamp(fb.closure[j], D(0.0), D(1.15) * a.grip) + p.dt * rate

    if (
        float(b.grip) >= p.support_grip
        and wp.length(s.support_to_right_hand) <= p.support_radius
        and right_max >= p.support_N
    ):
        fb.supported = 1
    elif (
        float(b.grip) < p.support_grip
        or wp.length(origin + p.support_offset - right_center) > 2.0 * p.support_radius
    ):
        fb.supported = 0
    gap = wp.length(s.tomato_to_left_hand)
    grasp = int(float(a.grip) >= p.grip and gap <= p.reach and opposed >= p.pinch_N)
    fb.confirmed = wp.max(fb.confirmed, grasp)
    distance = 0.0
    if fb.released != 0:
        grasp = int(fb.confirmed != 0 and gap <= p.hold and opposed >= p.keep_N)
        distance = wp.length(position - origin)
    fb.retention = wp.where(fb.released != 0 and grasp != 0, fb.retention + 1, 0)
    fb.max_distance = wp.max(fb.max_distance, distance)
    if fb.retention >= p.retention_steps and fb.supported != 0 and distance >= p.lift:
        fb.success = 1
    if wrong != 0:
        fb.success = 0
    s.support_ready = float(fb.supported)
    s.grasped = float(grasp)
    s.harvest_distance = fb.max_distance
    s.dropped = float(position[2] < p.drop_z or (fb.released != 0 and gap > p.hold))
    s.success = float(fb.success)
    feedback[world] = fb
    readings[world] = s


def _settings(scene):
    cfg = scene.task_cfg
    c = scene.cluster
    p = Task()
    p.dt = scene.physics_dt
    p.target = c.target
    p.support = c.support
    p.branch = c.parent
    p.child = scene.solver._body_indices[scene.tomato_index]
    p.pressed = scene.solver._body_indices[scene.support_index]
    p.start = wp.vec3(*scene.tomato_start)
    p.support_offset = wp.vec3(*(scene.support_position_start - scene.tomato_start))
    p.anchor = wp.vec3(*(scene.anchor_start - scene.tomato_start))
    p.point = wp.vec3(*scene.params.local_point)
    p.left_center = wp.vec3d(*scene.robot._left_grasp_center_local)
    p.right_center = wp.vec3d(*scene.robot._right_grasp_center_local)
    p.grip = cfg["minimum_grip"]
    p.support_grip = cfg["minimum_support_grip"]
    p.support_radius = cfg["maximum_support_distance_m"]
    p.reach = cfg["maximum_grasp_distance_m"]
    p.hold = cfg["maximum_hold_distance_m"]
    p.support_N = cfg["minimum_support_contact_N"]
    p.pinch_N = cfg["minimum_bilateral_contact_N"]
    p.keep_N = cfg["minimum_retention_bilateral_contact_N"]
    p.break_N = scene.params.break_force_N
    p.break_Nm = scene.params.break_torque_Nm
    p.closing_N = cfg["harvest_contact_target_N"]
    p.retention_N = cfg["harvest_retention_contact_target_N"]
    p.alpha = float(-np.expm1(-scene.physics_dt / 0.03))
    p.lift = cfg["minimum_harvest_distance_m"]
    p.retention_steps = max(
        1, round(cfg["minimum_post_detach_hold_s"] / scene.physics_dt)
    )
    p.drop_z = cfg["drop_height_m"]
    return p


class Observations:
    def __init__(self, scene):
        self.device = scene.solver.model.device
        self.task = _settings(scene)
        self.tasks = wp.array([self.task] * scene.worlds, dtype=Task, device=self.device)
        self.signals = wp.zeros(scene.worlds, dtype=Signals, device=self.device)
        self.fruit = wp.zeros(
            (scene.worlds * len(scene.cluster.names), 2), dtype=float, device=self.device
        )

    def update(self, scene, t, mask=None):
        c = scene.cluster
        body = scene.solver.state_0
        ctrl = scene.controller
        wp.launch(
            _update,
            dim=scene.worlds,
            device=self.device,
            inputs=(
                self.tasks,
                t,
                mask,
                body.body_q,
                body.body_qd,
                ctrl.current,
                c.batch.state,
                c.sensor.total_force,
                c.sensor.force_matrix,
                c.rows,
                c.columns,
            ),
            outputs=(ctrl.feedback, self.signals, self.fruit),
        )

    @staticmethod
    def policy_batch(scenes):
        """Stack once per buffer so returned policy tensors survive the next step."""
        import torch

        layout = np.dtype(Signals.numpy_dtype())
        record = wp.types.vector(length=layout.itemsize // 4, dtype=wp.float32)
        raw = torch.cat(
            [
                wp.to_torch(s.observations.signals.view(record).view(wp.float32))
                for s in scenes
            ],
            dim=0,
        )
        values = Observations.unpack(raw)
        fruits = torch.stack([wp.to_torch(s.observations.fruit) for s in scenes])
        values["fruit_detached"] = fruits[:, :, 0]
        values["fruit_attachment_load"] = fruits[:, :, 1]
        if scenes[0].tactile_sensor is not None:
            values["tactile_pressure_Pa"] = torch.stack(
                [s.tactile_pressure() for s in scenes]
            )
        return values

    @staticmethod
    def unpack(raw):
        layout = np.dtype(Signals.numpy_dtype())
        values = {}
        for name, (dtype, offset) in layout.fields.items():
            if dtype.base != np.float32 or offset % 4:
                raise TypeError("The policy signal layout must be float32")
            values[name] = raw.narrow(1, offset // 4, dtype.itemsize // 4)
        return values

    def publish(self, scene):
        """Bring the completed frame to the recorder, renderer or verifier."""
        ctrl = scene.controller
        arms = ctrl.current.numpy()
        event = ctrl.feedback.numpy()[0]
        record = self.signals.numpy()[0]
        robot = scene.robot
        robot._set_kinematic_state(*arms["arm"], *arms["hand"])
        scene.left_tcp, scene.right_tcp = arms["goal"].copy()
        scene.left_grip, scene.right_grip = arms["grip"]
        robot.left_grip, robot.right_grip = scene.left_grip, scene.right_grip
        robot.ik_failed = bool(record["ik_failed"])
        scene.cluster.observe(scene)
        scene.max_attachment_load = float(event["peak_load"])
        scene.peak_contact_force_N = float(event["peak_force"])
        scene.support_engaged = bool(event["supported"])
        scene.grasp_confirmed = bool(event["confirmed"])
        scene.success_achieved = bool(event["success"])
        scene.max_harvest_distance = float(event["max_distance"])
        scene.retention_steps = int(event["retention"])
        scene.left_contact_force_N = record["left_contact_force_N"].copy()
        scene.left_target_contact_force_N = record["left_target_contact_force_N"].copy()
        scene.right_contact_force_N = record["right_contact_force_N"].copy()
        scene._signals = {
            name: np.atleast_1d(record[name]).copy() for name in record.dtype.names
        }
        scene._signals.update(scene.flexible_pedicel.signals())
        scene._signals["fruit_detached"] = scene.cluster.detached.copy()
        scene._signals["fruit_attachment_load"] = scene.cluster.loads.copy()
        if event["released"]:
            ctrl.release_position = event["release_position"].copy()
        scene._update_robot_visuals()
        scene._update_fruit_visuals()
