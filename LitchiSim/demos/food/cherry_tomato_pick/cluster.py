"""Map the split bunch, hand contacts and supported stem to the CUDA attachment law."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.custom.tomato_attachment_failure import (
    AttachmentBatch,
    Bond,
)
from litchisim.engine.backend.newton_rigid import RigidContactSensorSpec

from .target_pedicel import TargetPedicel


@wp.kernel
def _pinches(
    q: wp.array(dtype=wp.transform),
    contact: wp.array2d(dtype=wp.vec3),
    rows: wp.array(dtype=int),
    columns: wp.array(dtype=int),
    thumbs: wp.array(dtype=int),
    parent: int,
    body_stride: int,
    min_force: float,
    min_steps: int,
    min_motion: float,
    min_angle: float,
    reference: wp.array(dtype=wp.transform),
    steps: wp.array(dtype=int),
    armed: wp.array(dtype=int),
):
    """Require opposing fingers of the same hand on the same fruit."""
    i = wp.tid()
    world = i // columns.shape[0]
    column = columns[i % columns.shape[0]]
    row = world * rows.shape[0]
    body = world * body_stride
    armed[i] = 0
    for hand in range(2):
        thumb = float(0.0)  # noqa: UP018 - mutable Warp loop variable
        other = float(0.0)  # noqa: UP018 - mutable Warp loop variable
        for finger in range(5):
            key = 10 * hand + finger
            force = wp.length(contact[row + rows[key], column]) + wp.length(
                contact[row + rows[key + 5], column]
            )
            if finger == 0:
                thumb = force
            else:
                other = wp.max(other, force)
        slot = 2 * i + hand
        if wp.min(thumb, other) < min_force:
            steps[slot] = 0
        else:
            current = wp.transform_inverse(q[body + parent]) * q[body + thumbs[hand]]
            if steps[slot] == 0:
                reference[slot] = current
            steps[slot] += 1
            delta = wp.transform_inverse(reference[slot]) * current
            angle = 2.0 * wp.acos(
                wp.min(1.0, wp.abs(wp.transform_get_rotation(delta)[3]))
            )
            moved = (
                wp.length(wp.transform_get_translation(delta)) >= min_motion
                or angle >= min_angle
            )
            if steps[slot] >= min_steps and moved:
                armed[i] = 1


@wp.kernel
def _damp_free_velocities(
    starts: wp.array(dtype=int),
    qd: wp.array(dtype=float),
    linear_scale: float,
    angular_scale: float,
    linear_max: float,
    angular_max: float,
):
    start = starts[wp.tid()]
    v = wp.vec3(qd[start], qd[start + 1], qd[start + 2]) * linear_scale
    w = wp.vec3(qd[start + 3], qd[start + 4], qd[start + 5]) * angular_scale
    if wp.length(v) > linear_max:
        v = wp.normalize(v) * linear_max
    if wp.length(w) > angular_max:
        w = wp.normalize(w) * angular_max
    for k in range(3):
        qd[start + k] = v[k]
        qd[start + 3 + k] = w[k]


def _hand_parts(robot):
    parts = []
    for side in ("left", "right"):
        parts.extend(robot.tactile_body_name(side, f) for f in robot.tactile_fingers)
        parts.extend(f"{side}_wuji2_{f}_distal" for f in robot.tactile_fingers)
    return parts


class SupportedCluster:
    """Independent joints on the fixed bunch. Selection affects scoring only."""

    def __init__(self, cfg, root, visuals, target_beam):
        from .backend import _split_target_pedicel_visual

        scene = cfg["scene"]
        if scene.get("support_mode", "fruit") != "fruit" or cfg.get(
            "harvest_sequence", {}
        ).get("enabled"):
            raise ValueError(
                "The interactive fixed cluster requires the single-pick fixture"
            )
        if target_beam is None:
            raise ValueError(
                "The interactive cluster requires flexible_pedicel.enabled"
            )
        metadata = json.loads((root / cfg["assets"]["visual_metadata"]).read_text())
        self.names = tuple(metadata["fruit_names"])
        target, support = scene["target_name"], scene["support_name"]
        self.target = self.names.index(target)
        self.support = self.names.index(support)
        self.bodies = dict.fromkeys(self.names)
        self.beams = {}
        self.points = {}
        self.extras = {}
        rotation = Rotation.from_quat(scene["cluster_quaternion_xyzw"])
        centres = metadata["part_centers_relative_to_target_m"]
        origin = np.asarray(centres[target])
        for name in self.names:
            if name == target:
                self.bodies[name] = "tomato"
                self.points[name] = np.asarray(cfg["attachment"]["tomato_local_point"])
                self.beams[name] = target_beam
                continue
            offset = np.asarray(centres[name]) - origin
            point = np.asarray(metadata["attachment_local_points_m"][name])
            self.points[name] = point
            if name == support:
                self.bodies[name] = "support_tomato"
                offset = rotation.inv().apply(scene["support_tomato_offset_m"])
            else:
                body = f"cluster_{name}"
                self.bodies[name] = body
                self.extras[name] = {"body": body, "offset": offset}
                if visuals:
                    visuals[body] = replace(
                        visuals[body], body_name=body, local_position=(0.0, 0.0, 0.0)
                    )
            local_cfg = deepcopy(cfg)
            local_cfg["scene"]["stem_anchor"] = np.asarray(
                scene["tomato_position"]
            ) + rotation.apply(offset + point)
            beam = TargetPedicel.from_config(local_cfg, root)
            beam.visual_name = f"flexible_stem_{name}"
            beam.calyx_visual_name = f"calyx_{name}"
            if visuals:
                branch, calyx = _split_target_pedicel_visual(
                    visuals["branch"], offset + point
                )
                visuals["branch"] = branch
                if calyx is not None:
                    visuals[beam.calyx_visual_name] = calyx
                beam.prepare_visual(visuals)
            self.beams[name] = beam
        self.visual_beams = {beam.visual_name: beam for beam in self.beams.values()}

    def contact_spec(self, robot):
        self.parts = _hand_parts(robot)
        return RigidContactSensorSpec(
            name="fruit_pinches",
            sensing_bodies=self.parts,
            counterpart_bodies=list(self.bodies.values()),
            measure_total=True,
        )

    def bind(self, scene):
        solver = scene.solver
        self.device = solver.model.device
        self.sensor = solver.contact_sensors["fruit_pinches"]

        def body(name):
            return solver._body_indices[scene.indices[name]]

        def ids(values):
            return wp.array(values, dtype=int, device=self.device)

        self.parent = body("branch")
        joints = [solver._body_joint_idx[body(n)] for n in self.bodies.values()]
        self.count = scene.worlds * len(self.names)
        stride = solver.model.joint_dof_count // scene.worlds
        starts = solver._joint_qd_starts[joints] + np.arange(scene.worlds)[:, None] * stride
        self.starts = ids(starts.ravel())
        scene_cfg = scene.scene_cfg
        self.damping = (
            float(np.exp(-scene_cfg["tomato_linear_damping"] * scene.physics_dt)),
            float(np.exp(-scene_cfg["tomato_angular_damping"] * scene.physics_dt)),
            float(scene_cfg["max_linear_velocity_m_s"]),
            float(scene_cfg["max_angular_velocity_rad_s"]),
        )
        parts = [body(n) for n in self.parts]
        # Newton preserves sensing order, then sorts counterpart IDs in each
        # world. Verify the entire layout before reusing the local column map.
        self.body_stride = stride = solver.model.body_count // scene.worlds
        offset = np.arange(scene.worlds)[:, None] * stride
        indices = self.sensor.sensing_indices[:len(parts)]
        columns = list(self.sensor.counterpart_indices[0])
        expected = np.asarray(columns) + offset
        if not np.array_equal(
            self.sensor.sensing_indices, (np.asarray(indices) + offset).ravel()
        ) or not np.array_equal(
            self.sensor.counterpart_indices, np.repeat(expected, len(parts), axis=0)
        ):
            raise ValueError("Each sensor row must address the fruits in its own world")
        self.rows = ids([indices.index(b) for b in parts])
        self.columns = ids([columns.index(body(self.bodies[n])) for n in self.names])
        self.thumbs = ids([parts[0], parts[10]])
        self.reference = wp.zeros(
            2 * self.count, dtype=wp.transform, device=self.device
        )
        self.steps = wp.zeros(2 * self.count, dtype=int, device=self.device)
        task = scene.task_cfg
        self.gates = (
            float(task["minimum_bilateral_contact_N"]),
            max(1, round(task["minimum_grasp_hold_s"] / scene.physics_dt)),
            float(task["minimum_harvest_command_motion_m"]),
            float(task["minimum_harvest_command_rotation_rad"]),
        )
        attachment = scene.cfg["attachment"]
        bonds = []
        for name in self.names:
            beam = self.beams[name]
            b = Bond()
            b.parent = self.parent
            b.child = body(self.bodies[name])
            b.command = scene.indices[self.bodies[name]]
            b.anchor = wp.vec3(*beam.tip_local)
            b.point = wp.vec3(*self.points[name])
            b.axis = wp.vec3(
                *(scene.break_axis_local / np.linalg.norm(scene.break_axis_local))
            )
            b.rest = wp.quat(*beam.rest_relative.as_quat())
            transform = np.kron(np.eye(2), beam.frame.as_matrix())
            b.stiffness = wp.spatial_matrix(
                *(transform @ beam.stiffness @ transform.T).ravel().tolist()
            )
            b.damping = wp.spatial_matrix(
                *(transform @ beam.damping @ transform.T).ravel().tolist()
            )
            b.strength = float(attachment["break_force_N"])
            b.friction = float(attachment["compression_friction"])
            bonds.append(b)
        self.batch = AttachmentBatch(
            bonds,
            device=self.device,
            dt=scene.physics_dt,
            ema_s=attachment["break_ema_time_constant_s"],
            overload_s=attachment["minimum_break_overload_s"],
            worlds=scene.worlds,
            body_stride=stride,
            command_stride=solver.n_bodies,
        )

    def apply(self, solver):
        q = solver.state_0.body_q
        wp.launch(
            _pinches,
            dim=self.count,
            device=self.device,
            inputs=(
                q,
                self.sensor.force_matrix,
                self.rows,
                self.columns,
                self.thumbs,
                self.parent,
                self.body_stride,
                *self.gates,
            ),
            outputs=(self.reference, self.steps, self.batch.armed),
        )
        self.batch.step(
            q,
            solver.state_0.body_qd,
            solver.model.body_com,
            solver._commanded_body_forces,
            solver._commanded_body_torques,
        )

    def damp(self, solver):
        # Same passive damping and speed limits for every free fruit, batched
        # across joints on the active device.
        for state in (solver.state_0, solver.state_1):
            wp.launch(
                _damp_free_velocities,
                dim=self.count,
                device=self.device,
                inputs=(self.starts, state.joint_qd, *self.damping),
            )
            solver._newton.eval_fk(solver.model, state.joint_q, state.joint_qd, state)

    def observe(self, scene):
        """Publish the completed step to task observations and render meshes."""
        state = self.batch.state.numpy()
        if (
            not np.isfinite(state["force_N"]).all()
            or not np.isfinite(state["torque_Nm"]).all()
        ):
            raise FloatingPointError("Nonfinite fruit response")
        self.detached = state["detached"].astype(bool)
        self.loads = state["filtered"].copy()
        i = self.target
        scene.detached = bool(self.detached[i])
        scene.attachment_load = 0.0 if scene.detached else float(self.loads[i])
        scene.max_attachment_load = max(scene.max_attachment_load, float(self.loads[i]))
        self.loads[self.detached] = 0.0
        scene.attachment_raw_load = 0.0 if scene.detached else float(state["raw"][i])
        scene.attachment_force_N = 0.0 if scene.detached else float(state["force_N"][i])
        scene.attachment_torque_Nm = (
            0.0 if scene.detached else float(state["torque_Nm"][i])
        )
        if not scene.visual_meshes:
            return
        solver = scene.solver
        # Only mesh reconstruction is done on the host. The displayed elastic
        # response is evaluated on the post-contact device poses.
        tips = self.batch.measure_elastic(solver.state_0.body_q).numpy()
        self.frame_poses = solver.state_0.body_q.numpy()
        branch = self.frame_poses[self.parent]
        position, orientation = branch[:3], branch[3:]
        rotation = Rotation.from_quat(orientation)
        for index, name in enumerate(self.names):
            beam = self.beams[name]
            beam.branch_position = position
            beam.branch_rotation = rotation
            beam.tip_wrench = beam.frame.inv().apply(tips[index].reshape(2, 3)).ravel()
            beam.deformation = beam.compliance @ beam.tip_wrench
            beam.validity_ratio = max(
                np.linalg.norm(beam.deformation[:2]) / beam.material.length_m,
                np.linalg.norm(beam.deformation[3:]),
            )
            beam.update_visual(solver, update_native=scene.update_newton_visuals)
