from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from litchisim.engine.robot.panda import (
    PandaURDF,
    apply_transform,
    load_obj_vertices,
    matrix_to_quat_xyzw,
    solve_ik_trajectory,
    transform_from_xyz_yaw,
)

from .geometry import RigidPose, quat_identity, rod_lines, scene_rigid_specs
from .storyboard import RodZipTieStoryboard, StoryboardFrame
from .timeline import smoothstep
from .zip_material import resolve_zip_tie_physics_config


@dataclass(frozen=True)
class PhysicsFrame:
    t: float
    phase: str
    rods: np.ndarray
    zip_points: np.ndarray
    rigid_poses: dict[str, RigidPose]
    tighten: float
    robot_q: dict[str, np.ndarray] = field(default_factory=dict)
    robot_finger_q: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ArmBox:
    arm: str
    link: str
    center_link: np.ndarray
    half_extents: np.ndarray


@dataclass
class ArmRuntime:
    name: str
    urdf: PandaURDF
    base_transform: np.ndarray
    rest_q: np.ndarray
    boxes: list[ArmBox]
    finger_open_q: float
    finger_closed_q: float
    ik_stride: int
    ik_iterations: int


class RodZipTiePhysics:
    """Physics layer for the rod_zip_tie demo.

    The Panda arms remain kinematic and are driven by the storyboard/IK path.
    In gripper-driven mode the rods and zip tie are not pulled toward a hidden
    storyboard curve; their motion comes from gripper constraints, gravity,
    internal curve constraints, and contact projection.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.storyboard = RodZipTieStoryboard(cfg)
        self.timeline = self.storyboard.timeline
        self.rigid_specs = scene_rigid_specs(cfg)
        self.rigid_names = [s.name for s in self.rigid_specs]
        self.dt = float(cfg.get("sim", {}).get("dt", 1.0 / 60.0))
        self.duration = float(cfg.get("sim", {}).get("duration", 17.0))
        self._pcfg = resolve_zip_tie_physics_config(cfg)
        self._arms = self._build_arms()
        first = self.storyboard.frame(0.0)
        self._rods = first.rods.copy()
        self._zip = first.zip_points.copy()
        self._zip_guide = first.zip_points.copy()
        self._rod_rest_lengths = np.linalg.norm(np.diff(self._rods, axis=1), axis=2).astype(np.float32)
        self._rod_anchor_start = self._rods[:, 0, :].copy()
        self._rod_anchor_end = self._rods[:, -1, :].copy()
        self._zip_rest_lengths = np.linalg.norm(np.diff(self._zip, axis=0), axis=1).astype(np.float32)
        self._rod_vel = np.zeros_like(self._rods)
        self._zip_vel = np.zeros_like(self._zip)
        self._zip_rest_bend = self._initial_rest_bends(self._zip)
        self._lock_slot_captured = False
        self._lock_slot_ratchet_progress = 0.0
        self._tail_grasp_captured = False
        self._prev_frame_zip: np.ndarray | None = None
        self._last_t = 0.0
        self._last_frame = self._make_frame_from_story(first, {}, {}, {})

    def _gripper_driven_motion(self) -> bool:
        mode = str(self._pcfg.get("motion_model", "guided")).strip().lower().replace("-", "_")
        return mode in {"gripper_driven", "physical", "real", "real_physics"}

    def _arm_collisions_enabled(self) -> bool:
        return bool(self._pcfg.get("arm_collision_enabled", self.cfg.get("arms", {}).get("collision_enabled", True)))

    @property
    def n_zip_points(self) -> int:
        return self.storyboard.n_zip_points

    @property
    def arms(self) -> list[ArmRuntime]:
        return self._arms

    def frame(self, t: float) -> PhysicsFrame:
        if t < self._last_t:
            self.reset()
        story = self.storyboard.frame(float(t))
        frame_dt = max(0.0, float(t) - float(self._last_t))
        diagnostics = self._advance_to(float(t), story, arm_boxes=[])
        diagnostics.update(self._apply_gripper_frame_settle(story, frame_dt))
        self._last_frame = self._make_frame_from_story(story, {}, {}, diagnostics)
        return self._last_frame

    def reset(self) -> None:
        first = self.storyboard.frame(0.0)
        self._rods = first.rods.copy()
        self._zip = first.zip_points.copy()
        self._zip_guide = first.zip_points.copy()
        self._rod_rest_lengths = np.linalg.norm(np.diff(self._rods, axis=1), axis=2).astype(np.float32)
        self._rod_anchor_start = self._rods[:, 0, :].copy()
        self._rod_anchor_end = self._rods[:, -1, :].copy()
        self._zip_rest_lengths = np.linalg.norm(np.diff(self._zip, axis=0), axis=1).astype(np.float32)
        self._rod_vel = np.zeros_like(self._rods)
        self._zip_vel = np.zeros_like(self._zip)
        self._zip_rest_bend = self._initial_rest_bends(self._zip)
        self._lock_slot_captured = False
        self._lock_slot_ratchet_progress = 0.0
        self._tail_grasp_captured = False
        self._prev_frame_zip = None
        self._last_t = 0.0
        self._last_frame = self._make_frame_from_story(first, {}, {}, {})

    def run(self, times: np.ndarray) -> tuple[list[PhysicsFrame], dict[str, np.ndarray], dict[str, np.ndarray]]:
        times = np.asarray(times, dtype=np.float32).reshape(-1)
        self.reset()
        render_arms = bool(self.cfg.get("arms", {}).get("render_panda", True))
        if self._arm_collisions_enabled() or render_arms:
            robot_q, finger_q = self._build_arm_trajectories(times)
        else:
            robot_q, finger_q = {}, {}
        frames: list[PhysicsFrame] = []
        use_arm_collisions = self._arm_collisions_enabled()
        for i, t_raw in enumerate(times):
            t = float(t_raw)
            story = self.storyboard.frame(t)
            arm_boxes = self._arm_boxes_for_frame(robot_q, finger_q, i) if use_arm_collisions and robot_q else []
            frame_dt = 0.0 if i == 0 else float(t - float(times[i - 1]))
            diagnostics = self._advance_to(t, story, arm_boxes=arm_boxes)
            diagnostics.update(self._apply_gripper_frame_settle(story, frame_dt))
            diagnostics.update({
                "arm_collision_bodies": int(sum(len(a.boxes) for a in self._arms)),
                "b_grasp_active": bool(diagnostics.get("b_tail_grasp_captured", False)),
                "ratchet_engaged": bool(diagnostics.get("lock_slot_captured", False)
                    and diagnostics.get("lock_slot_ratchet_progress", 0.0)
                    >= float(self.cfg["zip_tie"].get("lock_thread_engage_distance", .014))),
            })
            frame_robot_q = {name: arr[i].copy() for name, arr in robot_q.items()}
            frame_finger_q = {name: float(arr[i]) for name, arr in finger_q.items()}
            frames.append(self._make_frame_from_story(story, frame_robot_q, frame_finger_q, diagnostics))
        if frames:
            self._last_frame = frames[-1]
        return frames, robot_q, finger_q

    def cache_robot_meta(self) -> list[dict[str, Any]]:
        if not bool(self.cfg.get("arms", {}).get("render_panda", True)):
            return []
        robots = []
        for arm in self._arms:
            robots.append({
                "id": arm.name,
                "urdf": str(Path(self.cfg.get("arms", {}).get("urdf", "data/runtime/robots/franka_panda/panda.urdf"))),
                "base_transform": arm.base_transform.tolist(),
                "q_key": f"robot_q__{arm.name}",
                "finger_key": f"robot_finger_q__{arm.name}",
                "collision_bodies": len(arm.boxes),
            })
        return robots

    def _make_frame_from_story(
        self,
        story: StoryboardFrame,
        robot_q: dict[str, np.ndarray],
        robot_finger_q: dict[str, float],
        diagnostics: dict[str, Any],
    ) -> PhysicsFrame:
        poses = dict(story.rigid_poses)
        if self._zip.shape[0] > 0:
            head_pose = poses.get("zip_head", RigidPose(self._zip[0].astype(np.float32), quat_identity()))
            poses["zip_head"] = RigidPose(self._zip[0].astype(np.float32), head_pose.quat_xyzw.copy())
        return PhysicsFrame(
            float(story.t),
            story.phase,
            self._rods.astype(np.float32).copy(),
            self._zip.astype(np.float32).copy(),
            poses,
            float(story.tighten),
            robot_q,
            robot_finger_q,
            diagnostics,
        )

    def _advance_to(self, t: float, story: StoryboardFrame, *, arm_boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]]) -> dict[str, Any]:
        dt = max(0.0, float(t) - float(self._last_t))
        substeps = max(1, int(self._pcfg.get("substeps", 8)))
        if dt <= 0.0:
            sub_dt = 0.0
            substeps = 1
        else:
            sub_dt = dt / substeps
        diagnostics: dict[str, Any] = {}
        for _ in range(substeps):
            diagnostics = self._integrate(story, sub_dt, arm_boxes)
        self._last_t = float(t)
        return diagnostics

    def _integrate(self, story: StoryboardFrame, dt: float, arm_boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]]) -> dict[str, Any]:
        previous_zip = self._zip.copy()
        pcfg = self._pcfg
        target_rods = story.rods.astype(np.float32)
        raw_target_zip = story.zip_points.astype(np.float32)
        gripper_driven = self._gripper_driven_motion()
        target_zip = raw_target_zip if gripper_driven else self._filtered_zip_target(raw_target_zip, dt)
        gravity = float(pcfg.get("gravity", 9.81))
        rod_k = 0.0 if gripper_driven else float(pcfg.get("rod_follow_stiffness", 260.0))
        zip_k = 0.0 if gripper_driven else float(pcfg.get("zip_guide_stiffness", 180.0))
        rod_damp = float(pcfg.get("rod_damping", 16.0))
        zip_damp = float(pcfg.get("zip_damping", 11.0))
        zip_length_target = self._zip_rest_lengths if gripper_driven else target_zip
        zip_length_iters = max(1, int(pcfg.get("zip_length_iterations", 3)))
        zip_length_final_iters = max(1, int(pcfg.get("zip_length_final_iterations", zip_length_iters)))
        rod_length_iters = max(1, int(pcfg.get("rod_length_iterations", 2)))
        rod_length_final_iters = max(1, int(pcfg.get("rod_length_final_iterations", rod_length_iters)))

        if dt > 0.0:
            if rod_k > 0.0:
                self._rod_vel += (target_rods - self._rods) * (rod_k * dt)
            self._rod_vel[..., 2] -= gravity * float(pcfg.get("rod_gravity_scale", 0.04)) * dt
            self._rod_vel *= max(0.0, 1.0 - rod_damp * dt)
            self._rods += self._rod_vel * dt

            if zip_k > 0.0:
                zip_weights = self._zip_guide_weights(story.t, self._zip.shape[0])[:, None]
                self._zip_vel += (target_zip - self._zip) * (zip_k * dt) * zip_weights
            self._zip_vel[:, 2] -= gravity * float(pcfg.get("zip_gravity_scale", 0.025)) * dt
            self._zip_vel *= max(0.0, 1.0 - zip_damp * dt)
            self._zip += self._zip_vel * dt

        tt = self.timeline
        a_controls_head = tt.a_grasp_start <= story.t < tt.a_release_start
        head_anchor_active = a_controls_head
        b_tail_pin_weight = 0.0
        tail_grasp_start = max(tt.tail_under_end, tt.b_grasp_end - float(pcfg.get("zip_tail_grasp_start_offset", 0.32)))
        if story.t >= tail_grasp_start:
            b_tail_pin_weight = float(smoothstep(tail_grasp_start, tt.b_grasp_end, story.t))
        b_controls_tail = b_tail_pin_weight > 0.0
        if head_anchor_active:
            self._zip[0] = target_zip[0]
            self._zip_vel[0] = 0.0
        tail_grasp_error = 0.0
        tail_grasp_captured = False
        if b_controls_tail:
            weight = float(np.clip(b_tail_pin_weight, 0.0, 1.0))
            tail_grasp_error = self._pull_tail_to_gripper(target_zip, weight, dt)
            tail_grasp_captured = self._tail_grasp_is_captured(tail_grasp_error, weight)

        zip_first_pinned = head_anchor_active
        zip_last_pinned = tail_grasp_captured and bool(pcfg.get("zip_tail_grasp_hard_pin", False))
        self._relax_curve_lengths(self._zip, zip_length_target, pinned_first=zip_first_pinned, pinned_last=zip_last_pinned, iterations=zip_length_iters)
        flat_diag = self._apply_flat_strap_constraints(
            self._zip,
            target_zip,
            dt,
            pinned_first=zip_first_pinned,
            pinned_last=zip_last_pinned,
        )
        self._relax_curve_lengths(self._zip, zip_length_target, pinned_first=zip_first_pinned, pinned_last=zip_last_pinned, iterations=zip_length_iters)
        self._smooth_curve_bends(
            self._zip,
            target_zip,
            pinned_first=zip_first_pinned,
            pinned_last=zip_last_pinned,
            strength=float(pcfg.get("zip_bend_smoothing", 0.0)),
            iterations=int(pcfg.get("zip_bend_iterations", 2)),
        )
        self._relax_curve_lengths(self._zip, zip_length_target, pinned_first=zip_first_pinned, pinned_last=zip_last_pinned, iterations=max(1, zip_length_iters // 2))
        if b_controls_tail:
            weight = float(np.clip(b_tail_pin_weight, 0.0, 1.0))
            tail_grasp_error = self._pull_tail_to_gripper(target_zip, weight, dt)
            tail_grasp_captured = self._tail_grasp_is_captured(tail_grasp_error, weight)
            zip_last_pinned = tail_grasp_captured and bool(pcfg.get("zip_tail_grasp_hard_pin", False))
        for i in range(self._rods.shape[0]):
            rod_length_target = self._rod_rest_lengths[i] if gripper_driven else target_rods[i]
            self._relax_curve_lengths(self._rods[i], rod_length_target, pinned_first=True, pinned_last=True, iterations=rod_length_iters)
            if gripper_driven:
                self._rods[i, 0] = self._rod_anchor_start[i]
                self._rods[i, -1] = self._rod_anchor_end[i]
            else:
                self._rods[i, 0] = target_rods[i, 0]
                self._rods[i, -1] = target_rods[i, -1]
            self._rod_vel[i, 0] = 0.0
            self._rod_vel[i, -1] = 0.0

        zip_block_contacts = self._project_blocks(self._zip, float(self.cfg["zip_tie"].get("radius", 0.0028)))
        zip_arm_ignore_links = set(self.cfg.get("arms", {}).get("zip_contact_ignore_links", ["panda_hand", "panda_leftfinger", "panda_rightfinger"]))
        zip_arm_contacts = 0
        zip_arm_strength = float(pcfg.get("zip_arm_projection_strength", pcfg.get("arm_projection_strength", 0.35)))
        for _ in range(max(1, int(pcfg.get("zip_arm_projection_iterations", 1)))):
            contacts = self._project_arm_boxes(
                self._zip,
                arm_boxes,
                float(self.cfg["zip_tie"].get("radius", 0.0028)),
                strength=zip_arm_strength,
                ignore_links=zip_arm_ignore_links,
            )
            zip_arm_contacts += contacts
            if contacts == 0:
                break
        rod_arm_contacts = self._project_arm_boxes(self._rods.reshape(-1, 3), arm_boxes, float(self.cfg["rods"].get("radius", 0.006)), strength=float(pcfg.get("arm_projection_strength", 0.20)))
        zip_rod_contacts = 0
        for _ in range(max(1, int(pcfg.get("zip_rod_projection_iterations", 1)))):
            zip_rod_contacts += self._project_zip_rods(
                pinned_first=zip_first_pinned,
                pinned_last=zip_last_pinned,
                prefer_under=story.t < tt.wrap_top_end,
            )
        for _ in range(max(0, int(pcfg.get("zip_rod_segment_projection_iterations", 1)))):
            zip_rod_contacts += self._project_zip_rod_segment_samples(
                pinned_first=zip_first_pinned,
                pinned_last=zip_last_pinned,
                prefer_under=story.t < tt.wrap_top_end,
            )
        zip_anti_fold_repairs = 0
        zip_anti_fold_repairs += self._untangle_curve_reversals(
            self._zip,
            self._zip_vel,
            pinned_first=zip_first_pinned,
            pinned_last=zip_last_pinned,
            angle_deg=float(pcfg.get("zip_reversal_angle_deg", 145.0)),
            iterations=int(pcfg.get("zip_untangle_iterations", 3)),
        )
        self._smooth_curve_bends(
            self._zip,
            target_zip,
            pinned_first=zip_first_pinned,
            pinned_last=zip_last_pinned,
            strength=float(pcfg.get("zip_post_contact_smoothing", 0.0)),
            iterations=int(pcfg.get("zip_post_contact_iterations", 0)),
        )
        self._relax_curve_lengths(self._zip, zip_length_target, pinned_first=zip_first_pinned, pinned_last=zip_last_pinned, iterations=max(1, zip_length_iters // 2))
        zip_rod_contacts += self._project_zip_rods(
            pinned_first=zip_first_pinned,
            pinned_last=zip_last_pinned,
            prefer_under=story.t < tt.wrap_top_end,
        )
        zip_block_contacts += self._project_blocks(self._zip, float(self.cfg["zip_tie"].get("radius", 0.0028)))
        table_z = float(self.cfg["rods"].get("table_z", 0.0))
        zip_radius = float(self.cfg["zip_tie"].get("radius", 0.0028))
        rod_radius = float(self.cfg["rods"].get("radius", 0.006))
        zip_table_contacts = self._project_table(self._zip, table_z, zip_radius)
        rod_table_contacts = self._project_table(self._rods.reshape(-1, 3), table_z, rod_radius)
        zip_rod_contacts += self._project_zip_rod_sample_safety(pinned_first=zip_first_pinned, pinned_last=zip_last_pinned)
        for _ in range(max(1, int(pcfg.get("zip_rod_segment_final_iterations", 3)))):
            zip_rod_contacts += self._project_zip_rod_segment_samples(
                pinned_first=zip_first_pinned,
                pinned_last=zip_last_pinned,
                prefer_under=story.t < tt.wrap_top_end,
            )
        if story.t < tt.feed_lock_end:
            self._redistribute_curve_samples(
                self._zip,
                pinned_first=zip_first_pinned,
                pinned_last=zip_last_pinned,
                strength=float(pcfg.get("zip_arc_redistribute_strength", 0.65)),
                iterations=int(pcfg.get("zip_arc_redistribute_iterations", 1)),
            )
        zip_anti_fold_repairs += self._untangle_curve_reversals(
            self._zip,
            self._zip_vel,
            pinned_first=zip_first_pinned,
            pinned_last=zip_last_pinned,
            angle_deg=float(pcfg.get("zip_reversal_angle_deg", 145.0)),
            iterations=int(pcfg.get("zip_final_untangle_iterations", 2)),
        )
        self._smooth_curve_bends(
            self._zip,
            target_zip,
            pinned_first=zip_first_pinned,
            pinned_last=zip_last_pinned,
            strength=float(pcfg.get("zip_final_bend_smoothing", 0.0)),
            iterations=int(pcfg.get("zip_final_bend_iterations", 0)),
        )
        lock_tail_pinned = 0
        lock_slot_diag = self._empty_lock_slot_diagnostics()
        lock_tail_pin_enabled = bool(pcfg.get("lock_tail_pin_enabled", not gripper_driven))
        if lock_tail_pin_enabled and story.t >= tt.align_lock_end:
            lock_tail_pinned = self._pin_lock_tail_segment(target_zip, story.t)
            if lock_tail_pinned > 0:
                zip_anti_fold_repairs += self._untangle_curve_reversals(
                    self._zip,
                    self._zip_vel,
                    pinned_first=zip_first_pinned,
                    pinned_last=zip_last_pinned,
                    angle_deg=float(pcfg.get("zip_reversal_angle_deg", 145.0)),
                    iterations=int(pcfg.get("zip_post_pin_untangle_iterations", 2)),
                )
        if head_anchor_active:
            self._pin_zip_head_neck(target_zip)
        fold_repairs = 0
        short_segment_repairs = 0
        fold_disable_start = float(pcfg.get("zip_fold_repair_disable_after", 1.0e9))
        if story.t < fold_disable_start:
            fold_target = self._local_smooth_target(self._zip) if gripper_driven else target_zip
            fold_repairs = self._repair_curve_folds(self._zip, fold_target, pinned_first=zip_first_pinned, pinned_last=zip_last_pinned)
        post_fold_length_iterations = int(pcfg.get("zip_post_fold_length_iterations", 3 if gripper_driven else 0))
        if post_fold_length_iterations > 0:
            self._relax_curve_lengths(
                self._zip,
                zip_length_target,
                pinned_first=zip_first_pinned,
                pinned_last=zip_last_pinned,
                iterations=post_fold_length_iterations,
            )
            if gripper_driven:
                short_segment_repairs = self._separate_short_segments(
                    self._zip,
                    self._zip_rest_lengths,
                    pinned_first=zip_first_pinned,
                    pinned_last=zip_last_pinned,
                    min_ratio=float(pcfg.get("zip_min_segment_rest_ratio", 0.55)),
                    iterations=int(pcfg.get("zip_min_segment_iterations", 2)),
                )
                self._relax_curve_lengths(
                    self._zip,
                    zip_length_target,
                    pinned_first=zip_first_pinned,
                    pinned_last=zip_last_pinned,
                    iterations=1,
                )
        self._relax_curve_lengths(
            self._zip,
            zip_length_target,
            pinned_first=zip_first_pinned,
            pinned_last=zip_last_pinned,
            iterations=zip_length_final_iters,
        )
        for i in range(self._rods.shape[0]):
            rod_length_target = self._rod_rest_lengths[i] if gripper_driven else target_rods[i]
            self._relax_curve_lengths(self._rods[i], rod_length_target, pinned_first=True, pinned_last=True, iterations=rod_length_final_iters)
            if gripper_driven:
                self._rods[i, 0] = self._rod_anchor_start[i]
                self._rods[i, -1] = self._rod_anchor_end[i]
            else:
                self._rods[i, 0] = target_rods[i, 0]
                self._rods[i, -1] = target_rods[i, -1]
            self._rod_vel[i, 0] = 0.0
            self._rod_vel[i, -1] = 0.0

        lock_slot_start = float(self.cfg.get("zip_tie", {}).get("lock_slot_start_time", tt.align_lock_end))
        if story.t >= lock_slot_start:
            lock_slot_diag = self._apply_lock_slot_constraint(story.t)
            if int(lock_slot_diag.get("lock_slot_contacts", 0)) > 0:
                self._relax_curve_lengths(
                    self._zip,
                    zip_length_target,
                    pinned_first=zip_first_pinned,
                    pinned_last=zip_last_pinned,
                    iterations=max(1, zip_length_final_iters // 2),
                )
                post_slot_diag = self._apply_lock_slot_constraint(story.t)
                post_slot_diag["lock_slot_contacts"] = int(lock_slot_diag.get("lock_slot_contacts", 0)) + int(post_slot_diag.get("lock_slot_contacts", 0))
                post_slot_diag["lock_slot_active_points"] = max(
                    int(lock_slot_diag.get("lock_slot_active_points", 0)),
                    int(post_slot_diag.get("lock_slot_active_points", 0)),
                )
                lock_slot_diag = post_slot_diag
            post_slot_iters = int(pcfg.get("zip_post_slot_untangle_iterations", 0))
            if post_slot_iters > 0:
                zip_anti_fold_repairs += self._untangle_curve_reversals(
                    self._zip,
                    self._zip_vel,
                    pinned_first=zip_first_pinned,
                    pinned_last=zip_last_pinned,
                    angle_deg=float(pcfg.get("zip_reversal_angle_deg", 145.0)),
                    iterations=post_slot_iters,
                )
                self._relax_curve_lengths(
                    self._zip,
                    zip_length_target,
                    pinned_first=zip_first_pinned,
                    pinned_last=zip_last_pinned,
                    iterations=max(1, zip_length_final_iters // 2),
                )

        if b_controls_tail:
            weight = float(np.clip(b_tail_pin_weight, 0.0, 1.0))
            tail_grasp_error = self._pull_tail_to_gripper(target_zip, weight, dt)
            tail_grasp_captured = self._tail_grasp_is_captured(tail_grasp_error, weight)
            zip_last_pinned = tail_grasp_captured and bool(pcfg.get("zip_tail_grasp_hard_pin", False))
            self._relax_curve_lengths(
                self._zip,
                zip_length_target,
                pinned_first=zip_first_pinned,
                pinned_last=zip_last_pinned,
                iterations=max(1, zip_length_final_iters // 2),
            )
            post_tail_iters = int(pcfg.get("zip_post_tail_pull_untangle_iterations", 0))
            if post_tail_iters > 0:
                zip_anti_fold_repairs += self._untangle_curve_reversals(
                    self._zip,
                    self._zip_vel,
                    pinned_first=zip_first_pinned,
                    pinned_last=zip_last_pinned,
                    angle_deg=float(pcfg.get("zip_reversal_angle_deg", 145.0)),
                    iterations=post_tail_iters,
                )
                self._relax_curve_lengths(
                    self._zip,
                    zip_length_target,
                    pinned_first=zip_first_pinned,
                    pinned_last=zip_last_pinned,
                    iterations=max(1, zip_length_final_iters // 2),
                )
            if story.t >= lock_slot_start:
                post_tail_slot_diag = self._apply_lock_slot_constraint(story.t)
                post_tail_contacts = int(post_tail_slot_diag.get("lock_slot_contacts", 0))
                if post_tail_contacts > 0:
                    lock_slot_diag["lock_slot_contacts"] = int(lock_slot_diag.get("lock_slot_contacts", 0)) + post_tail_contacts
                    lock_slot_diag["lock_slot_active_points"] = max(
                        int(lock_slot_diag.get("lock_slot_active_points", 0)),
                        int(post_tail_slot_diag.get("lock_slot_active_points", 0)),
                    )
                    lock_slot_diag["lock_slot_radial_error"] = float(post_tail_slot_diag.get("lock_slot_radial_error", lock_slot_diag.get("lock_slot_radial_error", 0.0)))
                    lock_slot_diag["lock_slot_progress"] = float(post_tail_slot_diag.get("lock_slot_progress", lock_slot_diag.get("lock_slot_progress", 0.0)))
                    self._relax_curve_lengths(
                        self._zip,
                        zip_length_target,
                        pinned_first=zip_first_pinned,
                        pinned_last=zip_last_pinned,
                        iterations=max(1, zip_length_final_iters // 2),
                    )

        end_untangle_iters = int(pcfg.get("zip_end_untangle_iterations", 0))
        if end_untangle_iters > 0:
            zip_anti_fold_repairs += self._untangle_curve_reversals(
                self._zip,
                self._zip_vel,
                pinned_first=zip_first_pinned,
                pinned_last=zip_last_pinned,
                angle_deg=float(pcfg.get("zip_reversal_angle_deg", 145.0)),
                iterations=end_untangle_iters,
            )
            self._relax_curve_lengths(
                self._zip,
                zip_length_target,
                pinned_first=zip_first_pinned,
                pinned_last=zip_last_pinned,
                iterations=max(1, zip_length_final_iters // 2),
            )

        if head_anchor_active:
            self._zip[0] = target_zip[0]
            self._zip_vel[0] = 0.0
        if b_controls_tail and bool(pcfg.get("zip_tail_grasp_hard_pin", False)):
            self._zip[-1] = target_zip[-1]
            self._zip_vel[-1] = 0.0
            tail_grasp_error = 0.0
            tail_grasp_captured = True
            zip_last_pinned = True

        swept_contacts = self._guard_rod_crossings(previous_zip, zip_first_pinned, zip_last_pinned)
        constraint_iterations = 0
        length_residual = 0.0
        if gripper_driven:
            # Finish by solving lengths and contact together. Applying contact
            # only after an unconstrained chain reconstruction leaves stretched
            # edges at the obstacle even when a feasible loop exists.
            tolerance = float(pcfg.get("zip_constraint_length_tolerance", .0075))
            maximum = int(pcfg.get("zip_constraint_solve_iterations", 32))
            limit = max(maximum, int(pcfg.get("zip_constraint_iteration_limit", 128)))
            relaxed = float(pcfg.get("zip_constraint_relaxed_tolerance", .04))
            for iteration in range(limit + 1):
                lengths = np.linalg.norm(np.diff(self._zip, axis=0), axis=1)
                length_residual = float(np.max(abs(lengths / self._zip_rest_lengths - 1)))
                total_residual = abs(float(lengths.sum() / self._zip_rest_lengths.sum()) - 1)
                converged = length_residual <= tolerance
                bounded_fallback = iteration >= maximum and length_residual <= relaxed and total_residual <= tolerance
                if converged or bounded_fallback or iteration == limit:
                    break
                before_projection = self._zip.copy()
                self._relax_curve_lengths(self._zip, self._zip_rest_lengths,
                    pinned_first=zip_first_pinned, pinned_last=zip_last_pinned,
                    iterations=int(pcfg.get("zip_constraint_length_sweeps", 16)))
                if story.t >= lock_slot_start:
                    self._apply_lock_slot_constraint(story.t)
                swept_contacts += self._guard_rod_crossings(
                    before_projection, zip_first_pinned, zip_last_pinned)
                constraint_iterations += 1
        arm_block_contacts = self._count_arm_block_contacts(arm_boxes)
        arm_table_contacts = self._count_arm_table_contacts(arm_boxes, table_z)
        zip_rod_contact_count = self._count_zip_rod_contacts()
        rod_rod_contacts = self._count_rod_rod_contacts()
        min_rod_z = float(self._rods[..., 2].min())
        min_zip_z = float(self._zip[:, 2].min())

        return {
            "zip_rod_swept_contacts": swept_contacts,
            "zip_constraint_iterations": constraint_iterations,
            "zip_length_residual": length_residual,
            "table_contacts": int(zip_table_contacts + rod_table_contacts),
            "zip_table_contacts": int(zip_table_contacts),
            "rod_table_contacts": int(rod_table_contacts),
            "zip_block_contacts": int(zip_block_contacts),
            "motion_model": str(pcfg.get("motion_model", "guided")),
            "zip_target_guide_enabled": bool(zip_k > 0.0),
            "rod_target_guide_enabled": bool(rod_k > 0.0),
            "zip_arm_contacts": int(zip_arm_contacts),
            "rod_arm_contacts": int(rod_arm_contacts),
            "arm_block_contacts": int(arm_block_contacts),
            "arm_table_contacts": int(arm_table_contacts),
            "zip_rod_contacts": int(zip_rod_contact_count),
            "zip_rod_projection_contacts": int(zip_rod_contacts),
            "rod_rod_contacts": int(rod_rod_contacts),
            "a_grasp_active": bool(a_controls_head),
            "b_tail_pin_active": bool(b_controls_tail and pcfg.get("zip_tail_grasp_hard_pin", False)),
            "b_tail_drive_active": bool(b_controls_tail),
            "b_tail_pin_weight": float(b_tail_pin_weight),
            "b_tail_grasp_error": float(tail_grasp_error),
            "b_tail_grasp_captured": bool(tail_grasp_captured),
            "head_anchor_active": bool(head_anchor_active),
            "lock_tail_pinned_points": int(lock_tail_pinned),
            **lock_slot_diag,
            "min_rod_z": min_rod_z,
            "min_zip_z": min_zip_z,
            "min_rod_table_clearance": float(min_rod_z - (table_z + rod_radius)),
            "min_zip_table_clearance": float(min_zip_z - (table_z + zip_radius)),
            "zip_fold_repairs": int(fold_repairs),
            "zip_short_segment_repairs": int(short_segment_repairs),
            "zip_anti_fold_repairs": int(zip_anti_fold_repairs),
            **flat_diag,
        }

    def _filtered_zip_target(self, raw_target: np.ndarray, dt: float) -> np.ndarray:
        if self._zip_guide.shape != raw_target.shape:
            self._zip_guide = raw_target.copy()
            return self._zip_guide
        if dt <= 0.0:
            return self._zip_guide
        hz = float(self._pcfg.get("zip_target_filter_hz", 12.0))
        max_speed = float(self._pcfg.get("zip_target_max_speed", 0.90))
        alpha = 1.0 - float(np.exp(-max(0.0, hz) * dt))
        delta = (raw_target - self._zip_guide) * alpha
        if max_speed > 0.0:
            max_step = max_speed * dt
            dist = np.linalg.norm(delta, axis=1)
            scale = np.ones_like(dist)
            mask = dist > max_step
            scale[mask] = max_step / np.maximum(dist[mask], 1.0e-8)
            delta = delta * scale[:, None]
        self._zip_guide += delta.astype(np.float32)
        return self._zip_guide

    def _zip_guide_weights(self, t: float, n: int) -> np.ndarray:
        s = np.linspace(0.0, 1.0, int(n), dtype=np.float32)
        if t < self.timeline.b_grasp_end:
            tail_free = float(self._pcfg.get("zip_ungrasped_tail_guide_weight", 0.16))
            base = tail_free + (1.0 - tail_free) * (1.0 - s) ** 1.7
        else:
            base = np.ones(int(n), dtype=np.float32)
        if self.timeline.b_grasp_end <= t < self.timeline.align_lock_end:
            interior = float(self._pcfg.get("zip_prelock_interior_guide_weight", 0.18))
            edge_power = float(self._pcfg.get("zip_prelock_endpoint_power", 2.2))
            edge = np.abs(2.0 * s - 1.0) ** edge_power
            prelock = interior + (1.0 - interior) * edge
            blend = smoothstep(self.timeline.b_grasp_end, self.timeline.b_grasp_end + 0.45, t)
            base = ((1.0 - blend) * base + blend * prelock).astype(np.float32)
        release_u = smoothstep(self.timeline.a_release_start, self.timeline.a_release_end, t)
        if release_u <= 0.0:
            return base.astype(np.float32)
        head_free = float(self._pcfg.get("zip_released_head_guide_weight", 0.22))
        released = head_free + (1.0 - head_free) * s ** 1.25
        return ((1.0 - release_u) * base + release_u * released).astype(np.float32)

    def _last_diagnostics(self) -> dict[str, Any]:
        gripper_driven = self._gripper_driven_motion()
        return {
            "arm_collision_bodies": int(sum(len(a.boxes) for a in self._arms)),
            "motion_model": str(self._pcfg.get("motion_model", "guided")),
            "zip_target_guide_enabled": bool((not gripper_driven) and float(self._pcfg.get("zip_guide_stiffness", 0.0)) > 0.0),
            "rod_target_guide_enabled": bool((not gripper_driven) and float(self._pcfg.get("rod_follow_stiffness", 0.0)) > 0.0),
            **self._empty_lock_slot_diagnostics(),
            "min_rod_z": float(self._rods[..., 2].min()),
            "min_zip_z": float(self._zip[:, 2].min()),
        }

    def _apply_gripper_frame_settle(self, story: StoryboardFrame, frame_dt: float) -> dict[str, Any]:
        diag = {
            "zip_stabilize_alpha": 0.0,
            "zip_stabilize_limited_points": 0,
            "zip_stabilize_max_frame_motion": 0.0,
            "zip_settle_alpha": 0.0,
            "zip_settle_limited_points": 0,
            "zip_settle_max_frame_motion": 0.0,
        }
        if not self._gripper_driven_motion() or not bool(self._pcfg.get("zip_frame_settle_enabled", True)):
            self._prev_frame_zip = self._zip.copy()
            return diag
        if self._prev_frame_zip is None or self._prev_frame_zip.shape != self._zip.shape:
            self._prev_frame_zip = self._zip.copy()
            return diag

        pcfg = self._pcfg
        previous = self._prev_frame_zip.astype(np.float64)
        head_pinned = self.timeline.a_grasp_start <= story.t < self.timeline.a_release_start
        tail_pinned = story.t >= self.timeline.b_grasp_end

        def limit_frame_motion(*, begin: int, end: int, max_motion: float, strength: float) -> np.ndarray:
            current = self._zip.astype(np.float64)
            moving = np.zeros(self._zip.shape[0], dtype=bool)
            if end <= begin or max_motion <= 0.0 or strength <= 0.0:
                return moving
            delta = current[begin:end] - previous[begin:end]
            dist = np.linalg.norm(delta, axis=1)
            local_moving = dist > max(max_motion, 1.0e-9)
            if not bool(np.any(local_moving)):
                return moving
            scale = np.ones_like(dist)
            scale[local_moving] = max_motion / np.maximum(dist[local_moving], 1.0e-9)
            limited = previous[begin:end] + delta * scale[:, None]
            current[begin:end] = (1.0 - strength) * current[begin:end] + strength * limited
            self._zip[begin:end] = current[begin:end].astype(np.float32)
            moving[begin:end] = local_moving
            return moving

        if frame_dt > 0.0:
            stabilize_start = float(pcfg.get("zip_stabilize_start", 1.0e9))
            stabilize_full = float(pcfg.get("zip_stabilize_full", stabilize_start + 0.5))
            stabilize = smoothstep(stabilize_start, stabilize_full, story.t)
            stabilize_strength = float(np.clip(pcfg.get("zip_stabilize_temporal_strength", 0.0), 0.0, 1.0)) * stabilize
            stabilize_max_motion = max(0.0, float(pcfg.get("zip_stabilize_max_frame_motion", 0.0)))
            if stabilize_strength > 0.0 and stabilize_max_motion > 0.0:
                include_head = bool(pcfg.get("zip_stabilize_include_head", False))
                begin = 0 if include_head else (1 if head_pinned else 0)
                include_tail = bool(pcfg.get("zip_stabilize_include_tail", True))
                end = self._zip.shape[0] if include_tail else (self._zip.shape[0] - 1 if tail_pinned else self._zip.shape[0])
                moving = limit_frame_motion(begin=begin, end=end, max_motion=stabilize_max_motion, strength=stabilize_strength)
                pinned_last = bool(tail_pinned and not include_tail)
                self._relax_curve_lengths(
                    self._zip,
                    self._zip_rest_lengths,
                    pinned_first=head_pinned,
                    pinned_last=pinned_last,
                    iterations=int(pcfg.get("zip_stabilize_length_iterations", 1)),
                )
                moving |= limit_frame_motion(begin=begin, end=end, max_motion=stabilize_max_motion, strength=stabilize_strength)
                damping = float(np.exp(-max(0.0, float(pcfg.get("zip_stabilize_velocity_damping", 0.0))) * frame_dt * stabilize))
                self._zip_vel *= damping
                if head_pinned and not include_head:
                    self._zip[0] = story.zip_points[0]
                    self._zip_vel[0] = 0.0
                diag.update({
                    "zip_stabilize_alpha": float(stabilize),
                    "zip_stabilize_limited_points": int(np.count_nonzero(moving[begin:end])) if end > begin else 0,
                    "zip_stabilize_max_frame_motion": float(stabilize_max_motion),
                })

        start = float(pcfg.get("zip_settle_start", self.timeline.tighten_end))
        full = float(pcfg.get("zip_settle_full", start + 0.45))
        settle = smoothstep(start, full, story.t)
        if settle > 0.0 and frame_dt > 0.0:
            initial_limit = max(0.0, float(pcfg.get("zip_settle_initial_max_frame_motion", 0.006)))
            final_limit = max(0.0, float(pcfg.get("zip_settle_final_max_frame_motion", 0.00005)))
            max_motion = (1.0 - settle) * initial_limit + settle * final_limit
            temporal_strength = float(np.clip(pcfg.get("zip_settle_temporal_strength", 0.92), 0.0, 1.0)) * settle
            velocity_damping = max(0.0, float(pcfg.get("zip_settle_velocity_damping", 90.0)))
            include_head = bool(pcfg.get("zip_settle_include_head", False))
            include_tail = bool(pcfg.get("zip_settle_include_tail", False))
            begin = 0 if include_head else (1 if head_pinned else 0)
            end = self._zip.shape[0] if include_tail else (self._zip.shape[0] - 1 if tail_pinned else self._zip.shape[0])
            moving = limit_frame_motion(begin=begin, end=end, max_motion=max_motion, strength=temporal_strength)

            if head_pinned and not include_head:
                self._zip[0] = story.zip_points[0]
                self._zip_vel[0] = 0.0
            if tail_pinned and not include_tail:
                self._zip[-1] = story.zip_points[-1]
                self._zip_vel[-1] = 0.0

            self._relax_curve_lengths(
                self._zip,
                self._zip_rest_lengths,
                pinned_first=head_pinned and not include_head,
                pinned_last=tail_pinned and not include_tail,
                iterations=int(pcfg.get("zip_settle_length_iterations", 2)),
            )
            self._separate_short_segments(
                self._zip,
                self._zip_rest_lengths,
                pinned_first=head_pinned and not include_head,
                pinned_last=tail_pinned and not include_tail,
                min_ratio=float(pcfg.get("zip_min_segment_rest_ratio", 0.55)),
                iterations=int(pcfg.get("zip_min_segment_iterations", 2)),
            )

            post_strength = float(np.clip(pcfg.get("zip_settle_post_length_strength", 1.0), 0.0, 1.0)) * settle
            moving |= limit_frame_motion(begin=begin, end=end, max_motion=max_motion, strength=post_strength)

            self._separate_short_segments(
                self._zip,
                self._zip_rest_lengths,
                pinned_first=head_pinned and not include_head,
                pinned_last=tail_pinned and not include_tail,
                min_ratio=float(pcfg.get("zip_min_segment_rest_ratio", 0.55)),
                iterations=int(pcfg.get("zip_min_segment_iterations", 2)),
            )
            self._relax_curve_lengths(
                self._zip,
                self._zip_rest_lengths,
                pinned_first=head_pinned,
                pinned_last=tail_pinned and not include_tail,
                iterations=max(1, int(pcfg.get("zip_settle_length_iterations", 2)) // 2),
            )

            if head_pinned and not include_head:
                self._zip[0] = story.zip_points[0]
                self._zip_vel[0] = 0.0
            if tail_pinned and not include_tail:
                self._zip[-1] = story.zip_points[-1]
                self._zip_vel[-1] = 0.0

            damping = float(np.exp(-velocity_damping * frame_dt * settle))
            self._zip_vel *= damping
            if head_pinned and not include_head:
                self._zip_vel[0] = 0.0
            if tail_pinned and not include_tail:
                self._zip_vel[-1] = 0.0

            diag.update({
                "zip_settle_alpha": float(settle),
                "zip_settle_limited_points": int(np.count_nonzero(moving[begin:end])) if end > begin else 0,
                "zip_settle_max_frame_motion": float(max_motion),
            })

        if head_pinned:
            self._zip[0] = story.zip_points[0]
            self._zip_vel[0] = 0.0
        if tail_pinned and bool(pcfg.get("zip_tail_grasp_hard_pin", False)):
            self._zip[-1] = story.zip_points[-1]
            self._zip_vel[-1] = 0.0

        self._guard_rod_crossings(previous, head_pinned, tail_pinned)
        self._prev_frame_zip = self._zip.copy()
        return diag

    def _guard_rod_crossings(self, previous, first, last):
        from .curve_kernels import sweep_points

        radius = (float(self.cfg['rods']['radius']) + self._zip_rod_radius()
                  + float(self._pcfg.get('zip_rod_contact_margin', 0.0)))
        hits = sweep_points(previous, self._zip,
            self._rods[:, :-1].reshape(-1, 3), self._rods[:, 1:].reshape(-1, 3),
            radius, first, last)
        self._zip_vel[hits > 0] = 0.0
        return int(np.sum(hits))

    @staticmethod
    def _fallback_segment_direction(points: np.ndarray, idx: int) -> np.ndarray:
        n = points.shape[0]
        for j in (idx - 1, idx + 1, idx - 2, idx + 2):
            if 0 <= j < n - 1:
                diff = points[j + 1].astype(np.float64) - points[j].astype(np.float64)
                norm = float(np.linalg.norm(diff))
                if norm > 1.0e-8:
                    return diff / norm
        return np.asarray([1.0, 0.0, 0.0], dtype=np.float64)

    def _separate_short_segments(
        self,
        points: np.ndarray,
        rest_lengths: np.ndarray,
        *,
        pinned_first: bool,
        pinned_last: bool,
        min_ratio: float,
        iterations: int,
    ) -> int:
        if points.shape[0] < 2 or iterations <= 0 or min_ratio <= 0.0:
            return 0
        rest = np.asarray(rest_lengths, dtype=np.float64).reshape(-1)
        if rest.shape[0] != points.shape[0] - 1:
            return 0
        repairs = 0
        last_seg = points.shape[0] - 2
        ratio = float(np.clip(min_ratio, 0.0, 1.0))
        for _ in range(int(iterations)):
            changed = False
            for i, rest_len in enumerate(rest):
                min_len = max(1.0e-5, float(rest_len) * ratio)
                a = points[i].astype(np.float64)
                b = points[i + 1].astype(np.float64)
                diff = b - a
                dist = float(np.linalg.norm(diff))
                if dist >= min_len:
                    continue
                direction = diff / dist if dist > 1.0e-8 else self._fallback_segment_direction(points, i)
                correction = direction * (min_len - dist)
                a_pin = pinned_first and i == 0
                b_pin = pinned_last and i == last_seg
                if a_pin and b_pin:
                    continue
                if a_pin:
                    points[i + 1] = (b + correction).astype(np.float32)
                elif b_pin:
                    points[i] = (a - correction).astype(np.float32)
                else:
                    points[i] = (a - 0.5 * correction).astype(np.float32)
                    points[i + 1] = (b + 0.5 * correction).astype(np.float32)
                repairs += 1
                changed = True
            if not changed:
                break
        return repairs

    @staticmethod
    def _local_smooth_target(points: np.ndarray) -> np.ndarray:
        target = points.copy()
        if target.shape[0] >= 3:
            target[1:-1] = 0.5 * (points[:-2] + points[2:])
        return target

    def _zip_rod_radius(self) -> float:
        zcfg = self.cfg["zip_tie"]
        return float(zcfg.get("rod_collision_radius", zcfg.get("collision_radius", zcfg.get("radius", 0.0028))))

    def _tail_grasp_is_captured(self, error: float, weight: float) -> bool:
        if bool(self._pcfg.get("zip_tail_grasp_hard_pin", False)) and bool(getattr(self, "_tail_grasp_captured", False)):
            return True
        capture_distance = float(self._pcfg.get("zip_tail_grasp_capture_distance", 0.0035))
        capture_weight = float(self._pcfg.get("zip_tail_grasp_capture_weight", 0.70))
        return bool(weight >= capture_weight and error <= capture_distance)

    def _pull_tail_to_gripper(self, target_zip: np.ndarray, weight: float, dt: float) -> float:
        if self._zip.shape[0] == 0 or target_zip.shape[0] == 0:
            return 0.0
        target = target_zip[-1].astype(np.float32)
        delta = (target - self._zip[-1]).astype(np.float32)
        dist = float(np.linalg.norm(delta))
        if bool(self._pcfg.get("zip_tail_grasp_hard_pin", False)) and weight >= float(self._pcfg.get("zip_tail_grasp_hard_pin_weight", 0.0)):
            self._zip[-1] = target
            self._zip_vel[-1] = 0.0
            self._tail_grasp_captured = True
            return 0.0
        if dist <= 1.0e-8:
            self._zip[-1] = target
            self._zip_vel[-1] = 0.0
            return 0.0
        if dt <= 0.0:
            return dist

        capture_weight = float(self._pcfg.get("zip_tail_grasp_capture_weight", 0.70))
        captured = bool(getattr(self, "_tail_grasp_captured", False)) and weight >= capture_weight
        if self._tail_grasp_is_captured(dist, weight):
            self._tail_grasp_captured = True
            captured = True

        grip = float(np.clip(weight, 0.0, 1.0))
        grip_scale = 1.0 if captured else 0.15 + 0.85 * grip
        stiffness = float(self._pcfg.get("zip_tail_grasp_stiffness", 22.0))
        max_speed = float(self._pcfg.get("zip_tail_grasp_max_speed", 0.72))
        if captured:
            stiffness = float(self._pcfg.get("zip_tail_captured_stiffness", stiffness))
            max_speed = float(self._pcfg.get("zip_tail_captured_max_speed", max_speed))
        alpha = float(np.clip(stiffness * dt * grip_scale, 0.0, 1.0))
        step = delta * np.float32(alpha)
        max_step = max(0.0, max_speed * dt * grip_scale)
        step_norm = float(np.linalg.norm(step))
        if step_norm > max_step > 0.0:
            step *= np.float32(max_step / step_norm)
        self._zip[-1] = (self._zip[-1] + step).astype(np.float32)
        self._zip_vel[-1] *= np.float32(max(0.0, 1.0 - grip))
        return float(np.linalg.norm(target - self._zip[-1]))

    def _pin_zip_head_neck(self, target_zip: np.ndarray) -> None:
        count = int(np.clip(int(self._pcfg.get("zip_head_neck_points", 5)), 2, min(12, self._zip.shape[0])))
        if count <= 1:
            return
        strength = float(np.clip(self._pcfg.get("zip_head_neck_strength", 0.85), 0.0, 1.0))
        if strength <= 0.0:
            return
        end = min(count, self._zip.shape[0], target_zip.shape[0])
        weights = np.linspace(1.0, 0.20, end - 1, dtype=np.float32)[:, None] * strength
        self._zip[1:end] = ((1.0 - weights) * self._zip[1:end] + weights * target_zip[1:end]).astype(np.float32)
        self._zip_vel[1:end] *= (1.0 - weights).astype(np.float32)

    def _pin_tail_neck(self, target_zip: np.ndarray) -> None:
        count = int(np.clip(int(self._pcfg.get("zip_tail_neck_points", 8)), 3, min(18, self._zip.shape[0])))
        if count <= 1:
            return
        strength = float(np.clip(self._pcfg.get("zip_tail_neck_strength", 0.82), 0.0, 1.0))
        if strength <= 0.0:
            return
        start = max(0, self._zip.shape[0] - count)
        end = min(self._zip.shape[0] - 1, target_zip.shape[0] - 1)
        if start >= end:
            return
        weights = np.linspace(0.25, 1.0, end - start, dtype=np.float32)[:, None] * strength
        self._zip[start:end] = ((1.0 - weights) * self._zip[start:end] + weights * target_zip[start:end]).astype(np.float32)
        self._zip_vel[start:end] *= (1.0 - weights).astype(np.float32)

    def _empty_lock_slot_diagnostics(self) -> dict[str, Any]:
        return {
            "lock_slot_enabled": bool(self.cfg.get("zip_tie", {}).get("lock_slot_constraint_enabled", self._gripper_driven_motion())),
            "lock_slot_captured": bool(getattr(self, "_lock_slot_captured", False)),
            "lock_slot_active_points": 0,
            "lock_slot_contacts": 0,
            "lock_slot_progress": 0.0,
            "lock_slot_radial_error": 0.0,
            "lock_slot_ratchet_progress": float(getattr(self, "_lock_slot_ratchet_progress", 0.0)),
        }

    def _apply_lock_slot_constraint(self, t: float) -> dict[str, Any]:
        zcfg = self.cfg.get("zip_tie", {})
        enabled = bool(zcfg.get("lock_slot_constraint_enabled", self._gripper_driven_motion()))
        diag = self._empty_lock_slot_diagnostics()
        if not enabled or self._zip.shape[0] < 3:
            diag["lock_slot_enabled"] = bool(enabled)
            return diag

        head = self._zip[0].astype(np.float32)
        entry, throat, pull = self.storyboard.lock_points_at(head, float(t))
        entry = np.asarray(entry, dtype=np.float64)
        throat = np.asarray(throat, dtype=np.float64)
        pull = np.asarray(pull, dtype=np.float64)
        axis = pull - throat
        axis_len = float(np.linalg.norm(axis))
        if axis_len <= 1.0e-8:
            return diag
        axis /= axis_len

        entry_progress = float(np.dot(entry - throat, axis))
        pull_progress = float(np.dot(pull - throat, axis))
        low = entry_progress - float(zcfg.get("lock_slot_capture_margin", 0.018))
        high = pull_progress + float(zcfg.get("lock_slot_pull_margin", 0.014))
        slot_radius = max(1.0e-5, float(zcfg.get("lock_slot_radius", 0.0032)))
        capture_radius = max(slot_radius, float(zcfg.get("lock_slot_capture_radius", 0.018)))
        strength = float(np.clip(zcfg.get("lock_slot_projection_strength", 0.92), 0.0, 1.0))
        iterations = max(1, int(zcfg.get("lock_slot_iterations", 2)))
        default_count = int(zcfg.get("lock_tail_points", 18))
        slot_count = int(zcfg.get("lock_slot_points", default_count))
        count = int(np.clip(slot_count, 6, max(6, self._zip.shape[0] - 2)))
        count = min(count, self._zip.shape[0])
        start = self._zip.shape[0] - count

        def slot_coordinates(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            rel = points.astype(np.float64) - throat[None, :]
            progress = rel @ axis
            closest = throat[None, :] + progress[:, None] * axis[None, :]
            radial = points.astype(np.float64) - closest
            radial_dist = np.linalg.norm(radial, axis=1)
            return progress, radial, radial_dist

        tail_points = self._zip[start:]
        progress, _radial, radial_dist = slot_coordinates(tail_points)
        tip_progress = float(progress[-1])
        tip_radial = float(radial_dist[-1])
        in_window = (progress >= low) & (progress <= high)
        near_slot = in_window & (radial_dist <= capture_radius)
        if bool(np.any(near_slot)) or (low <= tip_progress <= high and tip_radial <= capture_radius):
            self._lock_slot_captured = True

        contacts = 0
        active_points = 0
        if self._lock_slot_captured:
            half_length = max(1.0e-5, float(zcfg.get("lock_slot_half_length", .0038)))
            for _ in range(iterations):
                # Constrain material/plane intersections, not whole nodes that
                # suddenly enter an axial window. Barycentric weights move
                # continuously as material slides through the fixed aperture.
                for plane in (-half_length, 0.0, half_length):
                    points = self._zip[start:].astype(np.float64)
                    progress = (points - throat) @ axis
                    delta = progress[1:] - progress[:-1]
                    crossing = ((progress[:-1] - plane) * (progress[1:] - plane) <= 0)
                    candidates = np.flatnonzero(crossing & (np.abs(delta) > 1e-10))
                    if not candidates.size:
                        continue
                    u = (plane - progress[candidates]) / delta[candidates]
                    positions = (1 - u[:, None]) * points[candidates] + u[:, None] * points[candidates + 1]
                    radial = positions - (throat + plane * axis)
                    distance = np.linalg.norm(radial, axis=1)
                    nearest = int(np.argmin(distance))
                    dist = float(distance[nearest])
                    if dist > capture_radius:
                        continue
                    active_points += 1
                    if dist <= slot_radius:
                        continue
                    a = start + int(candidates[nearest])
                    b = a + 1
                    fraction = float(u[nearest])
                    wa = 0.0 if a == 0 and self.timeline.a_grasp_start <= t < self.timeline.a_release_start else 1.0
                    wb = 0.0 if b == len(self._zip) - 1 and bool(self._pcfg.get("zip_tail_grasp_hard_pin", False)) else 1.0
                    denominator = wa * (1 - fraction)**2 + wb * fraction**2
                    if denominator <= 1e-12:
                        continue
                    correction = -radial[nearest] * ((dist - slot_radius) / dist) * strength
                    self._zip[a] += (wa * (1 - fraction) / denominator * correction).astype(np.float32)
                    self._zip[b] += (wb * fraction / denominator * correction).astype(np.float32)
                    self._zip_vel[a:b + 1] *= max(0.0, 1.0 - .65 * strength)
                    contacts += 1

            progress, _radial, radial_dist = slot_coordinates(self._zip[start:])
            tip_progress = float(progress[-1])
            tip_radial = float(radial_dist[-1])
            engage = float(zcfg.get("lock_thread_engage_distance", 0.014))
            if (bool(zcfg.get("lock_slot_ratchet_enabled", True))
                    and tip_progress >= engage and tip_radial <= slot_radius):
                self._lock_slot_ratchet_progress = max(float(self._lock_slot_ratchet_progress), tip_progress)
            ratchet_progress = float(self._lock_slot_ratchet_progress)
            slack = max(0.0, float(zcfg.get("lock_slot_ratchet_slack", 0.002)))
            if ratchet_progress > engage and tip_progress < ratchet_progress - slack:
                delta = (ratchet_progress - slack - tip_progress) * strength
                self._zip[-1] = (self._zip[-1].astype(np.float64) + axis * delta).astype(np.float32)
                v_axis = float(np.dot(self._zip_vel[-1].astype(np.float64), axis))
                if v_axis < 0.0:
                    self._zip_vel[-1] = (self._zip_vel[-1].astype(np.float64) - axis * v_axis).astype(np.float32)
                contacts += 1
                tip_progress = ratchet_progress - slack

        diag.update({
            "lock_slot_enabled": True,
            "lock_slot_captured": bool(self._lock_slot_captured),
            "lock_slot_active_points": int(active_points),
            "lock_slot_contacts": int(contacts),
            "lock_slot_progress": float(tip_progress),
            "lock_slot_radial_error": float(tip_radial),
            "lock_slot_ratchet_progress": float(getattr(self, "_lock_slot_ratchet_progress", 0.0)),
        })
        return diag

    def _pin_lock_tail_segment(self, target_zip: np.ndarray, t: float) -> int:
        zcfg = self.cfg["zip_tie"]
        count = int(np.clip(int(zcfg.get("lock_tail_points", 18)), 10, max(10, self._zip.shape[0] // 3)))
        count = min(count, self._zip.shape[0], target_zip.shape[0])
        if count <= 0:
            return 0
        head = self._zip[0].astype(np.float32)
        _entry, throat, pull = self.storyboard.lock_points_at(head, t)
        tail = target_zip[-1].astype(np.float32)

        axis = pull - throat
        axis_len = float(np.linalg.norm(axis))
        if axis_len <= 1.0e-8:
            return 0
        axis /= axis_len
        progress = float(np.dot(tail - throat, axis))
        engage = float(zcfg.get("lock_thread_engage_distance", 0.014))
        if progress < engage:
            return 0
        pin_u = smoothstep(engage, engage + float(zcfg.get("lock_pin_ramp_distance", 0.035)), progress)
        min_strength = float(zcfg.get("lock_tail_pin_min_strength", 0.16))
        strength = min_strength + (1.0 - min_strength) * pin_u
        strength = float(np.clip(strength * float(zcfg.get("lock_tail_pin_strength", 1.0)), 0.0, 1.0))
        self._zip[-count:] = ((1.0 - strength) * self._zip[-count:] + strength * target_zip[-count:]).astype(np.float32)
        self._zip_vel[-count:] *= float(1.0 - strength)

        boundary_end = self._zip.shape[0] - count
        boundary_start = max(1, boundary_end - int(zcfg.get("lock_boundary_points", 8)))
        if boundary_start < boundary_end:
            span = boundary_end - boundary_start
            weights = (np.linspace(0.0, 1.0, span, dtype=np.float32) ** 1.5 * strength)[:, None]
            self._zip[boundary_start:boundary_end] = ((1.0 - weights) * self._zip[boundary_start:boundary_end] + weights * target_zip[boundary_start:boundary_end]).astype(np.float32)
            self._zip_vel[boundary_start:boundary_end] *= (1.0 - weights).astype(np.float32)
        if boundary_end >= 3:
            loop_strength = float(zcfg.get("lock_loop_target_strength", 0.24)) * strength
            if loop_strength > 0.0:
                self._zip[1:boundary_end] = ((1.0 - loop_strength) * self._zip[1:boundary_end] + loop_strength * target_zip[1:boundary_end]).astype(np.float32)
                self._zip_vel[1:boundary_end] *= float(1.0 - loop_strength)
            smooth_strength = float(zcfg.get("lock_loop_post_smooth_strength", 0.18)) * strength
            self._smooth_curve_bends(
                self._zip[: boundary_end + 1],
                target_zip[: boundary_end + 1],
                pinned_first=True,
                pinned_last=True,
                strength=smooth_strength,
                iterations=int(zcfg.get("lock_loop_post_smooth_iterations", 2)),
            )
            self._redistribute_curve_samples(
                self._zip[: boundary_end + 1],
                pinned_first=True,
                pinned_last=True,
                strength=float(zcfg.get("lock_loop_redistribute_strength", 0.35)) * strength,
                iterations=int(zcfg.get("lock_loop_redistribute_iterations", 1)),
            )
        return count

    def _initial_rest_bends(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32)
        if pts.shape[0] < 3:
            return np.zeros((0, 3), dtype=np.float32)
        return (pts[1:-1] - 0.5 * (pts[:-2] + pts[2:])).astype(np.float32)

    def _flat_strap_reference_vectors(self) -> tuple[np.ndarray, np.ndarray]:
        zcfg = self.cfg.get("zip_tie", {})
        side = np.asarray(zcfg.get("flat_strap_side_world", zcfg.get("asset_head_side_world", [1.0, 0.0, 0.0])), dtype=np.float64)
        normal = np.asarray(zcfg.get("flat_strap_normal_world", zcfg.get("asset_head_normal_world", [0.0, 0.0, 1.0])), dtype=np.float64)
        side_norm = float(np.linalg.norm(side))
        normal_norm = float(np.linalg.norm(normal))
        if side_norm <= 1.0e-8:
            side = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            side = side / side_norm
        if normal_norm <= 1.0e-8:
            normal = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            normal = normal / normal_norm
        return side, normal

    @staticmethod
    def _safe_unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        if n <= 1.0e-8:
            v = np.asarray(fallback, dtype=np.float64)
            n = max(float(np.linalg.norm(v)), 1.0e-8)
        return v / n

    def _flat_strap_frames(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from .curve_kernels import transported_frames

        side_ref, normal_ref = self._flat_strap_reference_vectors()
        return transported_frames(points, side_ref, normal_ref)

    def _ensure_flat_strap_state(self, points: np.ndarray) -> None:
        count = max(0, int(points.shape[0]) - 2)
        if getattr(self, "_zip_rest_bend", None) is None or self._zip_rest_bend.shape != (count, 3):
            self._zip_rest_bend = np.zeros((count, 3), dtype=np.float32)

    def _flat_strap_curvature_components(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(points, dtype=np.float64)
        if pts.shape[0] < 3:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        _, side, normal = self._flat_strap_frames(pts)
        bends = pts[1:-1] - 0.5 * (pts[:-2] + pts[2:])
        left = np.linalg.norm(pts[1:-1] - pts[:-2], axis=1)
        right = np.linalg.norm(pts[2:] - pts[1:-1], axis=1)
        ds = np.maximum(0.5 * (left + right), 1.0e-6)
        scale = 2.0 / (ds * ds)
        easy = np.sum(bends * normal[1:-1], axis=1) * scale
        side_comp = np.sum(bends * side[1:-1], axis=1) * scale
        return easy, side_comp

    def _update_flat_strap_plasticity(self, points: np.ndarray, dt: float) -> None:
        if dt <= 0.0 or self._zip_rest_bend.shape[0] == 0:
            return
        pcfg = self._pcfg
        rate = float(pcfg.get("zip_flat_strap_plastic_rate", 0.0))
        if rate <= 0.0:
            return
        pts = np.asarray(points, dtype=np.float64)
        _, side, normal = self._flat_strap_frames(pts)
        bends = pts[1:-1] - 0.5 * (pts[:-2] + pts[2:])
        left = np.linalg.norm(pts[1:-1] - pts[:-2], axis=1)
        right = np.linalg.norm(pts[2:] - pts[1:-1], axis=1)
        ds = np.maximum(0.5 * (left + right), 1.0e-6)
        easy_lap = np.sum(bends * normal[1:-1], axis=1)
        easy_k = 2.0 * easy_lap / (ds * ds)
        yield_k = max(0.0, float(pcfg.get("zip_flat_strap_plastic_yield_curvature", 18.0)))
        max_k = max(yield_k + 1.0e-6, float(pcfg.get("zip_flat_strap_plastic_max_curvature", 55.0)))
        over = np.maximum(np.abs(easy_k) - yield_k, 0.0)
        mask = np.clip(over / max(max_k - yield_k, 1.0e-6), 0.0, 1.0)
        alpha = (1.0 - np.exp(-rate * float(dt))) * mask
        if np.any(alpha > 0.0):
            desired_k = np.clip(easy_k, -max_k, max_k)
            desired_lap = 0.5 * desired_k * ds * ds
            rest = self._zip_rest_bend.astype(np.float64)
            rest_easy = np.sum(rest * normal[1:-1], axis=1)
            rest += normal[1:-1] * ((desired_lap - rest_easy) * alpha)[:, None]
            self._zip_rest_bend = rest.astype(np.float32)
        side_decay = float(pcfg.get("zip_flat_strap_side_memory_decay", 0.0))
        if side_decay > 0.0:
            decay = 1.0 - np.exp(-side_decay * float(dt))
            rest = self._zip_rest_bend.astype(np.float64)
            rest_side = np.sum(rest * side[1:-1], axis=1)
            rest -= side[1:-1] * (rest_side * decay)[:, None]
            self._zip_rest_bend = rest.astype(np.float32)

    def _apply_flat_strap_constraints(
        self,
        points: np.ndarray,
        target: np.ndarray,
        dt: float,
        *,
        pinned_first: bool,
        pinned_last: bool,
    ) -> dict[str, float]:
        if not bool(self._pcfg.get("zip_flat_strap_enabled", True)):
            return {
                "flat_strap_max_easy_curvature": 0.0,
                "flat_strap_max_side_curvature": 0.0,
                "flat_strap_rest_easy_curvature": 0.0,
            }
        if points.shape[0] < 4:
            return {
                "flat_strap_max_easy_curvature": 0.0,
                "flat_strap_max_side_curvature": 0.0,
                "flat_strap_rest_easy_curvature": 0.0,
            }
        self._ensure_flat_strap_state(points)
        pcfg = self._pcfg
        iterations = max(0, int(pcfg.get("zip_flat_strap_iterations", 3)))
        easy_strength = float(np.clip(pcfg.get("zip_flat_strap_easy_stiffness", 0.08), 0.0, 0.70))
        side_strength = float(np.clip(pcfg.get("zip_flat_strap_side_stiffness", 0.34), 0.0, 0.99))
        target_easy_mix = float(np.clip(pcfg.get("zip_flat_strap_target_easy_mix", 0.16), 0.0, 1.0))
        target_side_mix = float(np.clip(pcfg.get("zip_flat_strap_target_side_mix", 0.03), 0.0, 1.0))
        velocity_damping = float(np.clip(pcfg.get("zip_flat_strap_velocity_damping", 0.06), 0.0, 0.75))
        if iterations > 0 and (easy_strength > 0.0 or side_strength > 0.0):
            for _ in range(iterations):
                old = points.astype(np.float64).copy()
                _, side, normal = self._flat_strap_frames(old)
                target64 = np.asarray(target, dtype=np.float64)
                rest = self._zip_rest_bend.astype(np.float64)
                current_bend = old[1:-1] - 0.5 * (old[:-2] + old[2:])
                target_bend = target64[1:-1] - 0.5 * (target64[:-2] + target64[2:])
                s, n = side[1:-1], normal[1:-1]
                desired_easy = np.sum(((1.0 - target_easy_mix) * rest + target_easy_mix * target_bend) * n, axis=1)
                desired_side = np.sum(((1.0 - target_side_mix) * rest + target_side_mix * target_bend) * s, axis=1)
                correction = n * ((desired_easy - np.sum(current_bend * n, axis=1)) * easy_strength)[:, None]
                correction += s * ((desired_side - np.sum(current_bend * s, axis=1)) * side_strength)[:, None]
                points[1:-1] = (old[1:-1] + correction).astype(np.float32)
            if velocity_damping > 0.0:
                self._zip_vel[1:-1] *= float(1.0 - velocity_damping)
        self._update_flat_strap_plasticity(points, dt)
        easy, side_comp = self._flat_strap_curvature_components(points)
        rest_easy = np.zeros_like(easy)
        if easy.size and self._zip_rest_bend.shape[0] == easy.shape[0]:
            _, _, normal = self._flat_strap_frames(points)
            left = np.linalg.norm(points[1:-1] - points[:-2], axis=1)
            right = np.linalg.norm(points[2:] - points[1:-1], axis=1)
            ds = np.maximum(0.5 * (left + right), 1.0e-6)
            rest_lap = np.sum(self._zip_rest_bend.astype(np.float64) * normal[1:-1], axis=1)
            rest_easy = 2.0 * rest_lap / (ds * ds)
        return {
            "flat_strap_max_easy_curvature": float(np.max(np.abs(easy))) if easy.size else 0.0,
            "flat_strap_max_side_curvature": float(np.max(np.abs(side_comp))) if side_comp.size else 0.0,
            "flat_strap_rest_easy_curvature": float(np.max(np.abs(rest_easy))) if rest_easy.size else 0.0,
        }

    def _relax_curve_lengths(self, points: np.ndarray, target: np.ndarray, *, pinned_first: bool, pinned_last: bool, iterations: int = 3) -> None:
        target_arr = np.asarray(target, dtype=np.float32)
        lengths = target_arr if target_arr.ndim == 1 else np.linalg.norm(np.diff(target_arr, axis=0), axis=1)
        if points.shape[0] < 2 or lengths.size != points.shape[0] - 1:
            return

        from .curve_kernels import relax_lengths

        # Equal inverse mass on free strap nodes transmits endpoint loads into
        # the interior. The rods retain their ordered endpoint reconstruction.
        distribute = points is self._zip
        relax_lengths(points, lengths, pinned_first, pinned_last, iterations,
                      distribute=distribute)

    def _smooth_curve_bends(
        self,
        points: np.ndarray,
        target: np.ndarray,
        *,
        pinned_first: bool,
        pinned_last: bool,
        strength: float,
        iterations: int,
    ) -> None:
        if points.shape[0] < 4 or strength <= 0.0 or iterations <= 0:
            return
        alpha = float(np.clip(strength, 0.0, 0.45))
        for _ in range(int(iterations)):
            old = points.copy()
            for i in range(1, points.shape[0] - 1):
                neighbor_mid = 0.5 * (old[i - 1] + old[i + 1])
                guided_mid = 0.72 * neighbor_mid + 0.28 * target[i]
                points[i] = (1.0 - alpha) * old[i] + alpha * guided_mid

    def _redistribute_curve_samples(
        self,
        points: np.ndarray,
        *,
        pinned_first: bool,
        pinned_last: bool,
        strength: float,
        iterations: int,
    ) -> None:
        if points.shape[0] < 3 or strength <= 0.0 or iterations <= 0:
            return
        alpha = float(np.clip(strength, 0.0, 1.0))
        for _ in range(int(iterations)):
            seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
            total = float(seg.sum())
            if total <= 1.0e-8:
                return
            arc = np.concatenate([np.asarray([0.0], dtype=np.float64), np.cumsum(seg, dtype=np.float64)])
            target = np.linspace(0.0, total, points.shape[0], dtype=np.float64)
            resampled = np.empty_like(points)
            for axis in range(points.shape[1]):
                resampled[:, axis] = np.interp(target, arc, points[:, axis]).astype(points.dtype)
            start = 1 if pinned_first else 0
            end = points.shape[0] - 1 if pinned_last else points.shape[0]
            if start >= end:
                return
            points[start:end] = ((1.0 - alpha) * points[start:end] + alpha * resampled[start:end]).astype(points.dtype)
            if pinned_first:
                points[0] = resampled[0]
            if pinned_last:
                points[-1] = resampled[-1]

    def _untangle_curve_reversals(
        self,
        points: np.ndarray,
        velocities: np.ndarray,
        *,
        pinned_first: bool,
        pinned_last: bool,
        angle_deg: float,
        iterations: int,
    ) -> int:
        if points.shape[0] < 3 or iterations <= 0:
            return 0
        threshold = float(np.cos(np.deg2rad(np.clip(angle_deg, 90.0, 179.0))))
        window = int(np.clip(int(self._pcfg.get("zip_reversal_window", 6)), 2, max(2, points.shape[0] // 4)))
        repairs = 0

        def smooth_window(old: np.ndarray, center: int) -> tuple[int, int] | None:
            last = old.shape[0] - 1
            left = max(0, center - window)
            right = min(last, center + window)
            if pinned_first:
                left = max(0, left)
            if pinned_last:
                right = min(last, right)
            if right - left < 3:
                left = max(0, center - 2)
                right = min(last, center + 2)
            if right - left < 2:
                return None

            p0 = old[left].astype(np.float64)
            p1 = old[right].astype(np.float64)
            count = right - left + 1
            u = np.linspace(0.0, 1.0, count, dtype=np.float64)
            chord = p1 - p0
            chord_len = float(np.linalg.norm(chord))
            if chord_len > 1.0e-8:
                tangent = chord / chord_len
                line = p0[None, :] + u[:, None] * chord[None, :]
            else:
                tangent = self._safe_unit(old[min(right + 1, last)] - old[max(left - 1, 0)], np.asarray([0.0, 1.0, 0.0], dtype=np.float64))
                line = p0[None, :] + (u[:, None] - 0.5) * tangent[None, :] * 1.0e-4
                chord_len = 1.0e-4

            offsets = old[left : right + 1].astype(np.float64) - line
            bulge = np.mean(offsets[1:-1], axis=0) if count > 2 else np.zeros(3, dtype=np.float64)
            bulge -= tangent * float(np.dot(bulge, tangent))
            if float(np.linalg.norm(bulge)) <= 1.0e-7:
                ref = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
                if abs(float(np.dot(ref, tangent))) > 0.92:
                    ref = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
                bulge = ref - tangent * float(np.dot(ref, tangent))
            bulge = self._safe_unit(bulge, np.asarray([0.0, 0.0, 1.0], dtype=np.float64))

            seg = np.linalg.norm(np.diff(old[left : right + 1].astype(np.float64), axis=0), axis=1)
            target_len = max(float(seg.sum()), chord_len)

            def arc_for(amplitude: float) -> np.ndarray:
                return line + bulge[None, :] * (float(amplitude) * np.sin(np.pi * u))[:, None]

            lo = 0.0
            hi = max(0.002, target_len, chord_len)
            for _ in range(28):
                mid_amp = 0.5 * (lo + hi)
                arc = arc_for(mid_amp)
                length = float(np.linalg.norm(np.diff(arc, axis=0), axis=1).sum())
                if length < target_len:
                    lo = mid_amp
                else:
                    hi = mid_amp
            candidate = arc_for(0.5 * (lo + hi))
            if pinned_first and left == 0:
                candidate[0] = old[0]
            if pinned_last and right == last:
                candidate[-1] = old[-1]
            start = left + 1
            stop = right
            if start >= stop:
                return None
            current = old[start:stop].astype(np.float64)
            delta = candidate[1:-1] - current
            max_step = max(0.0, float(self._pcfg.get("zip_reversal_max_step", 0.0)))
            if max_step > 0.0 and delta.size:
                delta_len = np.linalg.norm(delta, axis=1)
                scale = np.ones(delta_len.shape, dtype=np.float64)
                mask = delta_len > max_step
                scale[mask] = max_step / np.maximum(delta_len[mask], 1.0e-8)
                delta *= scale[:, None]
            strength = float(np.clip(self._pcfg.get("zip_reversal_strength", 1.0), 0.0, 1.0))
            points[start:stop] = (current + strength * delta).astype(np.float32)
            velocities[start:stop] *= 0.20
            return left, right

        for _ in range(int(iterations)):
            changed = False
            old = points.copy()
            skip_until = -1
            for mid in range(1, points.shape[0] - 1):
                if mid <= skip_until:
                    continue
                a = old[mid] - old[mid - 1]
                b = old[mid + 1] - old[mid]
                la = float(np.linalg.norm(a))
                lb = float(np.linalg.norm(b))
                if la <= 1.0e-7 or lb <= 1.0e-7:
                    result = smooth_window(old, mid)
                elif float(np.dot(a, b) / (la * lb)) <= threshold:
                    result = smooth_window(old, mid)
                else:
                    continue
                if result is None:
                    continue
                _left, right = result
                skip_until = max(skip_until, right - 1)
                changed = True
                repairs += 1
            if not changed:
                break
        return repairs

    def _repair_curve_folds(self, points: np.ndarray, target: np.ndarray, *, pinned_first: bool, pinned_last: bool) -> int:
        if points.shape[0] < 3 or points.shape != target.shape:
            return 0
        pcfg = self._pcfg
        min_dot = float(pcfg.get("zip_fold_repair_min_tangent_dot", 0.35))
        strength = float(np.clip(pcfg.get("zip_fold_repair_strength", 0.95), 0.0, 1.0))
        target_mix = float(np.clip(pcfg.get("zip_fold_repair_target_mix", 1.0), 0.0, 1.0))
        max_step = max(0.0, float(pcfg.get("zip_fold_repair_max_step", 0.0012)))
        iterations = max(0, int(pcfg.get("zip_fold_repair_iterations", 8)))
        window = max(0, int(pcfg.get("zip_fold_repair_window", 2)))
        if strength <= 0.0 or iterations <= 0:
            return 0

        repaired = 0
        last = points.shape[0] - 1
        for _ in range(iterations):
            old = points.astype(np.float64).copy()
            seg = np.diff(old, axis=0)
            seg_len = np.linalg.norm(seg, axis=1)
            valid = (seg_len[:-1] > 1.0e-8) & (seg_len[1:] > 1.0e-8)
            if not np.any(valid):
                break
            tangent = seg / np.maximum(seg_len[:, None], 1.0e-8)
            dots = np.sum(tangent[:-1] * tangent[1:], axis=1)
            bad = np.flatnonzero(valid & (dots < min_dot)) + 1
            if bad.size == 0:
                break
            repaired += int(bad.size)
            updated = old.copy()
            for center in bad:
                urgency = float(np.clip((min_dot - dots[center - 1]) / max(min_dot + 1.0, 1.0e-6), 0.25, 1.0))
                for j in range(max(1, center - window), min(last, center + window) + 1):
                    if (pinned_first and j == 0) or (pinned_last and j == last):
                        continue
                    falloff = 1.0 - (abs(j - center) / float(window + 1)) if window > 0 else 1.0
                    alpha = strength * urgency * (0.35 + 0.65 * falloff)
                    midpoint = 0.5 * (old[j - 1] + old[j + 1]) if 0 < j < last else old[j]
                    guided = (1.0 - target_mix) * midpoint + target_mix * target[j].astype(np.float64)
                    candidate = (1.0 - alpha) * updated[j] + alpha * guided
                    delta = candidate - updated[j]
                    delta_len = float(np.linalg.norm(delta))
                    if max_step > 0.0 and delta_len > max_step:
                        candidate = updated[j] + delta * (max_step / max(delta_len, 1.0e-8))
                    updated[j] = candidate
                    self._zip_vel[j] *= float(max(0.0, 1.0 - alpha))
            points[:] = updated.astype(np.float32)
        return repaired

    def _project_table(self, points: np.ndarray, table_z: float, radius: float) -> int:
        zmin = float(table_z) + float(radius)
        mask = points[:, 2] < zmin
        n = int(mask.sum())
        if n:
            points[mask, 2] = zmin
        return n

    def _project_blocks(self, points: np.ndarray, radius: float) -> int:
        contacts = 0
        for lo, hi in self._block_aabbs(radius):
            contacts += self._project_aabb(points, lo, hi, strength=0.75)
        return contacts

    def _block_aabbs(self, radius: float = 0.0) -> list[tuple[np.ndarray, np.ndarray]]:
        rcfg = self.cfg["rods"]
        centers = [np.asarray(rcfg["left_block_center"], dtype=np.float32), np.asarray(rcfg["right_block_center"], dtype=np.float32)]
        half = np.asarray(rcfg.get("block_half_extents", [0.045, 0.095, 0.070]), dtype=np.float32) + float(radius)
        return [(c - half, c + half) for c in centers]

    def _project_aabbs(self, points: np.ndarray, aabbs: list[tuple[np.ndarray, np.ndarray]], radius: float, *, strength: float) -> int:
        contacts = 0
        for lo, hi in aabbs:
            contacts += self._project_aabb(points, lo - radius, hi + radius, strength=strength)
        return contacts

    def _project_arm_boxes(
        self,
        points: np.ndarray,
        boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]],
        radius: float,
        *,
        strength: float,
        ignore_links: set[str] | None = None,
    ) -> int:
        contacts = 0
        for item in boxes:
            link = str(item[3]) if len(item) > 3 else ""
            if ignore_links is not None and link in ignore_links:
                continue
            tf, center, half = item[:3]
            r = tf[:3, :3]
            t = tf[:3, 3]
            local = (points - t[None, :]) @ r
            rel = local - center[None, :]
            limit = half[None, :] + float(radius)
            inside = np.all(np.abs(rel) <= limit, axis=1)
            idxs = np.flatnonzero(inside)
            contacts += int(idxs.shape[0])
            for idx in idxs:
                p_rel = rel[idx]
                clearance = limit[0] - np.abs(p_rel)
                axis = int(np.argmin(clearance))
                sign = 1.0 if p_rel[axis] >= 0.0 else -1.0
                push_local = np.zeros(3, dtype=np.float32)
                push_local[axis] = sign * (float(clearance[axis]) + 1.0e-4) * float(strength)
                points[idx] += push_local @ r.T
        return contacts

    def _project_aabb(self, points: np.ndarray, lo: np.ndarray, hi: np.ndarray, *, strength: float) -> int:
        inside = np.all((points >= lo) & (points <= hi), axis=1)
        idxs = np.flatnonzero(inside)
        for idx in idxs:
            p = points[idx]
            d = np.asarray([p[0] - lo[0], hi[0] - p[0], p[1] - lo[1], hi[1] - p[1], p[2] - lo[2], hi[2] - p[2]], dtype=np.float32)
            face = int(np.argmin(d))
            push = (float(d[face]) + 1.0e-4) * float(strength)
            if face == 0:
                p[0] -= push
            elif face == 1:
                p[0] += push
            elif face == 2:
                p[1] -= push
            elif face == 3:
                p[1] += push
            elif face == 4:
                p[2] -= push
            else:
                p[2] += push
        return int(idxs.shape[0])

    def _project_zip_rods(self, *, pinned_first: bool, pinned_last: bool, prefer_under: bool) -> int:
        if self._zip.shape[0] == 0 or self._rods.size == 0:
            return 0
        rr = float(self.cfg["rods"].get("radius", 0.006))
        zr = self._zip_rod_radius()
        margin = float(self._pcfg.get("zip_rod_contact_margin", 0.0))
        min_dist = rr + zr + margin
        strength = float(np.clip(self._pcfg.get("zip_rod_projection_strength", 0.85), 0.0, 1.0))
        seg_a = self._rods[:, :-1, :].reshape(-1, 3).astype(np.float64)
        seg_b = self._rods[:, 1:, :].reshape(-1, 3).astype(np.float64)
        from .curve_kernels import nearest_segments

        samples = self._zip.astype(np.float64)
        _, closest, distances = nearest_segments(samples, seg_a, seg_b)
        contacts = 0
        for idx, p_raw in enumerate(samples):
            if (pinned_first and idx == 0) or (pinned_last and idx == self._zip.shape[0] - 1):
                continue
            dist = float(distances[idx])
            if dist >= min_dist:
                continue
            closest_p = closest[idx]
            if prefer_under and p_raw[2] < closest_p[2] + min_dist:
                target_z = float(closest_p[2] - min_dist - 1.0e-4)
                if p_raw[2] > target_z:
                    self._zip[idx, 2] = np.float32((1.0 - strength) * p_raw[2] + strength * target_z)
                self._zip_vel[idx] *= 0.25
                contacts += 1
                continue
            elif dist > 1.0e-8:
                normal = (p_raw - closest_p) / dist
            else:
                normal = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
            correction = (min_dist - dist + 1.0e-4) * strength
            self._zip[idx] = (p_raw + normal * correction).astype(np.float32)
            self._zip_vel[idx] *= 0.35
            contacts += 1
        return contacts

    def _project_zip_rod_sample_safety(self, *, pinned_first: bool, pinned_last: bool) -> int:
        if self._zip.shape[0] == 0 or self._rods.size == 0:
            return 0
        rr = float(self.cfg["rods"].get("radius", 0.006))
        zr = self._zip_rod_radius()
        margin = float(self._pcfg.get("zip_rod_contact_margin", 0.0))
        min_dist = rr + zr + margin
        rod_points = self._rods.reshape(-1, 3).astype(np.float64)
        contacts = 0
        for idx, p_raw in enumerate(self._zip.astype(np.float64)):
            if (pinned_first and idx == 0) or (pinned_last and idx == self._zip.shape[0] - 1):
                continue
            d = p_raw[None, :] - rod_points
            d2 = np.sum(d * d, axis=1)
            best = int(np.argmin(d2))
            dist = float(np.sqrt(max(float(d2[best]), 0.0)))
            if dist >= min_dist:
                continue
            if dist > 1.0e-8:
                normal = d[best] / dist
            else:
                normal = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
            self._zip[idx] = (p_raw + normal * (min_dist - dist + 1.0e-4)).astype(np.float32)
            self._zip_vel[idx] *= 0.2
            contacts += 1
        return contacts

    def _project_zip_rod_segment_samples(self, *, pinned_first: bool, pinned_last: bool, prefer_under: bool) -> int:
        if self._zip.shape[0] < 2 or self._rods.size == 0:
            return 0
        sample_count = max(0, int(self._pcfg.get("zip_rod_segment_samples", 3)))
        if sample_count <= 0:
            return 0
        rr = float(self.cfg["rods"].get("radius", 0.006))
        zr = self._zip_rod_radius()
        margin = float(self._pcfg.get("zip_rod_contact_margin", 0.0))
        min_dist = rr + zr + margin
        strength = float(np.clip(self._pcfg.get("zip_rod_projection_strength", 0.85), 0.0, 1.0))
        fractions = np.linspace(0.0, 1.0, sample_count + 2, dtype=np.float64)[1:-1]
        zip_seg_a = self._zip[:-1].astype(np.float64)
        zip_seg_b = self._zip[1:].astype(np.float64)
        samples = ((1.0 - fractions[None, :, None]) * zip_seg_a[:, None, :] + fractions[None, :, None] * zip_seg_b[:, None, :])
        flat_samples = samples.reshape(-1, 3)
        owner_seg = np.repeat(np.arange(self._zip.shape[0] - 1, dtype=np.int32), sample_count)
        owner_frac = np.tile(fractions, self._zip.shape[0] - 1)

        seg_a = self._rods[:, :-1, :].reshape(-1, 3).astype(np.float64)
        seg_b = self._rods[:, 1:, :].reshape(-1, 3).astype(np.float64)
        from .curve_kernels import nearest_segments

        bundle_center = self._rods.reshape(-1, 3).astype(np.float64).mean(axis=0)
        best, closest, dist = nearest_segments(flat_samples, seg_a, seg_b)
        hit_idxs = np.flatnonzero(dist < min_dist)
        side_barrier = bool(self._pcfg.get("zip_rod_segment_side_barrier_enabled", False)) and not prefer_under
        side_clearance = max(0.0, float(self._pcfg.get("zip_rod_segment_side_barrier_clearance", rr + zr + 0.002)))
        side_extra = max(0.0, float(self._pcfg.get("zip_rod_segment_side_barrier_extra", 0.0)))
        contacts = 0
        for sample_idx in hit_idxs:
            seg_idx = int(owner_seg[sample_idx])
            a_pinned = pinned_first and seg_idx == 0
            b_pinned = pinned_last and seg_idx + 1 == self._zip.shape[0] - 1
            if a_pinned and b_pinned:
                continue
            frac = float(owner_frac[sample_idx])
            p_raw = flat_samples[sample_idx]
            best_idx = int(best[sample_idx])
            closest_p = closest[sample_idx]
            sample_dist = float(dist[sample_idx])
            correction: np.ndarray
            if side_barrier and sample_dist < side_clearance:
                rod_center = 0.5 * (seg_a[best_idx] + seg_b[best_idx])
                side = float(np.sign(rod_center[1] - bundle_center[1]))
                if abs(float(rod_center[1] - bundle_center[1])) < 0.010:
                    side = float(np.sign(p_raw[1] - bundle_center[1])) or 1.0
                target_y = float(rod_center[1] + side * (side_clearance + side_extra))
                if side > 0.0 and p_raw[1] < target_y:
                    correction = np.asarray([0.0, target_y - p_raw[1], 0.0], dtype=np.float64) * strength
                elif side < 0.0 and p_raw[1] > target_y:
                    correction = np.asarray([0.0, target_y - p_raw[1], 0.0], dtype=np.float64) * strength
                elif sample_dist > 1.0e-8:
                    correction = (p_raw - closest_p) / sample_dist * (min_dist - sample_dist + 1.0e-4) * strength
                else:
                    correction = np.asarray([0.0, side * (side_clearance + side_extra), 0.0], dtype=np.float64) * strength
            elif prefer_under and p_raw[2] < closest_p[2] + min_dist:
                target_z = float(closest_p[2] - min_dist - 1.0e-4)
                if p_raw[2] <= target_z:
                    continue
                correction = np.asarray([0.0, 0.0, target_z - p_raw[2]], dtype=np.float64) * strength
            elif sample_dist > 1.0e-8:
                correction = (p_raw - closest_p) / sample_dist * (min_dist - sample_dist + 1.0e-4) * strength
            else:
                correction = np.asarray([0.0, 0.0, 1.0e-4 + min_dist], dtype=np.float64) * strength

            wa = 0.0 if a_pinned else float(1.0 - frac)
            wb = 0.0 if b_pinned else float(frac)
            wsum = wa + wb
            if wsum <= 1.0e-8:
                continue
            self._zip[seg_idx] = (self._zip[seg_idx].astype(np.float64) + correction * (wa / wsum)).astype(np.float32)
            self._zip[seg_idx + 1] = (self._zip[seg_idx + 1].astype(np.float64) + correction * (wb / wsum)).astype(np.float32)
            self._zip_vel[seg_idx] *= 0.35
            self._zip_vel[seg_idx + 1] *= 0.35
            contacts += 1
        return contacts

    def _count_arm_block_contacts(self, boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]]) -> int:
        contacts = 0
        block_aabbs = self._block_aabbs(float(self.cfg.get("arms", {}).get("collision_padding", 0.004)))
        for item in boxes:
            tf, center, half = item[:3]
            r = tf[:3, :3]
            t = tf[:3, 3]
            local_corners = _box_corners(center, half)
            world_corners = local_corners @ r.T + t[None, :]
            for lo, hi in block_aabbs:
                arm_corners_inside = np.all((world_corners >= lo[None, :]) & (world_corners <= hi[None, :]), axis=1)
                if bool(np.any(arm_corners_inside)):
                    contacts += int(np.count_nonzero(arm_corners_inside))
                block_center = 0.5 * (lo + hi)
                block_half = 0.5 * (hi - lo)
                block_corners = _box_corners(block_center, block_half)
                block_local = (block_corners - t[None, :]) @ r
                rel = block_local - center[None, :]
                block_corners_inside = np.all(np.abs(rel) <= half[None, :], axis=1)
                if bool(np.any(block_corners_inside)):
                    contacts += int(np.count_nonzero(block_corners_inside))
        return contacts

    def _count_arm_table_contacts(self, boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]], table_z: float) -> int:
        contacts = 0
        pad = float(self.cfg.get("arms", {}).get("collision_padding", 0.004))
        for tf, center, half, link in boxes:
            if link == "panda_link0":
                continue
            r = tf[:3, :3]
            t = tf[:3, 3]
            world_corners = _box_corners(center, half) @ r.T + t[None, :]
            contacts += int(np.count_nonzero(world_corners[:, 2] < float(table_z) + pad))
        return contacts

    def _count_zip_rod_contacts(self) -> int:
        rr = float(self.cfg["rods"].get("radius", 0.006))
        zr = self._zip_rod_radius()
        thresh2 = (rr + zr + 0.003) ** 2
        count = 0
        flat_rods = self._rods.reshape(-1, 3)
        for p in self._zip[::2]:
            d2 = np.sum((flat_rods[::3] - p) ** 2, axis=1)
            if float(d2.min()) < thresh2:
                count += 1
        return count

    def _count_rod_rod_contacts(self) -> int:
        rr = float(self.cfg["rods"].get("radius", 0.006))
        thresh2 = (2.0 * rr + 0.001) ** 2
        count = 0
        for i in range(self._rods.shape[0]):
            for j in range(i + 1, self._rods.shape[0]):
                d2 = np.sum((self._rods[i, ::4] - self._rods[j, ::4]) ** 2, axis=1)
                count += int(np.any(d2 < thresh2))
        return count

    def _build_arms(self) -> list[ArmRuntime]:
        acfg = dict(self.cfg.get("arms", {}) or {})
        urdf_path = Path(acfg.get("urdf", "data/runtime/robots/franka_panda/panda.urdf"))
        shared_urdf = PandaURDF(urdf_path)
        defaults = {
            "arm_a": {"base_xyz": [0.0, -0.55, 0.0], "base_yaw": 0.0},
            "arm_b": {"base_xyz": [0.0, 0.55, 0.0], "base_yaw": 3.141592653589793},
        }
        out: list[ArmRuntime] = []
        for name in ("arm_a", "arm_b"):
            cfg = dict(defaults[name])
            cfg.update(dict(acfg.get(name, {}) or {}))
            base = transform_from_xyz_yaw(cfg.get("base_xyz", defaults[name]["base_xyz"]), float(cfg.get("base_yaw", defaults[name]["base_yaw"])))
            rest_q = np.asarray(cfg.get("rest_q", acfg.get("rest_q", [0.0, -0.72, 0.0, -2.28, 0.0, 1.72, 0.78])), dtype=np.float64)
            boxes = self._build_arm_boxes(shared_urdf, name)
            out.append(ArmRuntime(
                name=name,
                urdf=shared_urdf,
                base_transform=base,
                rest_q=rest_q,
                boxes=boxes,
                finger_open_q=float(cfg.get("finger_open_q", acfg.get("finger_open_q", 0.024))),
                finger_closed_q=float(cfg.get("finger_closed_q", acfg.get("finger_closed_q", 0.007))),
                ik_stride=max(1, int(cfg.get("ik_stride", acfg.get("ik_stride", 4)))),
                ik_iterations=max(8, int(cfg.get("ik_iterations", acfg.get("ik_iterations", 56)))),
            ))
        return out

    def _build_arm_boxes(self, urdf: PandaURDF, arm_name: str) -> list[ArmBox]:
        boxes: list[ArmBox] = []
        padding = float(self.cfg.get("arms", {}).get("collision_padding", 0.004))
        for col in urdf.collisions:
            if not col.mesh_path.exists():
                continue
            verts = load_obj_vertices(col.mesh_path)
            if verts.size == 0:
                continue
            verts_link = apply_transform(verts, col.transform)
            lo = verts_link.min(axis=0)
            hi = verts_link.max(axis=0)
            center = (lo + hi) * 0.5
            half = np.maximum((hi - lo) * 0.5 + padding, 0.004)
            boxes.append(ArmBox(arm=arm_name, link=col.link, center_link=center.astype(np.float32), half_extents=half.astype(np.float32)))
        return boxes

    def _build_arm_trajectories(self, times: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        robot_q: dict[str, np.ndarray] = {}
        finger_q: dict[str, np.ndarray] = {}
        for arm in self._arms:
            targets, fingers = self._targets_for_arm(arm.name, times, arm)
            n = times.shape[0]
            stride = max(1, int(arm.ik_stride))
            key_idx = np.unique(np.r_[np.arange(0, n, stride), n - 1]).astype(np.int32)
            key_q = solve_ik_trajectory(
                arm.urdf,
                targets[key_idx],
                fingers[key_idx],
                arm.base_transform,
                arm.rest_q,
                iterations=arm.ik_iterations,
            )
            full_q = np.empty((n, 7), dtype=np.float32)
            for j in range(7):
                full_q[:, j] = np.interp(times, times[key_idx], key_q[:, j]).astype(np.float32)
            robot_q[arm.name] = full_q
            finger_q[arm.name] = fingers.astype(np.float32)
        return robot_q, finger_q

    def _targets_for_arm(self, name: str, times: np.ndarray, arm: ArmRuntime) -> tuple[np.ndarray, np.ndarray]:
        targets = np.empty((times.shape[0], 3), dtype=np.float32)
        fingers = np.empty(times.shape[0], dtype=np.float32)
        side = "a" if name == "arm_a" else "b"
        acfg = self.cfg.get("arms", {})
        arm_cfg = dict(acfg.get(name, {}) or {})
        visual_offset = np.asarray(arm_cfg.get("visual_grasp_offset", [0.0, 0.0, 0.0]), dtype=np.float32)
        use_visual_offset = bool(acfg.get("visual_grasp_offset_enabled", False))
        min_finger_q = float(acfg.get("visual_min_finger_q", 0.0))
        for i, t_raw in enumerate(times):
            t = float(t_raw)
            tighten = smoothstep(self.timeline.feed_lock_end, self.timeline.tighten_end, t)
            drivers = self.storyboard.drivers_at(t, tighten)
            if side == "a":
                target = self.storyboard.gripper_target_at("a", t, drivers["a_grasp"])
            else:
                target = self.storyboard.gripper_target_at("b", t, drivers["b_grasp"])
            target_arr = np.asarray(target, dtype=np.float32)
            if use_visual_offset:
                target_arr = target_arr + visual_offset
            targets[i] = target_arr
            gap = self.storyboard.finger_gap_at(t, side=side)
            u = np.clip((float(gap) - float(self.cfg["grippers"].get("finger_gap_closed", 0.019))) / max(1.0e-6, float(self.cfg["grippers"].get("finger_gap_open", 0.036)) - float(self.cfg["grippers"].get("finger_gap_closed", 0.019))), 0.0, 1.0)
            fingers[i] = max(min_finger_q, (1.0 - u) * arm.finger_closed_q + u * arm.finger_open_q)
        return targets, fingers

    def _arm_boxes_for_frame(self, robot_q: dict[str, np.ndarray], finger_q: dict[str, np.ndarray], idx: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, str]]:
        boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
        for arm in self._arms:
            q = robot_q[arm.name][idx]
            fq = float(finger_q[arm.name][idx])
            link_tf = arm.urdf.fk(q, fq, arm.base_transform)
            for box in arm.boxes:
                tf = link_tf.get(box.link)
                if tf is None:
                    continue
                boxes.append((tf.astype(np.float32), box.center_link.astype(np.float32), box.half_extents.astype(np.float32), box.link))
        return boxes


def _box_corners(center: np.ndarray, half: np.ndarray) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64)
    h = np.asarray(half, dtype=np.float64)
    signs = np.asarray(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ],
        dtype=np.float64,
    )
    return c[None, :] + signs * h[None, :]


def diagnostics_to_json_array(frames: list[PhysicsFrame]) -> np.ndarray:
    return np.asarray([json.dumps(f.diagnostics, sort_keys=True) for f in frames])
