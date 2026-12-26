from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .geometry import (
    RigidPose,
    quat_from_yaw,
    quat_identity,
    rod_lines,
    sample_smooth_polyline,
    scene_rigid_specs,
)
from .timeline import Timeline, lerp, smoothstep
from .zip_threading import (
    lock_tail_controls as build_lock_tail_controls,
    lock_tail_points as build_lock_tail_points,
    sample_polyline_with_controls,
    tail_has_entered_lock,
    threaded_lock_path as build_threaded_lock_path,
    threaded_tail_count,
)


@dataclass(frozen=True)
class StoryboardFrame:
    t: float
    phase: str
    rods: np.ndarray
    zip_points: np.ndarray
    rigid_poses: dict[str, RigidPose]
    tighten: float


class RodZipTieStoryboard:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.timeline = Timeline.from_cfg(cfg)
        self.rigid_specs = scene_rigid_specs(cfg)
        self.rigid_names = [s.name for s in self.rigid_specs]
        self._z = {k: np.asarray(v, dtype=np.float32) for k, v in cfg["zip_tie"].items() if isinstance(v, list)}
        self._a_home = np.asarray(cfg["grippers"].get("a_home", [0.13, -0.31, 0.205]), dtype=np.float32)
        self._b_home = np.asarray(cfg["grippers"].get("b_home", [0.10, 0.305, 0.205]), dtype=np.float32)

    @property
    def dt(self) -> float:
        return float(self.cfg["sim"]["dt"])

    @property
    def duration(self) -> float:
        return float(self.cfg["sim"]["duration"])

    @property
    def n_zip_points(self) -> int:
        return int(self.cfg["zip_tie"].get("points", 96))

    def frame(self, t: float) -> StoryboardFrame:
        tt = self.timeline
        phase = tt.phase(t)
        tighten = smoothstep(tt.feed_lock_end, tt.tighten_end, t)
        rods = rod_lines(self.cfg, tighten=tighten)
        drivers = self.drivers_at(t, tighten)
        zip_points = self._zip_points(t, tighten, drivers)
        poses = self._rigid_poses(t, drivers)
        return StoryboardFrame(float(t), phase, rods, zip_points, poses, float(tighten))

    def drivers_at(self, t: float, tighten: float | None = None) -> dict[str, np.ndarray]:
        if tighten is None:
            tighten = smoothstep(self.timeline.feed_lock_end, self.timeline.tighten_end, float(t))
        return self._driver_state(float(t), float(tighten))

    def tail_entered_lock(self, throat: np.ndarray, pull: np.ndarray, tail: np.ndarray) -> bool:
        return self._tail_has_entered_lock(throat, pull, tail)

    def lock_points_at(self, head: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._lock_points(head, float(t))

    def gripper_target_at(self, side: str, t: float, grasp: np.ndarray) -> np.ndarray:
        if side == "a":
            return self._a_target(float(t), grasp)
        if side == "b":
            return self._b_target(float(t), grasp)
        raise ValueError(f"unknown gripper side: {side!r}")

    def finger_gap_at(self, t: float, *, side: str) -> float:
        return self._finger_gap(float(t), side=side)

    def rigid_poses_from_drivers(self, t: float, drivers: dict[str, np.ndarray]) -> dict[str, RigidPose]:
        return self._rigid_poses(float(t), drivers)

    def _driver_state(self, t: float, tighten: float) -> dict[str, np.ndarray]:
        z = self._z
        tt = self.timeline
        gcfg = self.cfg["grippers"]
        a_offset = np.asarray(gcfg.get("a_grasp_offset", gcfg.get("lift_offset", [0.0, 0.0, 0.020])), dtype=np.float32)
        b_offset = np.asarray(gcfg.get("b_grasp_offset", [0.0, 0.0, 0.014]), dtype=np.float32)
        if "b_feed_grasp_offset" in gcfg:
            b_feed_offset = np.asarray(gcfg["b_feed_grasp_offset"], dtype=np.float32)
            b_offset = lerp(b_offset, b_feed_offset, smoothstep(tt.wrap_top_end, tt.align_lock_end, t)).astype(np.float32)

        head_staging = z["head_staging"]
        tail_staging = z["tail_staging"]
        head_lift = self._zip_cfg_point("head_lift", head_staging + np.asarray([0.0, 0.0, 0.070], dtype=np.float32))
        head_far = self._zip_cfg_point("head_far", head_lift)
        head_insert = self._zip_cfg_point("head_insert", z.get("head_drop", head_staging))
        head_near = z["head_near"]
        under_near = z["under_near"]
        under_far = z["under_far"]
        tail_exposed = z.get("tail_exposed", under_far)
        b_tail_grasp_point = z.get("b_tail_grasp_point", tail_exposed)
        top_far = z["top_far"]
        final_head = np.asarray(
            [
                float(z["final_center"][0]),
                -float(self.cfg["zip_tie"].get("final_radius_y", 0.060)),
                float(z["final_center"][2]),
            ],
            dtype=np.float32,
        )

        if t < tt.a_grasp_start:
            head = head_staging
        elif t < tt.a_grasp_end:
            head = head_staging
        elif t < tt.aim_under_end:
            u = smoothstep(tt.a_grasp_end, tt.aim_under_end, t)
            head = self._staged_route_point(head_staging, head_lift, head_far, head_insert, under_near, u)
        elif t < tt.tail_under_end:
            u = smoothstep(tt.aim_under_end, tt.tail_under_end, t)
            head = lerp(under_near, head_near, u)
        elif t < tt.feed_lock_end or bool(self.cfg["zip_tie"].get("head_fixed_after_lift", False)):
            head = head_near
        else:
            head = lerp(head_near, final_head, tighten)

        lock_entry, lock_throat, pull_out = self._lock_points(head, t)
        lock_standoff = self._lock_entry_standoff(lock_entry, lock_throat)
        if t < tt.a_grasp_end:
            tail = tail_staging
        elif t < tt.tail_under_end:
            tail = lerp(tail_staging, tail_exposed, smoothstep(tt.a_grasp_end, tt.tail_under_end, t))
        elif t < tt.b_grasp_end:
            tail = lerp(tail_exposed, b_tail_grasp_point, smoothstep(tt.tail_under_end, tt.b_grasp_end, t))
        elif t < tt.wrap_top_end:
            tail = lerp(b_tail_grasp_point, top_far, smoothstep(tt.b_grasp_end, tt.wrap_top_end, t))
        elif t < tt.align_lock_end:
            tail = lerp(top_far, lock_standoff, smoothstep(tt.wrap_top_end, tt.align_lock_end, t))
        elif t < tt.feed_lock_end:
            tail = self._feed_tail_point(lock_standoff, lock_entry, pull_out, smoothstep(tt.align_lock_end, tt.feed_lock_end, t))
        else:
            if "pull_final_offset" in self.cfg["zip_tie"]:
                pull_final = self._head_local_point(head, t, np.asarray(self.cfg["zip_tie"]["pull_final_offset"], dtype=np.float32))
            else:
                pull_final = pull_out + np.asarray([0.0, -0.055, 0.020], dtype=np.float32)
            tail = lerp(pull_out, pull_final, tighten)

        return {
            "head": head.astype(np.float32),
            "tail": tail.astype(np.float32),
            "lock_entry": lock_entry.astype(np.float32),
            "lock_throat": lock_throat.astype(np.float32),
            "pull_out": pull_out.astype(np.float32),
            "a_grasp": (head + a_offset).astype(np.float32),
            "b_grasp": (tail + b_offset).astype(np.float32),
        }

    def _head_lift_u(self, t: float) -> float:
        zcfg = self.cfg["zip_tie"]
        start = float(zcfg.get("head_lift_start", self.timeline.a_grasp_end))
        end = float(zcfg.get("head_lift_end", self.timeline.aim_under_end))
        return smoothstep(start, end, float(t))

    def _head_lift_angle(self, t: float) -> float:
        degrees = float(self.cfg["zip_tie"].get("head_lift_degrees", 88.0))
        return math.radians(degrees) * self._head_lift_u(t)

    def _head_frame(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        angle = -self._head_lift_angle(t)
        c = float(math.cos(angle))
        s = float(math.sin(angle))
        tangent = np.asarray([0.0, c, s], dtype=np.float32)
        side = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        up = np.asarray([0.0, -s, c], dtype=np.float32)
        return tangent, side, up

    def _head_quat(self, t: float) -> np.ndarray:
        half = -0.5 * self._head_lift_angle(t)
        return np.asarray([math.sin(half), 0.0, 0.0, math.cos(half)], dtype=np.float32)

    def _head_local_point(self, head: np.ndarray, t: float, offset: np.ndarray) -> np.ndarray:
        tangent, side, up = self._head_frame(t)
        off = np.asarray(offset, dtype=np.float32)
        h = np.asarray(head, dtype=np.float32)
        return (h + side * off[0] + tangent * off[1] + up * off[2]).astype(np.float32)

    def _lock_points(self, head: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        zcfg = self.cfg["zip_tie"]
        entry = np.asarray(zcfg.get("lock_entry_offset", [0.0, 0.025, 0.0]), dtype=np.float32)
        throat = np.asarray(zcfg.get("lock_throat_offset", [0.0, 0.0, 0.0]), dtype=np.float32)
        pull = np.asarray(zcfg.get("pull_out_offset", [0.0, -0.112, 0.012]), dtype=np.float32)
        return self._head_local_point(head, t, entry), self._head_local_point(head, t, throat), self._head_local_point(head, t, pull)

    def _lock_entry_standoff(self, entry: np.ndarray, throat: np.ndarray) -> np.ndarray:
        zcfg = self.cfg["zip_tie"]
        direction = np.asarray(entry, dtype=np.float32) - np.asarray(throat, dtype=np.float32)
        norm = float(np.linalg.norm(direction))
        if norm <= 1.0e-8:
            direction = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
        else:
            direction /= norm
        distance = float(zcfg.get("prelock_entry_standoff", 0.024))
        lift = float(zcfg.get("prelock_entry_lift", 0.006))
        out = np.asarray(entry, dtype=np.float32) + direction * distance
        out[2] += lift
        return out.astype(np.float32)

    @staticmethod
    def _feed_tail_point(standoff: np.ndarray, entry: np.ndarray, pull: np.ndarray, u: float) -> np.ndarray:
        uu = float(np.clip(u, 0.0, 1.0))
        if uu < 0.30:
            return lerp(standoff, entry, smoothstep(0.0, 0.30, uu)).astype(np.float32)
        return lerp(entry, pull, smoothstep(0.24, 1.0, uu)).astype(np.float32)

    def _zip_points(self, t: float, tighten: float, drivers: dict[str, np.ndarray]) -> np.ndarray:
        z = self._z
        tt = self.timeline
        n = self.n_zip_points
        head = drivers["head"]
        tail = drivers["tail"]
        head_near = z["head_near"]
        under_near = z["under_near"]
        under_far = z["under_far"]
        top_far = z["top_far"]
        top_mid = z["top_mid"]
        lock_entry = drivers["lock_entry"]
        lock_throat = drivers["lock_throat"]
        pull_out = drivers["pull_out"]
        under_mid = self._under_mid()

        if t < tt.a_grasp_end:
            return self._zip_on_block_path(head, tail, n)

        if t < tt.aim_under_end:
            u = smoothstep(tt.a_grasp_end, tt.aim_under_end, t)
            support = self._block_support_points()
            head_lift = self._zip_cfg_point("head_lift", support[0] + np.asarray([0.0, 0.0, 0.066], dtype=np.float32))
            head_far = self._zip_cfg_point("head_far", head_lift)
            head_insert = self._zip_cfg_point("head_insert", z.get("head_drop", under_near))
            mid_lift = self._zip_cfg_point("zip_clear_mid", support[1] + np.asarray([0.0, 0.0, 0.066], dtype=np.float32))
            far_lift = self._zip_cfg_point("zip_clear_far", support[2] + np.asarray([0.0, 0.0, 0.066], dtype=np.float32))
            mid_far = self._zip_cfg_point("zip_far_mid", head_far + np.asarray([-0.020, 0.040, 0.0], dtype=np.float32))
            far_far = self._zip_cfg_point("zip_far_tail", head_far + np.asarray([-0.040, 0.450, 0.0], dtype=np.float32))
            mid_insert = self._zip_cfg_point("zip_insert_mid", under_mid + np.asarray([0.150, -0.135, 0.014], dtype=np.float32))
            far_insert = self._zip_cfg_point("zip_insert_far", under_far + np.asarray([0.115, 0.014, 0.014], dtype=np.float32))
            tail_insert = self._zip_cfg_point("zip_tail_insert", tail)

            near = self._staged_route_point(support[0], head_lift, head_far, head_insert, under_near, u)
            mid = self._staged_route_point(support[1], mid_lift, mid_far, mid_insert, under_mid, u)
            far = self._staged_route_point(support[2], far_lift, far_far, far_insert, under_far, u)
            tail_control = self._staged_route_point(tail, far_lift, far_far, tail_insert, tail, u)
            near = self._nondegenerate_near_control(head, near, mid)
            return sample_smooth_polyline([head, near, mid, far, tail_control], n, tension=0.08)

        if t < tt.tail_under_end:
            return self._under_path_points(head, under_near, under_mid, under_far, tail, n, tension=0.16)

        if t < tt.b_grasp_end:
            return self._under_path_points(head, under_near, under_mid, under_far, tail, n, tension=0.16)

        if t < tt.wrap_top_end:
            return self._under_path_points(head, under_near, under_mid, under_far, tail, n, tension=0.0)

        if t < tt.align_lock_end:
            u = smoothstep(tt.wrap_top_end, tt.align_lock_end, t)
            return self._prelock_slack_path(head, under_near, under_mid, under_far, top_far, top_mid, tail, u, n)

        if t < tt.feed_lock_end:
            loop_controls = [head, under_near, under_mid, under_far, top_far, top_mid]
            entry_axis = np.asarray(lock_throat, dtype=np.float32) - np.asarray(lock_entry, dtype=np.float32)
            entry_axis_len = float(np.linalg.norm(entry_axis))
            entry_blend = 0.0
            if entry_axis_len > 1.0e-8:
                entry_axis /= entry_axis_len
                entry_progress = float(np.dot(np.asarray(tail, dtype=np.float32) - np.asarray(lock_entry, dtype=np.float32), entry_axis))
                capture = float(self.cfg["zip_tie"].get("lock_entry_capture_distance", 0.006))
                blend_distance = float(self.cfg["zip_tie"].get("lock_entry_approach_blend_distance", 0.018))
                entry_blend = smoothstep(-capture, capture + blend_distance, entry_progress)
            direct_approach = sample_smooth_polyline([*loop_controls, tail], n, tension=0.22)
            entry_approach = sample_smooth_polyline([*loop_controls, lock_entry, tail], n, tension=0.22)
            approach = ((1.0 - entry_blend) * direct_approach + entry_blend * entry_approach).astype(np.float32)
            start_blend_duration = float(self.cfg["zip_tie"].get("feed_start_path_blend_duration", 0.60))
            if start_blend_duration > 1.0e-6:
                start_blend = smoothstep(tt.align_lock_end, tt.align_lock_end + start_blend_duration, t)
                prelock_final = self._prelock_slack_path(head, under_near, under_mid, under_far, top_far, top_mid, tail, 1.0, n)
                approach = ((1.0 - start_blend) * prelock_final + start_blend * approach).astype(np.float32)
            approach[0] = np.asarray(head, dtype=np.float32)
            approach[-1] = np.asarray(tail, dtype=np.float32)
            threaded = self._threaded_lock_path(
                [head, under_near, under_mid, under_far, top_far, top_mid, lock_entry],
                self._lock_tail_controls(lock_entry, lock_throat, pull_out, tail),
                n,
            )
            slot_axis = np.asarray(pull_out, dtype=np.float32) - np.asarray(lock_throat, dtype=np.float32)
            slot_axis_len = float(np.linalg.norm(slot_axis))
            slot_progress = 0.0
            if slot_axis_len > 1.0e-8:
                slot_axis /= slot_axis_len
                slot_progress = float(np.dot(np.asarray(tail, dtype=np.float32) - np.asarray(lock_throat, dtype=np.float32), slot_axis))
            zcfg = self.cfg["zip_tie"]
            engage = float(zcfg.get("lock_thread_engage_distance", 0.014))
            slot_blend = smoothstep(engage, engage + float(zcfg.get("lock_thread_blend_distance", 0.024)), slot_progress)
            time_blend = smoothstep(tt.align_lock_end, tt.feed_lock_end, t)
            mode = str(zcfg.get("lock_thread_blend_mode", "product"))
            if mode == "slot":
                blend = slot_blend
            elif mode == "time":
                blend = time_blend
            else:
                blend = slot_blend * time_blend
            out = ((1.0 - blend) * approach + blend * threaded).astype(np.float32)
            out[0] = np.asarray(head, dtype=np.float32)
            out[-1] = np.asarray(tail, dtype=np.float32)
            return out

        pre_lock_loop = self._lock_loop_points([head, under_near, under_mid, under_far, top_far, top_mid, lock_entry], n)
        tight_loop = self._tightened_loop_points(head, lock_entry, under_far, top_mid, tighten, n)
        blend = smoothstep(tt.feed_lock_end, tt.feed_lock_end + float(self.cfg["zip_tie"].get("lock_topology_blend", 0.80)), t)
        loop = ((1.0 - blend) * pre_lock_loop + blend * tight_loop).astype(np.float32)
        loop[0] = head
        loop[-1] = lock_entry
        lock_tail = self._lock_tail_points(self._lock_tail_controls(lock_entry, lock_throat, pull_out, tail), n)
        return np.vstack([loop, lock_tail[1:]]).astype(np.float32)

    def _nondegenerate_near_control(self, head: np.ndarray, near: np.ndarray, next_point: np.ndarray) -> np.ndarray:
        zcfg = self.cfg["zip_tie"]
        min_dist = float(zcfg.get("under_near_control_min_distance", 0.012))
        full_dist = float(zcfg.get("under_near_control_full_distance", 0.045))
        fraction = float(zcfg.get("under_near_control_fallback_fraction", 0.30))
        head_arr = np.asarray(head, dtype=np.float32)
        near_arr = np.asarray(near, dtype=np.float32)
        next_arr = np.asarray(next_point, dtype=np.float32)
        dist = float(np.linalg.norm(near_arr - head_arr))
        fallback = lerp(head_arr, next_arr, fraction)
        blend = smoothstep(min_dist, full_dist, dist)
        return lerp(fallback, near_arr, blend).astype(np.float32)

    def _under_path_points(
        self,
        head: np.ndarray,
        under_near: np.ndarray,
        under_mid: np.ndarray,
        under_far: np.ndarray,
        tail: np.ndarray,
        n: int,
        *,
        tension: float,
    ) -> np.ndarray:
        near = self._nondegenerate_near_control(head, under_near, under_mid)
        return sample_smooth_polyline([head, near, under_mid, under_far, tail], n, tension=tension)

    def _under_mid(self) -> np.ndarray:
        z = self._z
        p = 0.5 * (z["under_near"] + z["under_far"])
        p = p.astype(np.float32).copy()
        p[0] += float(self.cfg["zip_tie"].get("under_mid_x_offset", 0.018))
        return p

    def _prelock_slack_path(
        self,
        head: np.ndarray,
        under_near: np.ndarray,
        under_mid: np.ndarray,
        under_far: np.ndarray,
        top_far: np.ndarray,
        top_mid: np.ndarray,
        tail: np.ndarray,
        u: float,
        n: int,
    ) -> np.ndarray:
        zcfg = self.cfg["zip_tie"]
        sag = float(zcfg.get("prelock_slack_sag", 0.030))
        lift = float(zcfg.get("prelock_tail_lift", 0.018))
        uu = float(np.clip(u, 0.0, 1.0))
        prior = self._under_path_points(head, under_near, under_mid, under_far, tail, n, tension=0.0)
        support = lerp(top_far, top_mid, smoothstep(0.32, 1.0, uu))
        support[2] -= sag * float(np.sin(np.pi * uu))
        tail_lead = lerp(support, tail, 0.58)
        tail_lead[2] += lift * smoothstep(0.45, 1.0, uu) - 0.45 * sag * float(1.0 - uu)
        near = self._nondegenerate_near_control(head, under_near, under_mid)
        slack = sample_smooth_polyline(
            [head, near, under_mid, under_far, support, tail_lead, tail],
            n,
            tension=0.28,
        )
        blend = smoothstep(0.08, 0.22, uu)
        if blend <= 0.0:
            return prior.astype(np.float32)
        if blend >= 1.0:
            return slack.astype(np.float32)
        out = ((1.0 - blend) * prior + blend * slack).astype(np.float32)
        out[0] = np.asarray(head, dtype=np.float32)
        out[-1] = np.asarray(tail, dtype=np.float32)
        return out

    def _zip_cfg_point(self, name: str, fallback: np.ndarray) -> np.ndarray:
        return np.asarray(self._z.get(name, fallback), dtype=np.float32)

    @staticmethod
    def _staged_route_point(
        start: np.ndarray,
        lifted: np.ndarray,
        far: np.ndarray,
        insert: np.ndarray,
        final: np.ndarray,
        u: float,
    ) -> np.ndarray:
        p = lerp(start, lifted, smoothstep(0.0, 0.20, u))
        p = lerp(p, far, smoothstep(0.16, 0.48, u))
        p = lerp(p, insert, smoothstep(0.68, 0.88, u))
        return lerp(p, final, smoothstep(0.86, 1.0, u)).astype(np.float32)

    def _threaded_tail_count(self, n: int) -> int:
        return threaded_tail_count(self.cfg["zip_tie"], n, default_count=14, min_count=8)

    def _lock_loop_points(self, controls: list[np.ndarray], n: int, *, tension: float = 0.20) -> np.ndarray:
        tail_count = self._threaded_tail_count(n)
        loop_count = max(2, int(n) - tail_count + 1)
        loop = sample_smooth_polyline(controls, loop_count, tension=tension)
        loop[0] = np.asarray(controls[0], dtype=np.float32)
        loop[-1] = np.asarray(controls[-1], dtype=np.float32)
        return loop.astype(np.float32)

    def _lock_tail_points(self, controls: list[np.ndarray], n: int) -> np.ndarray:
        return build_lock_tail_points(self.cfg["zip_tie"], controls, n, default_count=14, min_count=8)

    def _tail_has_entered_lock(self, throat: np.ndarray, pull: np.ndarray, tail: np.ndarray) -> bool:
        return tail_has_entered_lock(self.cfg["zip_tie"], throat, pull, tail)

    def _lock_tail_controls(
        self,
        entry: np.ndarray,
        throat: np.ndarray,
        pull: np.ndarray,
        tail: np.ndarray,
    ) -> list[np.ndarray]:
        return build_lock_tail_controls(self.cfg["zip_tie"], entry, throat, pull, tail)

    @staticmethod
    def _sample_polyline_with_controls(controls: list[np.ndarray], n: int) -> np.ndarray:
        return sample_polyline_with_controls(controls, n)

    def _threaded_lock_path(
        self,
        loop_controls: list[np.ndarray],
        tail_controls: list[np.ndarray],
        n: int,
        *,
        tension: float = 0.20,
    ) -> np.ndarray:
        return build_threaded_lock_path(
            self.cfg["zip_tie"],
            loop_controls,
            tail_controls,
            n,
            tension=tension,
            default_count=14,
            min_count=8,
        )

    def _tightened_loop_points(
        self,
        head: np.ndarray,
        lock_entry: np.ndarray,
        under_far: np.ndarray,
        top_mid: np.ndarray,
        tighten: float,
        n: int,
    ) -> np.ndarray:
        z = self._z
        center = z["final_center"].copy()
        head_near = z["head_near"]
        ry0 = float(abs(under_far[1] - head_near[1]) * 0.5)
        rz0 = float(abs(top_mid[2] - under_far[2]) * 0.5)
        ry = (1.0 - tighten) * ry0 + tighten * float(self.cfg["zip_tie"].get("final_radius_y", 0.060))
        rz = (1.0 - tighten) * rz0 + tighten * float(self.cfg["zip_tie"].get("final_radius_z", 0.042))
        c = center.astype(np.float32)
        c[1] = float(head[1] + ry)
        c[2] = float(head[2])
        angles = np.asarray(
            [-0.50, -0.76, -1.02, -1.30, -1.58, -1.86, -2.12],
            dtype=np.float32,
        ) * np.pi
        controls = []
        for theta in angles:
            p = np.zeros(3, dtype=np.float32)
            p[0] = c[0]
            p[1] = c[1] + ry * float(np.sin(theta))
            p[2] = c[2] + rz * float(np.cos(theta))
            controls.append(p)
        controls[0] = np.asarray(head, dtype=np.float32)
        controls.append(np.asarray(lock_entry, dtype=np.float32))
        return self._lock_loop_points(controls, n, tension=0.20)

    def _block_support_points(self) -> list[np.ndarray]:
        rcfg = self.cfg["rods"]
        zcfg = self.cfg["zip_tie"]
        table_arc_keys = ("table_arc_near", "table_arc_mid", "table_arc_far")
        if all(key in zcfg for key in table_arc_keys):
            return [np.asarray(zcfg[key], dtype=np.float32) for key in table_arc_keys]

        c = np.asarray(rcfg["right_block_center"], dtype=np.float32)
        half = np.asarray(rcfg.get("block_half_extents", [0.045, 0.095, 0.070]), dtype=np.float32)
        top_z = float(c[2] + half[2] + float(zcfg.get("radius", 0.0028)) * 0.85)
        y_edge = float(half[1] - 0.003)
        return [
            np.asarray([c[0], -y_edge, top_z], dtype=np.float32),
            np.asarray([c[0], 0.0, top_z], dtype=np.float32),
            np.asarray([c[0], y_edge, top_z], dtype=np.float32),
        ]

    def _block_under_entry_points(self) -> list[np.ndarray]:
        support = self._block_support_points()
        under_z = min(float(self._z["under_near"][2]), float(self._z["under_far"][2]))
        return [
            np.asarray([p[0], p[1], under_z], dtype=np.float32)
            for p in support
        ]

    def _zip_on_block_path(self, head: np.ndarray, tail: np.ndarray, n: int) -> np.ndarray:
        support = self._block_support_points()
        return sample_smooth_polyline([head, support[0], support[1], support[2], tail], n, tension=0.08)

    def _rigid_poses(self, t: float, drivers: dict[str, np.ndarray]) -> dict[str, RigidPose]:
        rcfg = self.cfg["rods"]
        head_pos = drivers["head"]
        poses: dict[str, RigidPose] = {
            "left_block": RigidPose(np.asarray(rcfg["left_block_center"], dtype=np.float32), quat_identity()),
            "right_block": RigidPose(np.asarray(rcfg["right_block_center"], dtype=np.float32), quat_identity()),
            "zip_head": RigidPose(head_pos.astype(np.float32), self._head_quat(t)),
        }
        poses.update(self._gripper_component_poses("a", self._a_target(t, drivers["a_grasp"]), yaw=0.0, gap=self._finger_gap(t, side="a")))
        poses.update(self._gripper_component_poses("b", self._b_target(t, drivers["b_grasp"]), yaw=np.pi, gap=self._finger_gap(t, side="b")))
        return poses

    def _a_target(self, t: float, grasp: np.ndarray) -> np.ndarray:
        tt = self.timeline
        if t < tt.a_grasp_start:
            return self._a_home
        if t < tt.a_grasp_end:
            return lerp(self._a_home, grasp, smoothstep(tt.a_grasp_start, tt.a_grasp_end, t))
        clear_start = float(self.cfg["grippers"].get("a_feed_clear_start", tt.wrap_top_end))
        clear_end = float(self.cfg["grippers"].get("a_feed_clear_end", clear_start))
        if t >= clear_start:
            clear_pose = np.asarray(self.cfg["grippers"].get("a_feed_clear_pose", self.cfg["grippers"].get("a_release_pose", [0.175, -0.305, 0.300])), dtype=np.float32)
            return lerp(grasp, clear_pose, smoothstep(clear_start, clear_end, t)).astype(np.float32)
        release_pose = np.asarray(self.cfg["grippers"].get("a_release_pose", [0.175, -0.305, 0.300]), dtype=np.float32)
        if t < tt.a_release_start:
            return grasp.astype(np.float32)
        if t < tt.a_release_end:
            return lerp(grasp, release_pose, smoothstep(tt.a_release_start, tt.a_release_end, t))
        return release_pose.astype(np.float32)

    def _b_target(self, t: float, grasp: np.ndarray) -> np.ndarray:
        tt = self.timeline
        if t < tt.tail_under_end:
            return self._b_home
        if t < tt.b_grasp_end:
            return lerp(self._b_home, grasp, smoothstep(tt.tail_under_end, tt.b_grasp_end, t))
        return grasp.astype(np.float32)

    def _finger_gap(self, t: float, *, side: str) -> float:
        gcfg = self.cfg["grippers"]
        open_gap = float(gcfg.get("finger_gap_open", 0.036))
        closed_gap = float(gcfg.get("finger_gap_closed", 0.019))
        tt = self.timeline
        if side == "a":
            close_u = smoothstep(tt.a_grasp_start, tt.a_grasp_end, t)
            release_u = smoothstep(tt.a_release_start, tt.a_release_end, t)
            held_gap = (1.0 - close_u) * open_gap + close_u * closed_gap
            return (1.0 - release_u) * held_gap + release_u * open_gap
        u = smoothstep(tt.tail_under_end, tt.b_grasp_end, t)
        return (1.0 - u) * open_gap + u * closed_gap

    def _gripper_component_poses(self, side: str, grasp: np.ndarray, *, yaw: float, gap: float) -> dict[str, RigidPose]:
        backoff = float(self.cfg["grippers"].get("grasp_backoff", 0.054))
        forward = np.asarray([np.sin(yaw), np.cos(yaw), 0.0], dtype=np.float32)
        right = np.asarray([np.cos(yaw), -np.sin(yaw), 0.0], dtype=np.float32)
        palm = grasp - forward * backoff
        finger_center = grasp - forward * 0.018
        quat = quat_from_yaw(yaw)
        return {
            f"{side}_palm": RigidPose(palm.astype(np.float32), quat),
            f"{side}_finger_left": RigidPose((finger_center + right * (0.5 * gap)).astype(np.float32), quat),
            f"{side}_finger_right": RigidPose((finger_center - right * (0.5 * gap)).astype(np.float32), quat),
        }
