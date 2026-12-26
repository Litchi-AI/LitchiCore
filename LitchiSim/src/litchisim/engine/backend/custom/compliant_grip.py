"""Finite-force tab capture by the two moving fingertip surfaces."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation



@dataclass(frozen=True)
class CompliantGripParameters:
    grip_capture_gap_m: float = 0.005
    grip_damping_N_s_m: float = 0.08
    grip_force_cap_N: float = 3.0
    grip_friction: float = 0.6
    grip_patch_radius_m: float = 0.005
    grip_release_gap_m: float = 0.015
    grip_stiffness_N_m: float = 50.0
    thumb_drag_force_cap_N: float = 3.0

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in self.__dict__.values()):
            raise ValueError('physical coefficients must be positive and finite')
        if self.grip_release_gap_m <= self.grip_capture_gap_m:
            raise ValueError('release gap must exceed capture gap')


@dataclass(frozen=True)
class GripStep:
    captured: bool
    forces_N: np.ndarray
    reaction_N: np.ndarray
    thumb_gap_m: float
    index_gap_m: float
    slip_count: int
    event: str | None
    thumb_active: bool = False
    shared_patch_gap_m: float = float("inf")
    pinch_strength: float = 0.0


class CompliantGrip:
    def __init__(self, grip_ids: np.ndarray, vertex_count: int, params: CompliantGripParameters):
        ids = np.asarray(grip_ids, dtype=np.int32)
        if ids.ndim != 1 or not len(ids) or ids.min() < 0 or ids.max() >= vertex_count:
            raise ValueError("grip requires reviewed in-range tab vertex IDs")
        self.ids = ids
        self.vertex_count = vertex_count
        self.params = params
        self.captured = False
        self.thumb_active = False
        self.previous_thumb_gap = float("inf")
        self.previous_shared_gap = float("inf")
        self.capture_separation = float("nan")
        self.active_ids = np.empty(0, dtype=np.int32)
        self.local_offsets = None
        self.previous_target = None
        self.slipped_out = False

    def release_for_slip(self) -> None:
        """Lose the finite-friction pinch after the strip reaches its length."""
        self.captured = False
        self.thumb_active = False
        self.local_offsets = None
        self.previous_target = None
        self.active_ids = np.empty(0, dtype=np.int32)
        self.slipped_out = True

    def step(self, vertices_m: np.ndarray, velocities_m_s: np.ndarray,
             thumb_vertices_m: np.ndarray, index_vertices_m: np.ndarray,
             palm_position_m: np.ndarray, palm_quaternion_xyzw: np.ndarray,
             dt: float, *, contact_points_m: np.ndarray | None = None) -> GripStep:
        vertices = np.asarray(vertices_m, dtype=np.float64)
        velocities = np.asarray(velocities_m_s, dtype=np.float64)
        thumb = np.asarray(thumb_vertices_m, dtype=np.float64)
        index = np.asarray(index_vertices_m, dtype=np.float64)
        palm = np.asarray(palm_position_m, dtype=np.float64)
        quaternion = np.asarray(palm_quaternion_xyzw, dtype=np.float64)
        tab = vertices[self.ids]
        contact_tab = (tab if contact_points_m is None else
                       np.asarray(contact_points_m, dtype=np.float64))
        if (vertices.shape != (self.vertex_count, 3) or velocities.shape != vertices.shape
                or thumb.ndim != 2 or thumb.shape[1] != 3 or index.ndim != 2 or index.shape[1] != 3
                or contact_tab.ndim != 2 or contact_tab.shape[1] != 3 or len(contact_tab) == 0
                or palm.shape != (3,) or quaternion.shape != (4,) or dt <= 0
                or not all(np.isfinite(a).all() for a in (
                    vertices, velocities, thumb, index, palm, quaternion, contact_tab))):
            raise ValueError("grip requires finite SI surface and hand pose")
        thumb_distances = cKDTree(thumb).query(contact_tab)[0]
        index_distances = cKDTree(index).query(contact_tab)[0]
        thumb_gap = float(thumb_distances.min())
        index_gap = float(index_distances.min())
        shared_gap = float(np.maximum(thumb_distances, index_distances).min())
        # Surface-to-surface distance avoids the centroid bias of a long pad.
        separation = float(cKDTree(thumb).query(index)[0].min())
        event = None
        if not self.slipped_out and not self.thumb_active and (thumb_gap <= self.params.grip_capture_gap_m
                                      and thumb_gap < self.previous_thumb_gap - 1e-7):
            self.thumb_active = True
            rotation = Rotation.from_quat(quaternion)
            nearest_gap, nearest_thumb = cKDTree(thumb).query(contact_tab)
            contact_vertex = int(np.argmin(nearest_gap))
            contact_position = contact_tab[contact_vertex]
            contact_shift = thumb[nearest_thumb[contact_vertex]]-contact_position
            patch = np.linalg.norm(tab-contact_position, axis=1) <= self.params.grip_patch_radius_m
            if not patch.any():
                patch[np.argmin(np.linalg.norm(tab-contact_position, axis=1))] = True
            self.active_ids = self.ids[patch]
            active_tab = vertices[self.active_ids]
            self.local_offsets = rotation.inv().apply(active_tab + contact_shift - palm)
            self.previous_target = active_tab.copy()
            event = "thumb_contact"
        if self.thumb_active and not self.captured and (
                shared_gap <= self.params.grip_capture_gap_m
                and shared_gap < self.previous_shared_gap - 1e-7):
            self.captured = True
            rotation = Rotation.from_quat(quaternion)
            contact_vertex = int(np.argmin(np.maximum(thumb_distances, index_distances)))
            contact_position = contact_tab[contact_vertex]
            patch = np.linalg.norm(tab-contact_position, axis=1) <= self.params.grip_patch_radius_m
            if not patch.any():
                patch[np.argmin(np.linalg.norm(tab-contact_position, axis=1))] = True
            self.active_ids = self.ids[patch]
            active_tab = vertices[self.active_ids]
            self.local_offsets = rotation.inv().apply(active_tab - palm)
            self.previous_target = active_tab.copy()
            self.capture_separation = separation
            event = "capture"
        elif self.thumb_active and (thumb_gap > self.params.grip_release_gap_m
                                    or (self.captured and index_gap >
                                        self.params.grip_release_gap_m)
                                    or (self.captured and shared_gap >
                                        self.params.grip_release_gap_m)
                                    or (self.captured and separation >
                                        self.capture_separation + self.params.grip_release_gap_m)):
            # A completed two-finger release is intentional. Later visual
            # proximity may collide, but must not create a new pad attachment.
            self.slipped_out = self.slipped_out or self.captured
            self.captured = False
            self.thumb_active = False
            self.local_offsets = None
            self.previous_target = None
            self.active_ids = np.empty(0, dtype=np.int32)
            event = "release"
        self.previous_shared_gap = shared_gap
        self.previous_thumb_gap = thumb_gap
        pinch_strength = float(self.thumb_active)
        if self.captured:
            # Pressure from an opening two-pad pinch fades before geometric
            # separation triggers release. This also fades the implicit pad
            # tangent, avoiding an instantaneous spring removal at release.
            opening_gap = max(shared_gap, separation-self.capture_separation)
            span = self.params.grip_release_gap_m-self.params.grip_capture_gap_m
            opening = np.clip((opening_gap-self.params.grip_capture_gap_m)/span, 0., 1.)
            pinch_strength = float(1.-opening*opening*(3.-2.*opening))
        forces = np.zeros_like(vertices)
        slips = 0
        if self.thumb_active:
            active_tab = vertices[self.active_ids]
            rotation = Rotation.from_quat(quaternion)
            target = rotation.apply(self.local_offsets) + palm
            target_velocity = (target - self.previous_target) / dt
            raw = (self.params.grip_stiffness_N_m * (target-active_tab)
                   + self.params.grip_damping_N_s_m * (target_velocity-velocities[self.active_ids]))
            # The pad line is the contact normal; clamp tangential and total
            # force independently so capture is compliant and can slip.
            if self.captured:
                thumb_contact = thumb[np.argmin(cKDTree(active_tab).query(thumb)[0])]
                index_contact = index[np.argmin(cKDTree(active_tab).query(index)[0])]
                line = index_contact - thumb_contact
                line /= max(np.linalg.norm(line), 1e-12)
                normal = np.einsum("ij,j->i", raw, line)[:, None] * line
                tangential = raw - normal
                tangent_cap = self.params.grip_friction * self.params.grip_force_cap_N / len(self.active_ids)
                tangent_norm = np.linalg.norm(tangential, axis=1)
                limited = np.minimum(1.0, tangent_cap / np.maximum(tangent_norm, 1e-12))
                slips = int(np.count_nonzero(limited < 1))
                per_vertex = normal + limited[:, None] * tangential
                total_cap = self.params.grip_force_cap_N / len(self.active_ids)
            else:
                per_vertex = raw
                total_cap = self.params.thumb_drag_force_cap_N / len(self.active_ids)
            force_norm = np.linalg.norm(per_vertex, axis=1)
            per_vertex *= np.minimum(1.0, total_cap/np.maximum(force_norm, 1e-12))[:, None]
            if self.captured:
                per_vertex *= pinch_strength
            forces[self.active_ids] = per_vertex
            self.previous_target = target.copy()
        return GripStep(self.captured, forces, -forces.sum(axis=0),
                        thumb_gap, index_gap, slips, event, self.thumb_active,
                        shared_gap, pinch_strength)
