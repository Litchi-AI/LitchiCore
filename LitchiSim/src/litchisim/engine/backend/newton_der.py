"""Thin wrapper around Newton's `ModelBuilder` + `SolverVBD` that fits the
shared ``PhysicsSolver`` protocol.

Newton's cable model: each rope is a chain of small capsule rigid bodies
connected by internal joints. VBD solves the whole system as articulated
rigids. We keep `rope_offsets` so callers can slice `state.body_q` per-rope
for rendering/recording.

This module is deliberately self-contained — does not import any other
litchisim engine code, so it can be lifted out as a standalone solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import warp as wp


@dataclass
class CableSpec:
    """A single rope's geometry and material."""

    length: float = 0.5
    radius: float = 0.012
    n_segments: int = 50
    bend_stiffness: float = 1.0e1
    bend_damping: float = 5.0e-1
    stretch_stiffness: float = 1.0e6
    stretch_damping: float = 1.0e-4
    density: float = 400.0
    start: tuple[float, float, float] = (0.0, 0.0, 1.0)
    direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    waviness: float = 0.0  # 0..1 — fractional sinusoidal amplitude
    label: str = "cable"


@dataclass(frozen=True)
class CableAttachmentSpec:
    """Kinematic body fixed to the first segment of one cable."""

    rope_index: int
    half_size: float = 0.02
    label: str = "cable_attachment"


class NewtonCableSolver:
    """Wraps Newton's VBD solver for a multi-cable scene.

    Parameters
    ----------
    cables : list[CableSpec]
        One spec per rope. Use `pile_layout(...)` for cable_pile-style stacks.
    dt : float
        Public outer-step size in seconds.
    substeps : int
        How many inner VBD solves one public `step()` runs.
    iterations : int
        VBD iterations per inner step. 5 is the cable_pile default and works
        well; higher = stiffer but slower convergence.
    friction : float
        Coulomb friction coefficient on contact shapes.
    contact_stiffness, contact_damping : floats
        ke / kd for shape-shape contact (passed via builder.default_shape_cfg).
    add_ground : bool
        Whether to spawn an infinite ground plane at z=0.
    """

    def __init__(
        self,
        cables: list[CableSpec],
        *,
        dt: float = 1.0 / 60.0,
        substeps: int = 10,
        iterations: int = 5,
        friction: float = 5.0,
        contact_stiffness: float = 1.0e6,
        contact_damping: float = 1.0e-1,
        add_ground: bool = True,
        attachment: CableAttachmentSpec | None = None,
        device: str | None = None,
        contact_gap: float = 0.001,
        body_contact_capacity: int = 128,
    ):
        # Lazy import: defer Newton until __init__ actually runs so module
        # import stays cheap when another solver family is being used.
        import newton

        # Convention: `dt` in the config is the OUTER frame dt (e.g. 1/60 s);
        # the solver runs `substeps` inner VBD steps per frame, each at
        # `dt / substeps`. This matches Newton's example_cable_pile setup
        # (frame_dt = 1/60, sub_dt = frame_dt / 10).
        self.dt = float(dt)
        self.substeps = int(substeps)
        self._sub_dt = float(dt) / int(substeps)

        builder = newton.ModelBuilder()
        builder.default_shape_cfg.ke = float(contact_stiffness)
        builder.default_shape_cfg.kd = float(contact_damping)
        builder.default_shape_cfg.mu = float(friction)
        builder.rigid_gap = float(contact_gap)

        if add_ground:
            builder.add_ground_plane()

        cable_cfg = newton.ModelBuilder.ShapeConfig(
            density=cables[0].density,
            ke=float(contact_stiffness),
            kd=float(contact_damping),
            kf=builder.default_shape_cfg.kf,
            ka=builder.default_shape_cfg.ka,
            mu=float(friction),
            restitution=builder.default_shape_cfg.restitution,
        )

        # Per-cable body index ranges (so callers can slice body_q per rope).
        body_offsets: list[int] = [0]
        rope_bodies: list[list[int]] = []
        segment_lengths: list[np.ndarray] = []
        first_endpoints: list[wp.vec3] = []

        for spec in cables:
            start = np.asarray(spec.start, dtype=np.float64)
            direction = np.asarray(spec.direction, dtype=np.float64)
            norm = float(np.linalg.norm(direction))
            if norm <= 0.0:
                raise ValueError(f"cable {spec.label!r} direction must be nonzero")
            unit_dir = direction / norm
            step_len = float(spec.length) / int(spec.n_segments)
            pts = [
                wp.vec3(*(start + (step_len * i) * unit_dir))
                for i in range(int(spec.n_segments) + 1)
            ]

            if spec.waviness > 0.0:
                # In-plane sinusoidal wobble so cables in a grid don't start
                # exactly intersecting. Stay in the horizontal plane (avoid the
                # vertical axis) — sticking the wobble in z would push some
                # bodies below the ground plane on the first frame and the VBD
                # contact penalty would launch the cable to infinity.
                if abs(unit_dir[0]) > abs(unit_dir[1]):
                    ortho = np.array([0.0, 1.0, 0.0])  # cable along ±x → wobble in y
                else:
                    ortho = np.array([1.0, 0.0, 0.0])  # cable along ±y → wobble in x
                amp = (
                    spec.waviness * spec.length * 0.05
                )  # 5 % of length per unit waviness
                cycles = 2.0
                for i in range(len(pts)):
                    s = i / spec.n_segments
                    pts[i] = pts[i] + wp.vec3(
                        *(ortho * amp * math.sin(2.0 * math.pi * cycles * s))
                    )

            rod = newton.Rod(points=pts, radius=float(spec.radius))
            rod_bodies, _rod_joints = builder.add_rod(
                rod=rod,
                cfg=cable_cfg,
                bend_stiffness=float(spec.bend_stiffness),
                bend_damping=float(spec.bend_damping),
                stretch_stiffness=float(spec.stretch_stiffness),
                stretch_damping=float(spec.stretch_damping),
                label=spec.label,
            )
            rope_bodies.append(list(rod_bodies))
            segment_lengths.append(
                np.asarray(
                    [float(wp.length(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)],
                    dtype=np.float32,
                )
            )
            first_endpoints.append(pts[0])
            body_offsets.append(body_offsets[-1] + len(rod_bodies))

        # Optional generic kinematic attachment welded to a cable endpoint.
        self._attachment_body: int | None = None
        if attachment is not None:
            if not (0 <= attachment.rope_index < len(cables)):
                raise ValueError(
                    f"attachment rope_index {attachment.rope_index} out of range"
                )
            target_first_body = rope_bodies[attachment.rope_index][0]
            # Spawn at the target cable's first endpoint with the first
            # segment's orientation; Newton 1.9 centers rod body frames at each
            # segment midpoint, so offset child_xform by -L/2 along local +Z.
            first_frame = builder.body_q[target_first_body]
            first_half_len = 0.5 * float(segment_lengths[attachment.rope_index][0])
            target_frame = wp.transform(
                first_endpoints[attachment.rope_index],
                wp.transform_get_rotation(first_frame),
            )
            self._attachment_body = builder.add_body(
                xform=target_frame,
                is_kinematic=True,
                label=attachment.label,
            )
            builder.add_shape_box(
                body=self._attachment_body,
                hx=attachment.half_size,
                hy=attachment.half_size,
                hz=attachment.half_size,
            )
            builder.add_joint_fixed(
                parent=self._attachment_body,
                child=target_first_body,
                child_xform=wp.transform(
                    wp.vec3(0.0, 0.0, -first_half_len), wp.quat_identity()
                ),
                label="cable_attachment_joint",
            )
            self._attachment_rope_index = int(attachment.rope_index)
        else:
            self._attachment_rope_index = None

        builder.color()
        self.model = builder.finalize(device=device)

        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=int(iterations),
            friction_epsilon=0.1,
            rigid_body_contact_buffer_size=int(body_contact_capacity),
        )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        # Newton 1.5 deprecates Model.contacts()/collide(); keep an explicit
        # collision pipeline and refill its persistent buffer each substep.
        self._collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self._collision_pipeline.contacts()

        self._n_ropes = len(cables)
        self._rope_bodies = rope_bodies
        self._body_offsets = np.asarray(body_offsets, dtype=np.int32)
        self._cables = cables
        self._segment_lengths = segment_lengths
        self._last_segment_lengths = np.asarray(
            [float(lens[-1]) for lens in segment_lengths], dtype=np.float32
        )

        # Capture stable references for fast per-frame access.
        self._device = self.model.device

    # ---------------- PhysicsSolver protocol ----------------

    def step(self) -> None:
        """Advance by one ``dt`` (= ``substeps`` × inner VBD steps).

        Each inner step: clear forces → run collision detection (refills the
        contacts buffer) → VBD solve → swap state buffers. Skipping the
        collide() call leaves contacts empty and bodies free-fall through the
        ground, even if shapes have valid contact configs.
        """
        for _ in range(self.substeps):
            self.state_0.clear_forces()
            self._collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0, self.state_1, self.control, self.contacts, self._sub_dt
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

    def substep(self) -> None:
        """Compatibility alias for :meth:`step`; prefer ``step``."""
        self.step()

    # ---------------- accessors ----------------

    @property
    def n_ropes(self) -> int:
        return self._n_ropes

    @property
    def n_segments(self) -> int:
        """Assumes all ropes have the same n_segments (cable_pile-style)."""
        return self._cables[0].n_segments

    def rope_body_positions(self) -> np.ndarray:
        """Per-rope segment-center positions, shape (n_ropes, n_segments, 3).

        Pulls from `state_0.body_q` (a wp.transform = (px, py, pz, qx, qy, qz, qw))
        and slices via `_body_offsets`.
        """
        # body_q is a wp.array of wp.transform (7 floats: pos + xyzw quat).
        # Slice each rope's contiguous body block and grab just the positions.
        body_q = self.state_0.body_q.numpy()
        positions = np.empty(
            (self._n_ropes, self._cables[0].n_segments, 3), dtype=np.float32
        )
        for i in range(self._n_ropes):
            lo, hi = int(self._body_offsets[i]), int(self._body_offsets[i + 1])
            positions[i] = np.asarray(body_q[lo:hi], dtype=np.float32)[:, :3]
        return positions

    def cable_radius(self, rope_idx: int) -> float:
        return float(self._cables[rope_idx].radius)

    def rope_points(self) -> np.ndarray:
        """Cable vertices including the physical tip of the final capsule.

        Newton 1.9 rod body origins are centered at segment midpoints with
        local +Z aligned along each segment tangent.
        """
        poses = self.state_0.body_q.numpy()
        points = np.empty((self.n_ropes, self.n_segments + 1, 3), dtype=np.float32)
        for i, bodies in enumerate(self._rope_bodies):
            rows = poses[bodies]
            x, y, z, w = rows[:, 3], rows[:, 4], rows[:, 5], rows[:, 6]
            axes = np.stack(
                (
                    2.0 * (x * z + w * y),
                    2.0 * (y * z - w * x),
                    1.0 - 2.0 * (x * x + y * y),
                ),
                axis=-1,
            )
            half_lengths = 0.5 * self._segment_lengths[i][:, None]
            points[i, :-1] = rows[:, :3] - half_lengths * axes
            points[i, -1] = rows[-1, :3] + half_lengths[-1] * axes[-1]
        return points

    @property
    def has_attachment(self) -> bool:
        return self._attachment_body is not None

    @property
    def attachment_rope_index(self) -> int | None:
        return self._attachment_rope_index

    def _require_attachment(self) -> int:
        if self._attachment_body is None:
            raise RuntimeError("no cable attachment configured")
        return self._attachment_body

    def attachment_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the attachment pose in native ``xyzw`` order."""
        idx = self._require_attachment()
        body_q = self.state_0.body_q.numpy()
        row = np.asarray(body_q[idx], dtype=np.float32)
        return row[:3].copy(), row[3:7].copy()

    def set_attachment_pose(self, pos: np.ndarray, quat_xyzw: np.ndarray) -> None:
        """Drive the kinematic attachment with an ``xyzw`` pose."""
        idx = self._require_attachment()
        x, y, z, w = np.asarray(quat_xyzw, dtype=np.float32).reshape(4)
        body_q = self.state_0.body_q.numpy()
        body_q[idx] = wp.transform(
            wp.vec3(float(pos[0]), float(pos[1]), float(pos[2])),
            wp.quat(float(x), float(y), float(z), float(w)),
        )
        self.state_0.body_q = wp.array(body_q, dtype=wp.transform, device=self._device)


__all__ = ["CableAttachmentSpec", "CableSpec", "NewtonCableSolver"]
