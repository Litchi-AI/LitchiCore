"""Task constants and pure geometry for RoboTwin ``adjust_bottle``.

The functions in this module are intentionally simulator independent.  They are
the small conformance surface shared by reset sampling, success evaluation, and
tests of the official RoboTwin behavior.
"""

from __future__ import annotations

import torch

ROBOTWIN_SOURCE_REVISION = "30954692d06ba7e89f7a6b76064f4062c488fa81"
ROBOTWIN_ASSET_REVISION = "c3c12827316b3db0e44a523a3c1c2c6d9d75d42e"
OFFICIAL_EVAL_STEP_LIMIT = 400
OFFICIAL_PHYSICS_DT = 1.0 / 250.0

MODEL_IDS = (13, 16)
MODEL_SCALE = 0.132
MODEL_FUNCTIONAL_LOCAL_Y = (0.9238575889494822, 0.9536239987553657)
FUNCTIONAL_LOCAL_OFFSETS = (
    (0.0, MODEL_FUNCTIONAL_LOCAL_Y[0] * MODEL_SCALE, 0.0),
    (0.0, MODEL_FUNCTIONAL_LOCAL_Y[1] * MODEL_SCALE, 0.0),
)

TABLE_TOP_Z = 0.74
BOTTLE_SPAWN_Z = 0.752
BOTTLE_X_RANGES = ((-0.12, -0.08), (0.08, 0.12))
BOTTLE_Y_RANGE = (-0.13, -0.08)
BOTTLE_YAW_RANGE = (-0.4, 0.4)
TARGET_FUNCTIONAL_POSITIONS = ((-0.25, -0.12, 0.95), (0.25, -0.12, 0.95))

LEFT_ARM = 0
RIGHT_ARM = 1


def quat_mul_xyzw(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of batch-first Newton-native ``xyzw`` quaternions."""

    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ),
        dim=-1,
    )


def quat_apply_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate batch-first vectors by batch-first ``xyzw`` quaternions."""

    xyz, w = q[..., :3], q[..., 3:4]
    cross = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * cross + torch.cross(xyz, cross, dim=-1)


def initial_bottle_quaternion(qpose_tag: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Reproduce RoboTwin's ``qpos * euler2quat(0, 0, yaw)`` convention."""

    tag = qpose_tag.to(dtype=torch.bool)
    base = torch.zeros((*tag.shape, 4), dtype=yaw.dtype, device=yaw.device)
    base[..., 2] = torch.where(tag, 0.7071067811865476, -0.7071067811865476)
    base[..., 3] = 0.7071067811865476
    half = 0.5 * yaw
    yaw_q = torch.zeros_like(base)
    yaw_q[..., 2] = torch.sin(half)
    yaw_q[..., 3] = torch.cos(half)
    return quat_mul_xyzw(base, yaw_q)


def functional_point(
    bottle_pos: torch.Tensor,
    bottle_quat_xyzw: torch.Tensor,
    model_choice: torch.Tensor,
) -> torch.Tensor:
    """Return RoboTwin functional point 0 in the world frame.

    ``model_choice`` uses compact indices 0/1 for official model ids 13/16.
    """

    offsets = bottle_pos.new_tensor(FUNCTIONAL_LOCAL_OFFSETS)
    local = offsets[model_choice.to(dtype=torch.long)]
    return bottle_pos + quat_apply_xyzw(bottle_quat_xyzw, local)


def official_success(functional_pos: torch.Tensor, qpose_tag: torch.Tensor) -> torch.Tensor:
    """Exact vectorized predicate from RoboTwin's ``check_success``."""

    tag = qpose_tag.to(dtype=torch.bool)
    side_ok = torch.where(tag, functional_pos[..., 0] > 0.15, functional_pos[..., 0] < -0.15)
    return side_ok & (functional_pos[..., 2] > 0.9)


def target_functional_position(qpose_tag: torch.Tensor) -> torch.Tensor:
    targets = torch.as_tensor(
        TARGET_FUNCTIONAL_POSITIONS,
        dtype=torch.float32,
        device=qpose_tag.device,
    )
    return targets[qpose_tag.to(dtype=torch.long)]
