"""Pinned semantics and simulator-independent geometry for place_object_basket."""

from __future__ import annotations

from dataclasses import dataclass

import torch

ROBOTWIN_SOURCE_REVISION = "96c1feab536306b50c26af200044fcdf126e8904"
ROBOTWIN_SOURCE_FILE = "envs/place_object_basket.py"
ROBOTWIN_ASSET_REVISION = "785feb15aa4a4f532395ad2b1d2be5f28cb561ad"
OFFICIAL_EVAL_STEP_LIMIT = 700
OFFICIAL_PHYSICS_DT = 1.0 / 250.0

SOURCE_TARGET_ASSETS = frozenset({"081_playingcards", "057_toycar"})
BASKET_ASSET = "110_basket"
BASKET_MODEL_IDS = (0, 1)

TABLE_TOP_Z = 0.74
TARGET_X_RANGES = ((-0.25, -0.20), (0.20, 0.25))
TARGET_Y_RANGE = (-0.10, 0.10)
TARGET_YAW_RANGE = (-0.5235987755982988, 0.5235987755982988)
BASKET_X_BY_TARGET_ARM = (0.02, -0.02)
BASKET_Y_RANGE = (-0.08, -0.05)
BASKET_QUAT_XYZW = (0.5, 0.5, 0.5, 0.5)

TARGET_MASS_KG = 0.01
BASKET_MASS_KG = 0.5
CONTROLLED_FRICTION = 0.5
CONTROLLED_RESTITUTION = 0.0

TARGET_ARM_LEFT = 0
TARGET_ARM_RIGHT = 1


@dataclass(frozen=True)
class SuccessClauses:
    """The six clauses in pinned RoboTwin source order."""

    basket_lift: torch.Tensor
    target_lift: torch.Tensor
    basket_upright: torch.Tensor
    target_basket_distance: torch.Tensor
    target_off_table: torch.Tensor
    target_contacts_basket: torch.Tensor

    @property
    def all(self) -> torch.Tensor:
        return (
            self.basket_lift
            & self.target_lift
            & self.basket_upright
            & self.target_basket_distance
            & self.target_off_table
            & self.target_contacts_basket
        )

    def as_tensor(self) -> torch.Tensor:
        return torch.stack(
            (
                self.basket_lift,
                self.target_lift,
                self.basket_upright,
                self.target_basket_distance,
                self.target_off_table,
                self.target_contacts_basket,
            ),
            dim=-1,
        )


def quat_apply_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate batch-first vectors by Newton-native ``xyzw`` quaternions."""

    xyz, w = q[..., :3], q[..., 3:4]
    cross = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * cross + torch.cross(xyz, cross, dim=-1)


def yaw_quaternion(yaw: torch.Tensor) -> torch.Tensor:
    result = torch.zeros((*yaw.shape, 4), dtype=yaw.dtype, device=yaw.device)
    result[..., 2] = torch.sin(0.5 * yaw)
    result[..., 3] = torch.cos(0.5 * yaw)
    return result


def official_success_clauses(
    *,
    basket_pose: torch.Tensor,
    target_pose: torch.Tensor,
    basket_initial_z: torch.Tensor,
    target_initial_z: torch.Tensor,
    target_contacts_table: torch.Tensor,
    target_contacts_basket: torch.Tensor,
) -> SuccessClauses:
    """Evaluate the exact generalized upstream predicate without weakening it.

    Position distance is deliberately L1 because upstream spells it as
    ``sum(sqrt(delta**2))``. Contact arguments must come from the simulator's
    contact manifold, not a distance proxy.
    """

    if basket_pose.shape[-1] != 7 or target_pose.shape[-1] != 7:
        raise ValueError("basket_pose and target_pose must end in xyz+xyzw (7 values)")
    local_y = basket_pose.new_tensor((0.0, 1.0, 0.0)).expand_as(
        basket_pose[..., :3]
    )
    basket_axis = quat_apply_xyzw(basket_pose[..., 3:7], local_y)
    l1_distance = torch.sum(
        torch.abs(target_pose[..., :3] - basket_pose[..., :3]), dim=-1
    )
    return SuccessClauses(
        basket_lift=basket_pose[..., 2] - basket_initial_z > 0.02,
        target_lift=target_pose[..., 2] - target_initial_z > 0.02,
        basket_upright=basket_axis[..., 2] > 0.5,
        target_basket_distance=l1_distance < 0.15,
        target_off_table=~target_contacts_table.to(dtype=torch.bool),
        target_contacts_basket=target_contacts_basket.to(dtype=torch.bool),
    )


def official_success(**kwargs) -> torch.Tensor:
    return official_success_clauses(**kwargs).all


def arm_assignment_one_hot(target_arm: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.one_hot(target_arm.to(torch.long), num_classes=2).float()
