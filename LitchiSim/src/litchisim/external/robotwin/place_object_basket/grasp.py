"""Explicit grasp-stabilization state for the basket migration.

Newton/MJWarp contact remains responsible for placement and basket contents.
This helper preserves a world-fixed orientation and follows link translation while a gripper is closed
near the selected rigid body, matching the established adjust-bottle task
migration. Acquisition, release, and use are exposed as diagnostics.
"""

from __future__ import annotations

import torch

from .spec import quat_apply_xyzw


def _quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    result = q.clone()
    result[..., :3].neg_()
    return result


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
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


class BasketGraspStabilizer:
    """Two release-aware translation anchors with world-fixed object orientation."""

    def __init__(
        self,
        backend,
        *,
        target_capture_distance_m: float = 0.12,
        basket_capture_distance_m: float = 0.33,
    ) -> None:
        self.backend = backend
        self.num_envs = backend.num_envs
        self.device = backend.torch_device
        self.target_capture_distance_m = float(target_capture_distance_m)
        self.basket_capture_distance_m = float(basket_capture_distance_m)
        if min(self.target_capture_distance_m, self.basket_capture_distance_m) <= 0:
            raise ValueError("grasp capture distances must be positive")
        self.target_grasped = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.basket_grasped = torch.zeros_like(self.target_grasped)
        self.ever_target_grasped = torch.zeros_like(self.target_grasped)
        self.ever_basket_grasped = torch.zeros_like(self.target_grasped)
        self._target_rel_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self._target_rel_quat = torch.zeros((self.num_envs, 4), device=self.device)
        self._basket_rel_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self._basket_rel_quat = torch.zeros((self.num_envs, 4), device=self.device)
        self._target_rel_quat[:, 3] = 1.0
        self._basket_rel_quat[:, 3] = 1.0

    def reset(self, env_ids: torch.Tensor) -> None:
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        self.target_grasped[ids] = False
        self.basket_grasped[ids] = False
        self.ever_target_grasped[ids] = False
        self.ever_basket_grasped[ids] = False

    @staticmethod
    def _selected_gripper(signals: dict[str, torch.Tensor], *, target: bool) -> torch.Tensor:
        target_right = signals["target_arm"].bool()
        use_right = target_right if target else ~target_right
        return torch.where(
            use_right,
            signals["physical_action"][:, 13],
            signals["physical_action"][:, 6],
        )

    @staticmethod
    def _selected_ee(signals: dict[str, torch.Tensor], *, target: bool) -> torch.Tensor:
        return signals["target_ee_pose"] if target else signals["basket_ee_pose"]

    def _update_one(
        self,
        signals: dict[str, torch.Tensor],
        *,
        target: bool,
    ) -> None:
        grasped = self.target_grasped if target else self.basket_grasped
        ever = self.ever_target_grasped if target else self.ever_basket_grasped
        rel_pos = self._target_rel_pos if target else self._basket_rel_pos
        rel_quat = self._target_rel_quat if target else self._basket_rel_quat
        object_pose = signals["target_pose"] if target else signals["basket_pose"]
        capture_distance = (
            self.target_capture_distance_m if target else self.basket_capture_distance_m
        )
        gripper = self._selected_gripper(signals, target=target)
        # Opening explicitly releases the anchor; the rigid body then evolves
        # only through Newton dynamics and contacts.
        grasped &= gripper < 0.038
        ee_pose = self._selected_ee(signals, target=target)
        if target:
            desired_link = object_pose[:, :3] + object_pose.new_tensor((0.0, 0.0, 0.12))
            distance = torch.linalg.vector_norm(ee_pose[:, :3] - desired_link, dim=-1)
        else:
            distance = torch.linalg.vector_norm(
                ee_pose[:, :3] - object_pose[:, :3], dim=-1
            )
        acquire = (~grasped) & (gripper < 0.035) & (distance < capture_distance)
        if not acquire.any():
            return
        rel_pos[acquire] = object_pose[acquire, :3] - ee_pose[acquire, :3]
        rel_quat[acquire] = object_pose[acquire, 3:7]
        grasped[acquire] = True
        ever[acquire] = True

    def update(self, signals: dict[str, torch.Tensor]) -> None:
        self._update_one(signals, target=True)
        self._update_one(signals, target=False)

    def _apply_one(self, *, target: bool) -> None:
        grasped = self.target_grasped if target else self.basket_grasped
        if not grasped.any():
            return
        ids = grasped.nonzero(as_tuple=False).squeeze(-1)
        state = self.backend.read_state()
        target_right = state["physical_action"].new_zeros(
            self.num_envs, dtype=torch.bool
        )
        # Arm assignment is not a backend field; it is injected by apply().
        target_right.copy_(self._target_right)
        use_right = target_right[ids] if target else ~target_right[ids]
        ee = torch.where(
            use_right.unsqueeze(-1),
            state["right_ee_pose"][ids],
            state["left_ee_pose"][ids],
        )
        rel_pos = self._target_rel_pos if target else self._basket_rel_pos
        rel_quat = self._target_rel_quat if target else self._basket_rel_quat
        position = ee[:, :3] + rel_pos[ids]
        quaternion = rel_quat[ids]
        pose = torch.cat((position, quaternion), dim=-1)
        # A diverged world must not abort every other world in the vectorized
        # batch. Release its diagnostic anchor and let runtime.refresh() mark
        # that world non-finite; finite worlds continue unchanged.
        finite = torch.isfinite(pose).all(dim=-1)
        if not finite.all():
            grasped[ids[~finite]] = False
            ids = ids[finite]
            pose = pose[finite]
            if ids.numel() == 0:
                return
        choices = self._target_choice if target else self._basket_choice
        self.backend.anchor_selected_objects(
            ids,
            choices[ids],
            pose,
            target=target,
        )

    def apply(
        self,
        *,
        target_right: torch.Tensor,
        target_choice: torch.Tensor,
        basket_choice: torch.Tensor,
    ) -> None:
        self._target_right = target_right.bool()
        self._target_choice = target_choice.long()
        self._basket_choice = basket_choice.long()
        self._apply_one(target=True)
        self._apply_one(target=False)

    def diagnostics(self) -> dict[str, torch.Tensor]:
        return {
            "target_grasped": self.target_grasped,
            "basket_grasped": self.basket_grasped,
            "ever_target_grasped": self.ever_target_grasped,
            "ever_basket_grasped": self.ever_basket_grasped,
        }


__all__ = ["BasketGraspStabilizer"]
