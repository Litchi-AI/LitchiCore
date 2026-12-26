"""Panda action mapping adapted from ManiSkill; see NOTICE.md."""

import numpy as np
import torch
from gymnasium.spaces import Box

JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8)) + ("panda_finger_joint1", "panda_finger_joint2")
ARM_LOWER = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -.0175, -2.8973)
ARM_UPPER = (2.8973, 1.7628, 2.8973, -.0698, 2.8973, 3.7525, 2.8973)


def action_space(controller_id, num_envs=None):
    if controller_id == "pd_joint_delta_pos":
        low, high = [-1.] * 8, [1.] * 8
    elif controller_id == "pd_joint_pos":
        low, high = [*ARM_LOWER, -1.], [*ARM_UPPER, 1.]
    else:
        raise ValueError(f"Unsupported controller_id: {controller_id}")
    low, high = np.array(low, dtype=np.float32), np.array(high, dtype=np.float32)
    if num_envs is not None:
        low, high = np.tile(low, (num_envs, 1)), np.tile(high, (num_envs, 1))
    return Box(low, high, dtype=np.float32)


class PandaController:
    def __init__(self, controller_id, backend, handle):
        self.controller_id = controller_id
        self.backend, self.handle = backend, handle
        metadata = backend.metadata(handle)
        if set(metadata.dof_names) != set(JOINT_NAMES):
            raise ValueError(f"Panda requires nine named scalar joints, got {metadata.dof_names}")
        self.indices = torch.tensor([metadata.dof_names.index(name) for name in JOINT_NAMES],
                                    device=backend.device)
        space = action_space(controller_id)
        self.lower = torch.as_tensor(space.low, device=backend.device)
        self.upper = torch.as_tensor(space.high, device=backend.device)

    def apply(self, action):
        action = torch.as_tensor(action, device=self.backend.device, dtype=torch.float32)
        if action.shape != (self.backend.num_envs, 8) or not torch.isfinite(action).all():
            raise ValueError("Action must contain finite values with shape [num_envs,8]")
        action = action.clamp(self.lower, self.upper)
        arm = action[:, :7]
        if self.controller_id == "pd_joint_delta_pos":
            arm = self.backend.state(self.handle).dof_position[:, self.indices[:7]] + .1 * arm
        fingers = .025 * action[:, 7:] + .015
        target = torch.cat((arm, fingers, fingers), -1)
        self.backend.commands(self.handle)[:, self.indices] = target
