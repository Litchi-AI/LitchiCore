"""State-only task semantics adapted from pinned ManiSkill (Apache-2.0).

See NOTICE.md for source paths and modifications. Physics, reset orchestration
and Gymnasium lifecycle belong to env.py; these functions only use Torch.
"""

import math

import torch

from .._poses import offset, relative

TASKS = {
    "StackCube": {"actors": ("cubeA", "cubeB"), "horizon": 50, "size": 48,
                  "extra": (("tcp_pose", 7), ("cubeA_pose", 7), ("cubeB_pose", 7),
                            ("tcp_to_cubeA_pos", 3), ("tcp_to_cubeB_pos", 3), ("cubeA_to_cubeB_pos", 3)),
                  "default_reward": "normalized_dense"},
    "PegInsertionSide": {"actors": ("peg", "box_with_hole"), "horizon": 100, "size": 43,
                         "extra": (("tcp_pose", 7), ("peg_pose", 7), ("peg_half_size", 3),
                                   ("box_hole_pose", 7), ("box_hole_radius", None)),
                         "default_reward": "normalized_dense"},
    "PlugCharger": {"actors": ("charger", "receptacle"), "horizon": 200, "size": 46,
                    "extra": (("tcp_pose", 7), ("charger_pose", 7), ("receptacle_pose", 7), ("goal_pose", 7)),
                    "default_reward": "none"},
}


def peg_poses(a, b, geometry):
    half_size, centers = geometry["half_size"], geometry["centers"]
    head_offset = torch.zeros_like(a[:, :3])
    head_offset[:, 0] = half_size[:, 0]
    hole_offset = torch.zeros_like(a[:, :3])
    hole_offset[:, 1:] = centers
    head = offset(a, head_offset)
    hole = offset(b, hole_offset)
    goal = offset(hole, -head_offset)
    return head, hole, goal


def observation_extra(task, tcp, a, b, geometry, goal):
    if task == "StackCube":
        return dict(tcp_pose=tcp, cubeA_pose=a, cubeB_pose=b,
                    tcp_to_cubeA_pos=a[:, :3] - tcp[:, :3],
                    tcp_to_cubeB_pos=b[:, :3] - tcp[:, :3],
                    cubeA_to_cubeB_pos=b[:, :3] - a[:, :3])
    if task == "PegInsertionSide":
        _, hole, _ = peg_poses(a, b, geometry)
        return dict(tcp_pose=tcp, peg_pose=a, peg_half_size=geometry["half_size"],
                    box_hole_pose=hole, box_hole_radius=geometry["radius"])
    return dict(tcp_pose=tcp, charger_pose=a, receptacle_pose=b, goal_pose=goal)


def evaluate(task, a, b, linear_velocity, angular_velocity, grasped, geometry, goal):
    if task == "StackCube":
        delta = a[:, :3] - b[:, :3]
        on = (torch.linalg.vector_norm(delta[:, :2], dim=-1) <= math.sqrt(2) * .02 + .005) & ((delta[:, 2] - .04).abs() <= .005)
        static = (torch.linalg.vector_norm(linear_velocity, dim=-1) <= .01) & (torch.linalg.vector_norm(angular_velocity, dim=-1) <= .5)
        return dict(is_cubeA_grasped=grasped, is_cubeA_on_cubeB=on,
                    is_cubeA_static=static, success=on & static & ~grasped)
    if task == "PegInsertionSide":
        head, hole, _ = peg_poses(a, b, geometry)
        position = relative(hole, head)[:, :3]
        radius = geometry["radius"]
        success = (position[:, 0] >= -.015) & (position[:, 1].abs() <= radius) & (position[:, 2].abs() <= radius)
        return dict(success=success, peg_head_pos_at_hole=position)
    delta = relative(goal, a)
    distance = torch.linalg.vector_norm(delta[:, :3], dim=-1)
    angle = 2 * torch.atan2(torch.linalg.vector_norm(delta[:, 4:], dim=-1), delta[:, 3].abs())
    return dict(obj_to_goal_dist=distance, obj_to_goal_angle=angle,
                success=(distance <= .005) & (angle <= .2))


def reward(task, mode, tcp, a, b, qpos, linear_velocity, angular_velocity, grasped, geometry, info):
    success = info["success"]
    if mode == "none":
        return torch.zeros_like(success, dtype=torch.float32)
    if mode == "sparse":
        return success.to(torch.float32)
    if task == "StackCube":
        reach = 2 * (1 - torch.tanh(5 * torch.linalg.vector_norm(tcp[:, :3] - a[:, :3], dim=-1)))
        goal = b[:, :3] + b.new_tensor([0, 0, .04])
        place = 1 - torch.tanh(5 * torch.linalg.vector_norm(goal - a[:, :3], dim=-1))
        result = torch.where(grasped, 4 + place, reach)
        ungrasp = torch.where(grasped, qpos[:, -2:].sum(-1) / .08, 1.)
        static = 1 - torch.tanh(10 * torch.linalg.vector_norm(linear_velocity, dim=-1) + torch.linalg.vector_norm(angular_velocity, dim=-1))
        result = torch.where(info["is_cubeA_on_cubeB"], 6 + (ungrasp + static) / 2, result)
        result = torch.where(success, 8., result)
        return result / 8 if mode == "normalized_dense" else result
    head, hole, goal = peg_poses(a, b, geometry)
    tail = offset(a, (-.06, 0, 0))
    reach = 1 - torch.tanh(4 * torch.linalg.vector_norm(tcp[:, :3] - tail[:, :3], dim=-1))
    head_dist = torch.linalg.vector_norm(relative(goal, head)[:, 1:3], dim=-1)
    peg_dist = torch.linalg.vector_norm(relative(goal, a)[:, 1:3], dim=-1)
    pre = 3 * (1 - torch.tanh(.5 * (head_dist + peg_dist) + 4.5 * torch.maximum(head_dist, peg_dist)))
    inserted = (head_dist < .01) & (peg_dist < .01)
    insertion = 5 * (1 - torch.tanh(5 * torch.linalg.vector_norm(relative(hole, head)[:, :3], dim=-1)))
    result = reach + grasped + pre * grasped + insertion * (grasped & inserted)
    result = torch.where(success, 10., result)
    return result / 10 if mode == "normalized_dense" else result
