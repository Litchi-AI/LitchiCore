"""RoboTwin primitive tasks adapted from the pinned MIT source; see NOTICE.md.

Sampling describes the source pre-settling scene. The source's 2,500-step
stability filtering and expert motion planning are not part of this MDP.
"""

import math

import numpy as np
import torch

from .._poses import offset

TASKS = {
    "StackBlocksTwo": {"source": "stack_blocks_two", "actors": ("block1", "block2"), "horizon": 800},
    "HandoverBlock": {"source": "handover_block", "actors": ("box", "target_box"), "horizon": 800},
    "BlocksRankingRGB": {"source": "blocks_ranking_rgb", "actors": ("block1", "block2", "block3"), "horizon": 1200},
}


def _pose(rng, xlim, ylim, z, yaw_limit, *, proportional_y=False, base_yaw=0.):
    x, y = rng.uniform(*xlim), rng.uniform(*ylim)
    if proportional_y and abs(x) < .15 and y > 0:
        y = rng.uniform(ylim[0], 0.)
    angle = base_yaw + rng.uniform(-yaw_limit, yaw_limit)
    return np.array([x, y, z, math.cos(angle / 2), 0., 0., math.sin(angle / 2)], dtype=np.float32)


def _ranked(poses, x_tolerance):
    a, b, c = poses
    return (np.all(np.abs(a[:2] - b[:2]) < [x_tolerance, .03])
            and np.all(np.abs(b[:2] - c[:2]) < [x_tolerance, .03]) and a[0] < b[0] < c[0])


def sample(task, rng):
    """One world's poses, half sizes and colors.

    Bounds and rejection conditions follow the source. A finite 10,000-trial
    budget replaces unbounded rejection and raises on exhaustion.
    """
    if task == "HandoverBlock":
        poses = np.stack((
            _pose(rng, (-.25, -.05), (0., .25), .842, .2, base_yaw=2 * math.atan2(.195, .981)),
            _pose(rng, (.1, .25), (.15, .2), .741, 0.),
        ))
        return dict(poses=poses, half_sizes=np.array([[.03, .03, .1], [.05, .05, .005]], dtype=np.float32),
                    colors=np.array([[1., 0., 0.], [0., 0., 1.]], dtype=np.float32))
    count = len(TASKS[task]["actors"])
    clearance = .0225 if task == "StackBlocksTwo" else .01
    for _ in range(10_000):
        poses = []
        for index in range(count):
            for _ in range(10_000):
                pose = _pose(rng, (-.28, .28), (-.08, .05), .766 if task == "StackBlocksTwo" else .765,
                             .75, proportional_y=True)
                if abs(pose[0]) < .05 or np.square(pose[:2] - [0., -.1]).sum() < clearance:
                    continue
                if any(np.square(pose[:2] - other[:2]).sum() < .01 for other in poses):
                    continue
                poses.append(pose)
                break
            else:
                raise RuntimeError("RoboTwin block placement exhausted its rejection budget")
        if count == 2 or not _ranked(poses, .12):
            break
    else:
        raise RuntimeError("RoboTwin non-solved ranking placement exhausted its rejection budget")
    size = .025 if task == "StackBlocksTwo" else rng.uniform(.015, .025)
    return dict(poses=np.stack(poses), half_sizes=np.full((count, 3), size, dtype=np.float32),
                colors=np.eye(3, dtype=np.float32)[:count])


def evaluate(task, poses, gripper_command, half_sizes):
    """Source strict success predicates, including commanded gripper openness.

    Handover success checks placement and right-hand release only; it does not
    prove that an inter-arm transfer took place. Ranking checks XY order only;
    stacking does not require a particular XY location or static velocity.
    """
    opened = gripper_command > .8
    if task == "StackBlocksTwo":
        delta = poses[:, 1, :3] - poses[:, 0, :3] - poses.new_tensor([0., 0., .05])
        aligned = (delta.abs() < poses.new_tensor([.025, .025, .012])).all(-1)
        return dict(stack_aligned=aligned, grippers_open=opened.all(-1), success=aligned & opened.all(-1))
    if task == "HandoverBlock":
        bottom = torch.zeros_like(poses[:, 0, :3])
        bottom[:, 2] = -half_sizes[:, 0, 2]
        top = torch.zeros_like(bottom)
        top[:, 2] = half_sizes[:, 1, 2]
        delta = offset(poses[:, 0], bottom)[:, :3] - offset(poses[:, 1], top)[:, :3]
        placed = (delta[:, :2].abs() < .03).all(-1) & (delta[:, 2].abs() < .01)
        return dict(block_to_target=delta, right_gripper_open=opened[:, 1], success=placed & opened[:, 1])
    a, b, c = poses[:, 0, :2], poses[:, 1, :2], poses[:, 2, :2]
    tolerance = poses.new_tensor([.13, .03])
    ranked = ((a - b).abs() < tolerance).all(-1) & ((b - c).abs() < tolerance).all(-1)
    ranked &= (a[:, 0] < b[:, 0]) & (b[:, 0] < c[:, 0])
    return dict(blocks_ranked=ranked, grippers_open=opened.all(-1), success=ranked & opened.all(-1))
