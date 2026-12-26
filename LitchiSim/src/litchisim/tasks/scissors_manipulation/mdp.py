"""MDP terms for the Scissors manipulation motion-tracking task.

Reward structure and constants follow regrind's ``DexterousEnvCfg`` exactly
(exp-shaped tracking errors over the object keypoint clouds).
"""

from __future__ import annotations

import torch

from .physics import HAND_NUM_JOINTS
from .motion import quat_error_magnitude, quat_rotvec_to_quat, _quat_mul, _quat_conjugate


def _sig(env, name: str) -> torch.Tensor:
    return env.runtime.signal(name)


# ---------------------------------------------------------------------- actions
def relative_finger_position(env, action: torch.Tensor) -> None:
    """Residual joint-position targets around the demo's finger trajectory.

    Regrind adds the per-env randomized default-joint offset to the actuation target
    as well (simulating encoder offset), not only to the observation."""
    target = _sig(env, "target_finger_pos") + action + env.runtime.default_finger_pos
    env.runtime.set_joint_targets(target)


def se3_impedance_base(
    env,
    action: torch.Tensor,
    kp_pos: float = 300.0,
    kd_pos: float = 30.0,
    kp_rot: float = 3.0,
    kd_rot: float = 0.3,
) -> None:
    """Pose setpoint (demo target + action delta) for the backend's per-substep SE(3)
    impedance controller.

    action[:, 0:3] is a position delta, action[:, 3:6] an axis-angle delta (already
    scaled by ActionTermCfg.scale).
    """
    target_pos = _sig(env, "target_hand_pos") + action[:, 0:3]
    delta_quat = quat_rotvec_to_quat(action[:, 3:6])
    target_quat = _quat_mul(delta_quat, _sig(env, "target_hand_quat"))
    env.runtime.set_base_pose_target(target_pos, target_quat, (kp_pos, kd_pos, kp_rot, kd_rot))


# ------------------------------------------------------------------ observations
# Regrind's observation set: current state (optionally delayed + uniformly noised),
# last action, demo phase, and the delta-action controllers' base values. Quaternion
# orientations are exposed as rot6d (first two rotation-matrix columns).
def _rot6d(quat: torch.Tensor) -> torch.Tensor:
    x, y, z, w = quat.unbind(-1)
    # Rotation-matrix columns 0 and 1 (Newton-native xyzw convention).
    c0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], dim=-1)
    c1 = torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], dim=-1)
    return torch.cat([c0, c1], dim=-1)


def _maybe_delayed(env, key: str, delayed: bool) -> torch.Tensor:
    return env.runtime.delayed_signal(key) if delayed else _sig(env, key)


def _quat_noise(quat: torch.Tensor, mag: float) -> torch.Tensor:
    axis = torch.randn_like(quat[..., 0:3])
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    angle = (torch.rand(quat.shape[0], 1, device=quat.device) * 2 - 1) * mag
    half = 0.5 * angle
    dq = torch.cat([axis * torch.sin(half), torch.cos(half)], dim=-1)
    out = _quat_mul(dq, quat)
    return out / out.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def _unoise(x: torch.Tensor, mag: float) -> torch.Tensor:
    return x + (torch.rand_like(x) * 2 - 1) * mag


def object_pos_obs(env, delayed: bool = False, noise: bool = False) -> torch.Tensor:
    data = env.runtime.delayed_signal("object_pos") if delayed else _sig(env, "object_pos")
    if noise:
        data = _unoise(data, 0.002)
    return data


def object_ori_obs(env, delayed: bool = False, noise: bool = False) -> torch.Tensor:
    quat = env.runtime.delayed_signal("object_quat") if delayed else _sig(env, "object_quat")
    if noise:
        quat = _quat_noise(quat, 0.02)
    return _rot6d(quat)


def object_joint_obs(env, delayed: bool = False, noise: bool = False) -> torch.Tensor:
    data = env.runtime.delayed_signal("object_joint") if delayed else _sig(env, "object_joint")
    if noise:
        data = _unoise(data, 0.02)
    return data


def hand_wrist_pos_obs(env, delayed: bool = False, noise: bool = False) -> torch.Tensor:
    data = env.runtime.delayed_signal("hand_pos") if delayed else _sig(env, "hand_pos")
    if noise:
        data = _unoise(data, 0.002)
    return data


def hand_wrist_rot6d_obs(env, delayed: bool = False, noise: bool = False) -> torch.Tensor:
    quat = env.runtime.delayed_signal("hand_quat") if delayed else _sig(env, "hand_quat")
    if noise:
        quat = _quat_noise(quat, 0.02)
    return _rot6d(quat)


def hand_joint_pos_obs(
    env, delayed: bool = False, noise: bool = False, relative_to_default: bool = False
) -> torch.Tensor:
    data = env.runtime.delayed_signal("finger_pos") if delayed else _sig(env, "finger_pos")
    if relative_to_default:
        data = data - env.runtime.default_finger_pos
    if noise:
        data = _unoise(data, 0.02)
    return data


def demo_phase(env) -> torch.Tensor:
    return _sig(env, "demo_phase")


def action_base_wrist_pos_and_rot6d(env) -> torch.Tensor:
    # The SE(3) action base is the motion target (base_action_source="motion_target").
    return torch.cat(
        [_sig(env, "target_hand_pos"), _rot6d(_sig(env, "target_hand_quat"))], dim=-1
    )


def action_base_hand_joint_pos(env) -> torch.Tensor:
    return _sig(env, "target_finger_pos")


def hand_joint_vel(env) -> torch.Tensor:
    return _sig(env, "finger_vel")


def fingertip_positions(env) -> torch.Tensor:
    return _sig(env, "fingertip_pos").reshape(env.num_envs, -1)


def last_action(env) -> torch.Tensor:
    return env.action_manager.action


# ---------------------------------------------------------------------- rewards
def _exp(err: torch.Tensor, std: float) -> torch.Tensor:
    return torch.exp(-err / std)


def object_keypoints_pos_error_exp(env, std: float = 0.02) -> torch.Tensor:
    """Mean L2 error over the articulated object's keypoint clouds — regrind's primary
    tracking reward (captures position, rotation and articulation in one term)."""
    err = torch.norm(
        _sig(env, "current_object_keypoints") - _sig(env, "target_object_keypoints"), dim=-1
    ).mean(-1)
    return _exp(err, std)





def object_lin_vel_error_exp(env, std: float = 1.0) -> torch.Tensor:
    # Regrind: exp(-sum(dv^2) / std^2).
    err = torch.sum(torch.square(_sig(env, "object_lin_vel") - _sig(env, "target_object_lin_vel")), dim=-1)
    return torch.exp(-err / std**2)


def object_ang_vel_error_exp(env, std: float = 3.14) -> torch.Tensor:
    err = torch.sum(torch.square(_sig(env, "object_ang_vel") - _sig(env, "target_object_ang_vel")), dim=-1)
    return torch.exp(-err / std**2)


def hand_wrist_pos_error_exp(env, std: float = 0.02) -> torch.Tensor:
    err = torch.norm(_sig(env, "hand_pos") - _sig(env, "target_hand_pos"), dim=-1)
    return _exp(err, std)


def hand_wrist_rot_error_exp(env, std: float = 0.2) -> torch.Tensor:
    err = quat_error_magnitude(_sig(env, "hand_quat"), _sig(env, "target_hand_quat"))
    return _exp(err, std)


def action_rate_l2_exp(env, std: float = 0.5) -> torch.Tensor:
    # Regrind: exp(-mean(da^2) / std^2).
    rate = torch.square(env.action_manager.action - env.action_manager.prev_action).mean(dim=-1)
    return torch.exp(-rate / std**2)


def action_out_of_bounds_exp(env, std: float = 1.0) -> torch.Tensor:
    # Regrind: penalize raw-action mass outside [-1, 1] (raw actions are clipped
    # before use, so this is the only pressure keeping outputs in range).
    a = env.action_manager.action
    out = (-(a + 1.0).clip(max=0.0) + (a - 1.0).clip(min=0.0)).sum(dim=-1)
    return torch.exp(-out / std)



def early_termination_penalty(env) -> torch.Tensor:
    # Regrind: penalize terminated episodes EXCEPT demo completion (demo_end is a
    # non-bootstrapped termination, so it must be excluded explicitly here).
    tm = env.termination_manager
    return (tm.terminated & ~tm.term_dones["demo_end"]).float()


# ------------------------------------------------------------------ terminations
def time_out(env) -> torch.Tensor:
    return env.episode_length_buf >= env.max_episode_length


def object_deviation(env, threshold: float = 0.15) -> torch.Tensor:
    # Keypoint-based, matching regrind's termination metric.
    err = torch.norm(
        _sig(env, "current_object_keypoints") - _sig(env, "target_object_keypoints"), dim=-1
    ).mean(-1)
    return err > threshold


def hand_far_from_object(env, threshold: float = 0.5) -> torch.Tensor:
    d = torch.norm(_sig(env, "hand_pos") - _sig(env, "object_pos"), dim=-1)
    return d > threshold


def demo_end_reached(env) -> torch.Tensor:
    return _sig(env, "demo_at_end") > 0.5


def object_out_of_bounds(env) -> torch.Tensor:
    # Regrind's scissors bounds: [-0.25,-0.25,0.95] .. [0.25,0.25,1.5].
    p = _sig(env, "object_pos")
    lo = torch.tensor([-0.25, -0.25, 0.95], device=p.device)
    hi = torch.tensor([0.25, 0.25, 1.5], device=p.device)
    return ((p < lo) | (p > hi)).any(dim=-1)


# ---------------------------------------------------------------------- events
# Regrind's curricula, scheduled on env.common_step_counter (policy steps).
GRAVITY_STAGES = [(0, 0.0, 0.0)] + [
    (i * 10_000 + 20_000, g_min, g_max)
    for i, (g_min, g_max) in enumerate(
        [(0.0, 1.0), (0.5, 2.0), (1.0, 3.0), (2.0, 4.0), (3.0, 5.0), (4.0, 6.0),
         (5.0, 7.0), (6.0, 8.0), (7.0, 9.0), (8.0, 9.81), (9.0, 9.81), (9.81, 9.81)]
    )
]

PUSH_STAGES = [
    (0, 0.0, 0.0),
    (130_000, 0.1, 0.2),
    (140_000, 0.2, 0.4),
    (150_000, 0.3, 0.6),
    (160_000, 0.4, 0.8),
    (170_000, 0.5, 1.0),
]


def curriculum_gravity(env, env_ids=None) -> None:
    step = env.common_step_counter
    g_min = g_max = 9.81
    for threshold, lo, hi in GRAVITY_STAGES:
        if step >= threshold:
            g_min, g_max = lo, hi
        else:
            break
    g = float(torch.empty(1).uniform_(g_min, g_max))
    env.runtime.set_gravity(-g)


def adaptive_rsi_record(env, env_ids=None) -> float:
    """Curriculum hook (fires before runtime.reset): feed failure locations into the
    adaptive RSI sampler. Failure = terminated episode excluding demo completion
    (demo_end is a plain termination, so it must be masked out explicitly)."""
    m = env.runtime.motion
    if not m.adaptive_enabled or env_ids is None or len(env_ids) == 0:
        return 0.0
    tm = env.termination_manager
    failed = (tm.terminated & ~tm.term_dones["demo_end"])[env_ids]
    fail_steps = m.time_steps[env_ids][failed]
    m.record_failures(fail_steps, num_resets=len(env_ids))
    return float(failed.float().mean().item())


def curriculum_random_push(env, env_ids=None) -> None:
    """Regrind pushes each env on its own U(1,5) s timer, hand and object drawn
    independently, with stage-scheduled magnitudes (event polled every step)."""
    step = env.common_step_counter
    lin = ang = 0.0
    for threshold, l, a in PUSH_STAGES:
        if step >= threshold:
            lin, ang = l, a
        else:
            break
    n = env.num_envs
    rt = env.runtime
    if getattr(rt, "_push_timers", None) is None:
        rt._push_timers = torch.randint(30, 151, (n,), device=env.device)
    timers = rt._push_timers
    timers -= 1
    due = timers <= 0
    if not due.any():
        return
    timers[due] = torch.randint(30, 151, (int(due.sum()),), device=env.device)
    if lin == 0.0 and ang == 0.0:
        return
    ids = due.nonzero(as_tuple=False).squeeze(-1)

    def delta():
        d = torch.empty(ids.numel(), 6, device=env.device)
        d[:, 0:3].uniform_(-lin, lin)
        d[:, 3:6].uniform_(-ang, ang)
        return d

    env.runtime.push_roots(ids, delta(), delta())
