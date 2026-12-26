"""Reference-motion loading for the scissors manipulation task.

Reads the regrind-format retargeted trajectory (``retargeted_120fps.h5``, source
quaternions ``wxyz``, joint columns in URDF order), converts quaternions once at
ingress to Newton-native ``xyzw``, and resamples it to the policy rate.
Provides per-env time indexing, reference-state-initialization (RSI) sampling, and
finite-difference target velocities.

Also carries regrind's trajectory augmentation and adaptive-RSI sampling machinery;
multi-segment demos are not supported (single-demo tasks only).
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch


class MotionReference:
    """Batched time-indexed access to one retargeted demo."""

    def __init__(
        self,
        traj_path: str | Path,
        *,
        num_envs: int,
        env_dt: float,
        demo_dt: float = 1.0 / 120.0,
        device: torch.device | str = "cuda:0",
        rsi_enabled: bool = True,
        episode_length_s: float = 9.0,
    ) -> None:
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.rsi_enabled = rsi_enabled

        with h5py.File(str(traj_path), "r") as f:
            data = {k: np.asarray(f[k], dtype=np.float32) for k in f.keys()}

        # Regrind time-stretches the demo to fill the whole episode: the reference
        # motion is resampled to exactly episode_length_s / env_dt steps (the 5.33 s
        # demo plays over 9 s, speed factor ~0.59). Velocities below are finite
        # differences of the *stretched* motion, so they scale accordingly.
        n_steps = int(round(episode_length_s / env_dt))
        src_frames = next(iter(data.values())).shape[0]
        src_duration = (src_frames - 1) * demo_dt

        def prep(key: str) -> torch.Tensor:
            x = data[key]
            flat = x.reshape(src_frames, -1)
            src_t = np.arange(src_frames) * demo_dt
            dst_t = np.linspace(0.0, src_duration, n_steps)
            out = np.stack([np.interp(dst_t, src_t, flat[:, i]) for i in range(flat.shape[1])], axis=1)
            arr = out.reshape(n_steps, *x.shape[1:])
            return torch.from_numpy(arr.astype(np.float32)).to(self.device)

        self.hand_pos = prep("robot_pos")  # (T, 3)
        # The regrind artifact is an external wxyz format. Convert it once here;
        # every task/runtime/backend tensor after this boundary is xyzw.
        hand_quat = prep("robot_quat")[..., [1, 2, 3, 0]]
        self.hand_quat = hand_quat / hand_quat.norm(dim=-1, keepdim=True)
        self.finger_pos = prep("robot_joints")  # (T, 22)
        self.object_pos = prep("object_pos")  # (T, 3)
        object_quat = prep("object_quat")[..., [1, 2, 3, 0]]
        self.object_quat = object_quat / object_quat.norm(dim=-1, keepdim=True)
        self.object_joint = prep("object_joint").reshape(-1, 1)  # (T, 1)

        self.length = self.hand_pos.shape[0]
        self.env_dt = env_dt

        # Finite-difference target velocities (zero at t=0, matching regrind's
        # _zero_initial_demo_velocity behaviour).
        def fd(x: torch.Tensor) -> torch.Tensor:
            v = torch.zeros_like(x)
            v[1:] = (x[1:] - x[:-1]) / env_dt
            return v

        self.object_lin_vel = fd(self.object_pos)
        self.finger_vel = fd(self.finger_pos)
        self.hand_lin_vel = fd(self.hand_pos)
        self.object_joint_vel = fd(self.object_joint)
        # Angular velocities from quaternion differences (xyzw).
        def fd_ang(quats: torch.Tensor) -> torch.Tensor:
            q0, q1 = quats[:-1], quats[1:]
            dq = _quat_mul(q1, _quat_conjugate(q0))
            dq = torch.where(dq[:, 3:4] < 0.0, -dq, dq)
            angle = 2.0 * torch.atan2(dq[:, 0:3].norm(dim=-1), dq[:, 3])
            axis = dq[:, 0:3] / dq[:, 0:3].norm(dim=-1, keepdim=True).clamp(min=1e-8)
            out = torch.zeros(quats.shape[0], 3, device=quats.device)
            out[1:] = axis * (angle / env_dt).unsqueeze(-1)
            return out

        self.object_ang_vel = fd_ang(self.object_quat)
        self.hand_ang_vel = fd_ang(self.hand_quat)

        self.time_steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)

        # ---- trajectory augmentation (regrind's schedule) -------------------
        # A per-env translation + yaw perturbation of the demo, full-strength during
        # the approach phase (t < start_step) and blended out to zero by use_step, so
        # the contact-rich tail of the demo is unaugmented. Yaw rotates hand targets
        # about the (unaugmented) object position.
        self.aug_enabled = False
        self.aug_delta_pos = torch.zeros(num_envs, 3, device=self.device)
        self.aug_delta_yaw = torch.zeros(num_envs, device=self.device)
        self._aug_start_step = 0
        self._aug_use_step = 1

        # ---- adaptive RSI sampling (regrind's adaptive_sampling_enabled) ----------
        # RSI starts are drawn from 0.9*failure_distribution + 0.1*uniform over ~1s
        # bins; the failure distribution is an EMA of the bins where episodes died
        # (excluding demo-end truncations). Off by default, matching regrind.
        self.adaptive_enabled = False
        self.bin_count = max(int(self.length / 30) + 1, 2)
        self.bin_failed_count = torch.zeros(self.bin_count, device=self.device)
        self._adaptive_uniform_ratio = 0.1
        self._adaptive_alpha = 0.001

    def configure_aug(
        self,
        *,
        translation_lower: tuple[float, float, float],
        translation_upper: tuple[float, float, float],
        yaw_range: tuple[float, float],
        start: float,
        use: float,
    ) -> None:
        self.aug_enabled = True
        self._aug_pos_lower = torch.tensor(translation_lower, device=self.device)
        self._aug_pos_upper = torch.tensor(translation_upper, device=self.device)
        self._aug_yaw_range = yaw_range
        self._aug_start_step = int(start * self.length)
        self._aug_use_step = max(int(use * self.length), self._aug_start_step + 1)

    def sample_aug(self, env_ids: torch.Tensor) -> None:
        if not self.aug_enabled:
            return
        n = env_ids.numel()
        u = torch.rand(n, 3, device=self.device)
        self.aug_delta_pos[env_ids] = self._aug_pos_lower + u * (self._aug_pos_upper - self._aug_pos_lower)
        lo, hi = self._aug_yaw_range
        self.aug_delta_yaw[env_ids] = lo + torch.rand(n, device=self.device) * (hi - lo)

    def _aug_weight(self, idx: torch.Tensor) -> torch.Tensor:
        if not self.aug_enabled:
            return torch.zeros(idx.shape[0], device=self.device)
        t = idx.to(torch.float32)
        start, use = float(self._aug_start_step), float(self._aug_use_step)
        phase = (t - start) / max(use - start, 1.0)
        return torch.where(t < start, torch.ones_like(t), (1.0 - phase).clamp(0.0, 1.0))

    def _aug_delta_quat(self, idx: torch.Tensor) -> torch.Tensor:
        yaw = self.aug_delta_yaw * self._aug_weight(idx)
        half = 0.5 * yaw
        zeros = torch.zeros_like(half)
        return torch.stack([zeros, zeros, torch.sin(half), torch.cos(half)], dim=-1)

    def aug_object_pos(self, idx: torch.Tensor) -> torch.Tensor:
        pos = self.object_pos[idx]
        return pos + self.aug_delta_pos * self._aug_weight(idx).unsqueeze(-1)

    def aug_object_quat(self, idx: torch.Tensor) -> torch.Tensor:
        q = _quat_mul(self._aug_delta_quat(idx), self.object_quat[idx])
        return q / (q.norm(dim=-1, keepdim=True) + 1e-8)

    def aug_points(self, points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Rotate points about the unaugmented object position by the yaw delta, then
        translate — regrind's `_apply_traj_aug_to_points` (applied to hand targets)."""
        if not self.aug_enabled:
            return points
        pivot = self.object_pos[idx]
        w = self._aug_weight(idx)
        dq = self._aug_delta_quat(idx)
        dp = self.aug_delta_pos * w.unsqueeze(-1)
        if points.ndim == 3:
            dq = dq.unsqueeze(1).expand(-1, points.shape[1], -1)
            pivot = pivot.unsqueeze(1)
            dp = dp.unsqueeze(1)
        return _quat_apply(dq, points - pivot) + pivot + dp

    def aug_quat(self, quat: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        if not self.aug_enabled:
            return quat
        q = _quat_mul(self._aug_delta_quat(idx), quat)
        return q / (q.norm(dim=-1, keepdim=True) + 1e-8)

    def aug_vec(self, vec: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Rotate free vectors (e.g. linear velocities) by the yaw delta so augmented
        velocity references stay consistent with the augmented poses. (The small
        d(weight)/dt contribution of the blend schedule is neglected, as in regrind's
        finite differences over a slowly-blending delta.)"""
        if not self.aug_enabled:
            return vec
        return _quat_apply(self._aug_delta_quat(idx), vec)

    # ------------------------------------------------------------------
    def record_failures(self, fail_steps: torch.Tensor, num_resets: int) -> None:
        """EMA-update the failure-bin distribution with the bins where episodes died.

        The EMA decays on every reset batch even with zero failures (regrind decays
        every step), so stale failure mass fades once a region is mastered."""
        if not self.adaptive_enabled:
            return
        if fail_steps.numel() > 0:
            bins = torch.clamp(fail_steps * self.bin_count // max(self.length, 1), 0, self.bin_count - 1)
            current = torch.bincount(bins, minlength=self.bin_count).float()
        else:
            current = torch.zeros_like(self.bin_failed_count)
        alpha = min(self._adaptive_alpha * max(num_resets, 1), 1.0)
        self.bin_failed_count = alpha * current + (1.0 - alpha) * self.bin_failed_count

    def sample_start(self, env_ids: torch.Tensor) -> torch.Tensor:
        # Regrind samples RSI over ~1s bins: uniform by default, or weighted toward
        # failure bins when adaptive sampling is enabled.
        n = env_ids.numel()
        if not self.rsi_enabled:
            starts = torch.zeros(n, dtype=torch.long, device=self.device)
        elif self.adaptive_enabled and self.bin_failed_count.sum() > 1e-8:
            fail_dist = self.bin_failed_count / self.bin_failed_count.sum()
            probs = (1.0 - self._adaptive_uniform_ratio) * fail_dist + self._adaptive_uniform_ratio / self.bin_count
            bins = torch.multinomial(probs, n, replacement=True)
            frac = (bins.float() + torch.rand(n, device=self.device)) / self.bin_count
            starts = (frac * (self.length - 1)).long()
        else:
            starts = torch.randint(0, self.length - 1, (n,), device=self.device)
        self.time_steps[env_ids] = starts
        return starts

    def advance(self, mask: torch.Tensor | None = None) -> None:
        inc = torch.ones_like(self.time_steps) if mask is None else mask.long()
        self.time_steps = torch.clamp(self.time_steps + inc, max=self.length - 1)

    def at_end(self) -> torch.Tensor:
        return self.time_steps >= self.length - 1

    def target(self, key: str, offset: int = 0) -> torch.Tensor:
        idx = torch.clamp(self.time_steps + offset, max=self.length - 1)
        return getattr(self, key)[idx]


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product for Newton-native ``xyzw`` quaternions."""
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dim=-1,
    )


def _quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([-q[..., 0:3], q[..., 3:4]], dim=-1)


def _quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors by ``xyzw`` quaternions (broadcasting batch dims)."""
    xyz, w = q[..., 0:3], q[..., 3:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def object_keypoints_world(
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_axis: torch.Tensor,
    bottom_local: torch.Tensor,
    top_local: torch.Tensor,
) -> torch.Tensor:
    """World keypoints of the articulated object — regrind's `_get_object_keypoints_pos_torch`.

    The top part's keypoints are rotated about ``joint_axis`` (in the root frame) by the
    joint angle before applying the root pose; both clouds share the root origin.
    Returns (B, Nb + Nt, 3).
    """
    B = root_pos.shape[0]
    bl = bottom_local.unsqueeze(0).expand(B, -1, -1)
    bq = root_quat.unsqueeze(1).expand(-1, bl.shape[1], -1)
    bottom_world = _quat_apply(bq, bl) + root_pos.unsqueeze(1)

    angle = joint_pos.reshape(B)
    axis = joint_axis / joint_axis.norm().clamp(min=1e-8)
    half = 0.5 * angle
    rel = torch.cat(
        [torch.sin(half).unsqueeze(-1) * axis.unsqueeze(0), torch.cos(half).unsqueeze(-1)],
        dim=-1,
    )
    top_quat = _quat_mul(root_quat, rel)
    tl = top_local.unsqueeze(0).expand(B, -1, -1)
    tq = top_quat.unsqueeze(1).expand(-1, tl.shape[1], -1)
    top_world = _quat_apply(tq, tl) + root_pos.unsqueeze(1)
    return torch.cat([bottom_world, top_world], dim=1)


def quat_error_magnitude(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Geodesic angle between two ``xyzw`` quaternion batches."""
    dq = _quat_mul(a, _quat_conjugate(b))
    return 2.0 * torch.atan2(dq[..., 0:3].norm(dim=-1), dq[..., 3].abs())


def quat_rotvec_to_quat(rotvec: torch.Tensor) -> torch.Tensor:
    """Axis-angle vector to ``xyzw`` quaternion."""
    angle = rotvec.norm(dim=-1, keepdim=True)
    axis = rotvec / angle.clamp(min=1e-8)
    half = 0.5 * angle
    return torch.cat([axis * torch.sin(half), torch.cos(half)], dim=-1)
