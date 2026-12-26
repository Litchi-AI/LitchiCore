"""SimulationRuntime adapter for the scissors manipulation task."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .physics import ScissorsManipulationBackend
from .motion import MotionReference, object_keypoints_world


class ScissorsManipulationRuntime:
    """Owns the batched backend plus the reference motion and per-env demo clock.

    Exposes physics state and tracking targets through ``signal(name)``, following the
    shared runtime convention so mdp terms stay thin functions.
    """

    def __init__(
        self,
        *,
        asset_dir: str | Path,
        num_envs: int = 4,
        device: str = "cuda:0",
        physics_dt: float = 1.0 / 120.0,
        decimation: int = 4,
        rsi_enabled: bool = True,
        traj_aug_enabled: bool = True,
        adaptive_rsi: bool = False,
        episode_length_s: float = 9.0,
    ) -> None:
        asset_dir = Path(asset_dir)
        self._motion_path = asset_dir / "retargeted_120fps.h5"
        if not self._motion_path.is_file():
            self._motion_path = asset_dir.parent / "local" / asset_dir.name / self._motion_path.name
        if not self._motion_path.is_file():
            raise FileNotFoundError(
                "The optional scissors tracking task needs a separately supplied 120 Hz "
                f"motion at {self._motion_path}. See the scissors asset notice."
            )
        self.backend = ScissorsManipulationBackend(
            num_envs=num_envs,
            device=device,
            asset_dir=asset_dir,
            physics_dt=physics_dt,
        )
        self.num_envs = self.backend.num_envs
        self.device = self.backend.torch_device
        self.physics_dt = self.backend.physics_dt
        # The demo clock ticks at the policy rate; RLEnvironment calls refresh()
        # once per policy step (after the decimation loop).
        self.motion: MotionReference | None = None
        self._rsi_enabled = rsi_enabled
        self._traj_aug_enabled = traj_aug_enabled
        self._adaptive_rsi = adaptive_rsi
        self._episode_length_s = episode_length_s
        # Scissors keypoint clouds (25 points per part, part-local frames) and the
        # articulation axis, matching regrind's scissors config.
        self._kp_bottom = torch.from_numpy(
            np.load(asset_dir / "scissors_bottom_25.npy").astype(np.float32)
        ).to(self.device)
        self._kp_top = torch.from_numpy(
            np.load(asset_dir / "scissors_top_25.npy").astype(np.float32)
        ).to(self.device)
        self._object_joint_axis = torch.tensor([0.0, 0.0, -1.0], device=self.device)
        self._signals: dict[str, torch.Tensor] = {}
        # True when physics ran since the last clock-advancing refresh (see refresh()).
        self._stepped = False
        # Per-env push-curriculum timers, lazily initialized by mdp.curriculum_random_push.
        self._push_timers: torch.Tensor | None = None
        # Envs whose next refresh() must not advance the demo clock: the harness calls
        # refresh() immediately after reset (and after the step in which an env was
        # reset), before any physics has elapsed for that env.
        self._skip_advance = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        # Envs whose physics diverged this step (reset in place; episode terminated).
        self._diverged = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # ---- regrind parity: observation delays and default-joint randomization ----
        # Ring buffers of the last 3 policy-step values for the delayed obs keys; each
        # env holds a fractional lag in [0, 2] steps (continuous_time_lag), resampled
        # per reset with keys grouped consistently as in regrind's EventCfg.
        self._delay_keys = ("object_pos", "object_quat", "object_joint",
                            "hand_pos", "hand_quat", "finger_pos")
        self._delay_groups = (("object_pos", "object_quat", "object_joint"),
                              ("hand_pos", "hand_quat"), ("finger_pos",))
        self._delay_buffers: dict[str, list[torch.Tensor]] = {}
        self._delay_lags = {k: torch.zeros(self.num_envs, device=self.device) for k in self._delay_keys}
        # Startup randomization of the "default" finger pose used by relative obs
        # (regrind: init_zero_joint_default_pos + robot_fingers_joint_pos_offset).
        self.default_finger_pos = (
            (torch.rand(self.num_envs, 22, device=self.device) * 2.0 - 1.0) * 0.03
        )
        self.set_policy_dt(self.physics_dt * decimation)

    # Called from env_cfg once decimation is known (env_dt = physics_dt * decimation).
    def set_policy_dt(self, env_dt: float) -> None:
        self.env_dt = env_dt
        self.motion = MotionReference(
            self._motion_path,
            num_envs=self.num_envs,
            env_dt=env_dt,
            device=self.device,
            rsi_enabled=self._rsi_enabled,
            episode_length_s=self._episode_length_s,
        )
        self.motion.adaptive_enabled = self._adaptive_rsi
        if self._traj_aug_enabled:
            # Regrind's scissors augmentation bounds/schedule.
            self.motion.configure_aug(
                translation_lower=(-0.05, -0.05, 0.0),
                translation_upper=(0.05, 0.05, 0.0),
                yaw_range=(-0.5235987756, 0.5235987756),
                start=0.281,
                use=0.4375,
            )

    # ------------------------------------------------------------------ commands
    def set_joint_targets(self, targets: torch.Tensor) -> None:
        self.backend.set_joint_targets(targets)

    def set_base_pose_target(self, pos: torch.Tensor, quat: torch.Tensor, gains=None) -> None:
        self.backend.set_base_pose_target(pos, quat, gains)

    # ------------------------------------------------------------------ protocol
    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        assert self.motion is not None, "set_policy_dt() must run before reset()"
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = torch.arange(self.num_envs, device=self.device)
        env_ids = env_ids.to(self.device)
        self.motion.sample_start(env_ids)
        self.motion.sample_aug(env_ids)
        # Aug parameters are full-batch; compute augmented references for all envs at
        # their current demo indices, then slice the resetting rows. Reset uses the
        # *augmented* reference so state and targets agree at t=0.
        m = self.motion
        idx = m.time_steps
        # Regrind writes the reference velocities into the sim at RSI resets (zero only
        # at demo frame 0, which the finite-difference tables already encode).
        vels = {
            "hand_lin_vel": m.aug_vec(m.hand_lin_vel[idx], idx)[env_ids],
            "hand_ang_vel": m.hand_ang_vel[idx][env_ids],
            "finger_vel": m.finger_vel[idx][env_ids],
            "object_lin_vel": m.aug_vec(m.object_lin_vel[idx], idx)[env_ids],
            "object_ang_vel": m.object_ang_vel[idx][env_ids],
            "object_joint_vel": m.object_joint_vel[idx][env_ids, 0],
        }
        self.backend.reset_envs(
            env_ids,
            hand_pos=m.aug_points(m.hand_pos[idx], idx)[env_ids],
            hand_quat=m.aug_quat(m.hand_quat[idx], idx)[env_ids],
            finger_pos=m.finger_pos[idx][env_ids],
            object_pos=m.aug_object_pos(idx)[env_ids],
            object_quat=m.aug_object_quat(idx)[env_ids],
            object_joint=m.object_joint[idx][env_ids, 0],
            velocities=vels,
        )
        self._skip_advance[env_ids] = True
        self._refresh_signals()
        self.resample_obs_lags(env_ids)
        # Freshly reset envs must not observe pre-reset history through the delay
        # buffers: overwrite their rows in all buffered frames with current values.
        for k, buf in self._delay_buffers.items():
            for frame in buf:
                frame[env_ids] = self._signals[k][env_ids]

    def step(self) -> None:
        self.backend.step()
        self._stepped = True

    def refresh(self) -> None:
        # The harness calls refresh() several times per policy step (after decimation,
        # after resets, after step/interval events). The demo clock and delay buffers
        # must advance exactly once per policy step, so both are gated on whether
        # physics actually ran since the last refresh (idempotent otherwise).
        assert self.motion is not None
        if self._stepped:
            self._stepped = False
            self.motion.advance(mask=~self._skip_advance)
            self._skip_advance.fill_(False)
            self._refresh_signals()
            self._push_delay_frames()
        else:
            self._refresh_signals()
        # Last-resort crash protection only: if the solver ever produces non-finite
        # state, reset those envs in place so rsl-rl's NaN check does not kill a long
        # run. This is intentionally NOT a termination/reward signal (velocity spikes
        # during firm grasps are legitimate physics, not divergence); with the vendor
        # MJCF dynamics this path should never fire — a warning is logged if it does.
        state = self.backend.read_state()
        bad = ~torch.isfinite(state["hand_pos"]).all(dim=-1)
        bad |= ~torch.isfinite(state["object_pos"]).all(dim=-1)
        self._diverged = bad
        if bad.any():
            import warnings

            warnings.warn(
                f"[scissors_manipulation] non-finite physics state in {int(bad.sum())} env(s); reset in place",
                RuntimeWarning,
                stacklevel=2,
            )
            self.reset(bad.nonzero(as_tuple=False).squeeze(-1))

    def _object_keypoints(self, pos, quat, joint) -> torch.Tensor:
        return object_keypoints_world(
            pos, quat, joint, self._object_joint_axis, self._kp_bottom, self._kp_top
        )

    def _refresh_signals(self) -> None:
        state = self.backend.read_state()
        m = self.motion
        idx = m.time_steps
        target_object_pos = m.aug_object_pos(idx)
        target_object_quat = m.aug_object_quat(idx)
        target_object_joint = m.object_joint[idx]
        state.update(
            {
                "target_hand_pos": m.aug_points(m.hand_pos[idx], idx),
                "target_hand_quat": m.aug_quat(m.hand_quat[idx], idx),
                "target_finger_pos": m.finger_pos[idx],
                "target_object_pos": target_object_pos,
                "target_object_quat": target_object_quat,
                "target_object_joint": target_object_joint,
                "target_object_lin_vel": m.aug_vec(m.object_lin_vel[idx], idx),
                "target_object_ang_vel": m.object_ang_vel[idx],
                # Object keypoint clouds (regrind's tracking metric): current from the
                # measured root pose + joint angle, target from the augmented reference.
                "current_object_keypoints": self._object_keypoints(
                    state["object_pos"], state["object_quat"], state["object_joint"]
                ),
                "target_object_keypoints": self._object_keypoints(
                    target_object_pos, target_object_quat, target_object_joint
                ),
                "demo_at_end": m.at_end().float(),
                "demo_phase": (m.time_steps.float() / max(m.length - 1, 1)).unsqueeze(-1),
            }
        )
        self._signals = state

    def signal(self, name: str) -> torch.Tensor:
        return self._signals[name]

    # ---------------------------------------------------------- delays & events
    def resample_obs_lags(self, env_ids: torch.Tensor, max_lag: float = 2.0) -> None:
        for group in self._delay_groups:
            lag = torch.rand(env_ids.numel(), device=self.device) * max_lag
            for k in group:
                self._delay_lags[k][env_ids] = lag

    def _push_delay_frames(self) -> None:
        for k in self._delay_keys:
            v = self._signals[k].clone()
            buf = self._delay_buffers.setdefault(k, [])
            buf.append(v)
            if len(buf) > 3:
                buf.pop(0)

    def delayed_signal(self, key: str) -> torch.Tensor:
        """Value of a signal `lag` policy steps ago, linearly interpolated."""
        buf = self._delay_buffers.get(key)
        if not buf:
            return self._signals[key]
        lag = self._delay_lags[key].clamp(max=float(len(buf) - 1))
        lo = lag.floor().long()
        frac = (lag - lo.float()).unsqueeze(-1)
        stack = torch.stack(buf[::-1], dim=0)  # [0]=newest
        hi = (lo + 1).clamp(max=len(buf) - 1)
        idx = torch.arange(self.num_envs, device=self.device)
        v_lo = stack[lo, idx]
        v_hi = stack[hi, idx]
        out = v_lo * (1.0 - frac) + v_hi * frac
        if key.endswith("quat"):
            out = out / out.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return out

    def set_gravity(self, g_z: float) -> None:
        self.backend.set_gravity(g_z)

    def push_roots(self, env_ids, hand_delta, object_delta) -> None:
        self.backend.push_roots(env_ids, hand_delta, object_delta)

    def render(self, mode: str | None = None):  # SimulationRuntime protocol
        return None

    def close(self) -> None:  # pragma: no cover - nothing persistent to release
        pass
