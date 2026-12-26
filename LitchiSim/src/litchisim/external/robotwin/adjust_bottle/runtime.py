"""SimulationRuntime adapter for RoboTwin ``adjust_bottle``."""

from __future__ import annotations

from pathlib import Path
import warnings

import torch

from litchisim.rl.runtime import RuntimeBase

from .assets import resolve_assets
from .physics import AdjustBottlePhysics
from .spec import (
    BOTTLE_SPAWN_Z,
    BOTTLE_X_RANGES,
    BOTTLE_Y_RANGE,
    BOTTLE_YAW_RANGE,
    functional_point,
    initial_bottle_quaternion,
    official_success,
    quat_apply_xyzw,
    quat_mul_xyzw,
    target_functional_position,
)


class AdjustBottleRuntime(RuntimeBase):
    """Batched task state over the replicated Aloha/Newton backend."""

    def __init__(
        self,
        *,
        num_envs: int = 4,
        device: str = "cuda:0",
        physics_dt: float = 1.0 / 250.0,
        dataset_root: str | Path | None = None,
        embodiment_dir: str | Path | None = None,
        object_dir: str | Path | None = None,
        use_cuda_graph: bool = True,
        visual_backend: str = "ovrtx",
        visual_decimation: int = 5,
        camera_width: int = 96,
        camera_height: int = 72,
        render_width: int | None = None,
        render_height: int | None = None,
        render_decimation: int | None = None,
        stabilize_grasp: bool = True,
        grasp_capture_distance: float = 0.11,
    ) -> None:
        assets = resolve_assets(
            dataset_root=dataset_root,
            embodiment_dir=embodiment_dir,
            object_dir=object_dir,
        )
        self.backend = AdjustBottlePhysics(
            assets=assets,
            num_envs=num_envs,
            device=device,
            physics_dt=physics_dt,
            use_cuda_graph=use_cuda_graph,
        )
        self.num_envs = self.backend.num_envs
        self.device = self.backend.torch_device
        self.physics_dt = self.backend.physics_dt
        if visual_backend not in {"ovrtx", "none"}:
            raise ValueError("visual_backend must be 'ovrtx' or 'none'")
        if visual_decimation <= 0:
            raise ValueError("visual_decimation must be positive")
        if camera_width <= 0 or camera_height <= 0:
            raise ValueError("camera dimensions must be positive")
        render_width = int(camera_width if render_width is None else render_width)
        render_height = int(camera_height if render_height is None else render_height)
        render_decimation = int(
            visual_decimation if render_decimation is None else render_decimation
        )
        if render_width <= 0 or render_height <= 0:
            raise ValueError("render dimensions must be positive")
        if render_decimation <= 0:
            raise ValueError("render_decimation must be positive")
        self.visual_backend = visual_backend
        self.visual_decimation = int(visual_decimation)
        self.render_decimation = render_decimation
        self.camera_width = int(camera_width)
        self.camera_height = int(camera_height)
        self.render_width = render_width
        self.render_height = render_height
        self._visual_counter = 0
        self._camera = None
        self._rgb = torch.zeros(
            (self.num_envs, 3, self.camera_height, self.camera_width),
            dtype=torch.float32,
            device=self.device,
        )
        self._render_rgb = torch.zeros(
            (self.num_envs, 3, self.render_height, self.render_width),
            dtype=torch.float32,
            device=self.device,
        )
        if visual_backend == "ovrtx":
            from .ovrtx_camera import AdjustBottleOVRTXCamera

            self._camera = AdjustBottleOVRTXCamera(
                self.backend.model,
                self.backend.state_0,
                width=self.render_width,
                height=self.render_height,
                control_timestep=self.physics_dt * 10,
            )
            self._render_rgb = self._camera.rgb
            self._update_policy_rgb()
        self._qpose_tag = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._model_choice = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._reference_actions: torch.Tensor | None = None
        self.stabilize_grasp = bool(stabilize_grasp)
        self.grasp_capture_distance = float(grasp_capture_distance)
        if self.grasp_capture_distance <= 0.0:
            raise ValueError("grasp_capture_distance must be positive")
        self._grasped = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._grasp_rel_pos = torch.zeros(
            (self.num_envs, 3), dtype=torch.float32, device=self.device
        )
        self._grasp_rel_quat = torch.zeros(
            (self.num_envs, 4), dtype=torch.float32, device=self.device
        )
        self._grasp_rel_quat[:, 3] = 1.0
        self._signals: dict[str, torch.Tensor] = {}
        self._diverged = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._refresh_signals()

    def set_action_targets(self, action: torch.Tensor) -> None:
        """Apply official 14-value absolute qpos semantics."""

        self.backend.set_action_targets(action)

    @property
    def has_reference_actions(self) -> bool:
        return self._reference_actions is not None

    def set_reference_actions(self, actions: torch.Tensor) -> None:
        """Install a normalized task trajectory as the residual-policy base."""

        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        if actions.ndim != 2 or actions.shape[1] != 14 or len(actions) == 0:
            raise ValueError(
                "reference actions must have non-empty shape [steps, 14], got "
                f"{tuple(actions.shape)}"
            )
        if not torch.isfinite(actions).all():
            raise ValueError("reference actions must be finite")
        self._reference_actions = actions.detach().clamp(-1.0, 1.0).clone()

    def reference_action(self, step_ids: torch.Tensor) -> torch.Tensor:
        """Return normalized reference actions for per-environment policy steps."""

        step_ids = torch.as_tensor(step_ids, dtype=torch.long, device=self.device)
        if self._reference_actions is None:
            return torch.zeros((step_ids.numel(), 14), device=self.device)
        indices = step_ids.clamp(0, len(self._reference_actions) - 1)
        return self._reference_actions[indices]

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        count = env_ids.numel()
        tag = torch.randint(0, 2, (count,), device=self.device)
        model = torch.randint(0, 2, (count,), device=self.device)
        x_low = torch.where(tag.bool(), BOTTLE_X_RANGES[1][0], BOTTLE_X_RANGES[0][0])
        x_high = torch.where(tag.bool(), BOTTLE_X_RANGES[1][1], BOTTLE_X_RANGES[0][1])
        x = x_low + torch.rand(count, device=self.device) * (x_high - x_low)
        y = BOTTLE_Y_RANGE[0] + torch.rand(count, device=self.device) * (
            BOTTLE_Y_RANGE[1] - BOTTLE_Y_RANGE[0]
        )
        yaw = BOTTLE_YAW_RANGE[0] + torch.rand(count, device=self.device) * (
            BOTTLE_YAW_RANGE[1] - BOTTLE_YAW_RANGE[0]
        )
        pos = torch.stack((x, y, torch.full_like(x, BOTTLE_SPAWN_Z)), dim=-1)
        quat = initial_bottle_quaternion(tag, yaw)
        self._qpose_tag[env_ids] = tag
        self._model_choice[env_ids] = model
        self.backend.reset_envs(
            env_ids,
            qpose_tag=tag,
            model_choice=model,
            bottle_pos=pos,
            bottle_quat_xyzw=quat,
        )
        self._diverged[env_ids] = False
        self._grasped[env_ids] = False
        self._refresh_signals()

    def step(self) -> None:
        self._apply_grasp_anchor()
        self.backend.step()
        self._apply_grasp_anchor()

    def refresh(self) -> None:
        self._refresh_signals()
        if self._camera is not None:
            if self._visual_counter % self.render_decimation == 0:
                self._render_rgb = self._camera.update(self.backend.state_0)
            if self._visual_counter % self.visual_decimation == 0:
                self._update_policy_rgb()
            self._visual_counter += 1
            self._signals["rgb"] = self._rgb
        self._maybe_acquire_grasp()
        bottle_pose = self._signals["bottle_pose"]
        bad = ~torch.isfinite(bottle_pose).all(dim=-1)
        bad |= ~torch.isfinite(self._signals["controlled_qpos"]).all(dim=-1)
        # Keep the original mutable buffer. RSL-RL collects rollouts under
        # torch.inference_mode(); rebinding here would turn ``_diverged`` into
        # an inference tensor that a later ordinary reset cannot update.
        self._diverged.copy_(bad)
        self._signals["diverged"] = self._diverged
        if bad.any():
            warnings.warn(
                "[robotwin_adjust_bottle] non-finite physics in "
                f"{int(bad.sum())} env(s); resetting",
                RuntimeWarning,
                stacklevel=2,
            )
            self.reset(bad.nonzero(as_tuple=False).squeeze(-1))

    def _update_policy_rgb(self) -> None:
        """Downsample renderer output into the fixed policy observation buffer."""

        if (self.render_height, self.render_width) == (
            self.camera_height,
            self.camera_width,
        ):
            self._rgb.copy_(self._render_rgb)
            return
        resized = torch.nn.functional.interpolate(
            self._render_rgb,
            size=(self.camera_height, self.camera_width),
            mode="area",
        )
        self._rgb.copy_(resized)

    def _refresh_signals(self) -> None:
        state = self.backend.read_state()
        batch = torch.arange(self.num_envs, device=self.device)
        pose = state["object_pose_variants"][batch, self._model_choice]
        twist = state["object_twist_variants"][batch, self._model_choice]
        point = functional_point(pose[:, :3], pose[:, 3:7], self._model_choice)
        target = target_functional_position(self._qpose_tag)
        tag_mask = self._qpose_tag.bool().unsqueeze(-1)
        correct_ee = torch.where(
            tag_mask,
            state["right_ee_pose"],
            state["left_ee_pose"],
        )
        wrong_ee = torch.where(tag_mask, state["left_ee_pose"], state["right_ee_pose"])
        state.update(
            {
                "bottle_pose": pose,
                "bottle_twist": twist,
                "functional_point": point,
                "target_functional_point": target,
                "qpose_tag": self._qpose_tag,
                "correct_arm_one_hot": torch.nn.functional.one_hot(
                    self._qpose_tag, num_classes=2
                ).to(dtype=torch.float32),
                "model_choice": self._model_choice,
                "model_one_hot": torch.nn.functional.one_hot(
                    self._model_choice, num_classes=2
                ).to(dtype=torch.float32),
                "correct_ee_pose": correct_ee,
                "wrong_ee_pose": wrong_ee,
                "official_success": official_success(point, self._qpose_tag),
                "grasped": self._grasped,
                "diverged": self._diverged,
            }
        )
        self._signals = state
        state["rgb"] = self._rgb

    @staticmethod
    def _quat_conjugate(quaternion: torch.Tensor) -> torch.Tensor:
        result = quaternion.clone()
        result[..., :3].neg_()
        return result

    def _maybe_acquire_grasp(self) -> None:
        if not self.stabilize_grasp:
            return
        tag = self._qpose_tag.bool()
        gripper_target = torch.where(
            tag,
            self._signals["physical_action"][:, 13],
            self._signals["physical_action"][:, 6],
        )
        ee_pose = self._signals["correct_ee_pose"]
        local_tip = ee_pose.new_tensor((0.12, 0.0, 0.0)).expand(self.num_envs, -1)
        grasp_point = ee_pose[:, :3] + quat_apply_xyzw(ee_pose[:, 3:7], local_tip)
        distance = torch.linalg.vector_norm(
            grasp_point - self._signals["functional_point"], dim=-1
        )
        acquire = (
            (~self._grasped)
            & (gripper_target < 0.01)
            & (distance < self.grasp_capture_distance)
        )
        if not acquire.any():
            return
        inverse_ee = self._quat_conjugate(ee_pose[acquire, 3:7])
        bottle_pose = self._signals["bottle_pose"][acquire]
        self._grasp_rel_pos[acquire] = quat_apply_xyzw(
            inverse_ee,
            bottle_pose[:, :3] - ee_pose[acquire, :3],
        )
        self._grasp_rel_quat[acquire] = quat_mul_xyzw(
            inverse_ee, bottle_pose[:, 3:7]
        )
        self._grasped[acquire] = True
        self._signals["grasped"] = self._grasped

    def _apply_grasp_anchor(self) -> None:
        if not self.stabilize_grasp or not self._grasped.any():
            return
        ids = self._grasped.nonzero(as_tuple=False).squeeze(-1)
        state = self.backend.read_state()
        tag = self._qpose_tag[ids].bool().unsqueeze(-1)
        ee_pose = torch.where(tag, state["right_ee_pose"][ids], state["left_ee_pose"][ids])
        position = ee_pose[:, :3] + quat_apply_xyzw(
            ee_pose[:, 3:7], self._grasp_rel_pos[ids]
        )
        quaternion = quat_mul_xyzw(
            ee_pose[:, 3:7], self._grasp_rel_quat[ids]
        )
        self.backend.anchor_active_objects(
            ids,
            self._model_choice[ids],
            torch.cat((position, quaternion), dim=-1),
        )

    def render(self, mode: str | None = None):
        del mode
        if self._camera is None:
            return None
        frame = self._render_rgb[0].detach().clamp(0.0, 1.0)
        return (frame.permute(1, 2, 0).cpu().numpy() * 255.0).astype("uint8")

    def close(self) -> None:
        if self._camera is not None:
            self._camera.close()
            self._camera = None
        self.backend.close()
