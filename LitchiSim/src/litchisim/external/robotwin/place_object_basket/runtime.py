"""SimulationRuntime adapter for the generalized full dual-arm task."""

from __future__ import annotations

from pathlib import Path
import warnings

import torch

from litchisim.rl.runtime import RuntimeBase

from .assets import EXPECTED_TARGET_IDS, resolve_assets
from .extension import validate_condition_inputs
from .grasp import BasketGraspStabilizer
from .physics import PlaceObjectBasketPhysics
from .spec import (
    BASKET_QUAT_XYZW,
    BASKET_X_BY_TARGET_ARM,
    BASKET_Y_RANGE,
    TABLE_TOP_Z,
    TARGET_X_RANGES,
    TARGET_Y_RANGE,
    TARGET_YAW_RANGE,
    arm_assignment_one_hot,
    official_success_clauses,
    yaw_quaternion,
)


class PlaceObjectBasketRuntime(RuntimeBase):
    """Randomized arm assignment and exact contact-based task state."""

    def __init__(
        self,
        *,
        num_envs: int = 4,
        device: str = "cuda:0",
        physics_dt: float = 1.0 / 250.0,
        asset_root: str | Path | None = None,
        embodiment_dir: str | Path | None = None,
        basket_dir: str | Path | None = None,
        target_roots: dict[str, str | Path] | None = None,
        validate_geometry: bool = True,
        condition: str = "A",
        refinement_manifest: str | Path | None = None,
        tactile_profile: str | Path | None = None,
        require_real_refinement: bool = False,
        use_cuda_graph: bool = True,
        visual_backend: str = "none",
        visual_decimation: int = 5,
        camera_width: int = 96,
        camera_height: int = 72,
        render_width: int | None = None,
        render_height: int | None = None,
        render_decimation: int | None = None,
    ) -> None:
        self.extension_condition = validate_condition_inputs(
            condition,
            refinement_manifest=refinement_manifest,
            tactile_profile=tactile_profile,
            require_real_refinement=require_real_refinement,
        )
        assets = resolve_assets(
            asset_root=asset_root,
            embodiment_dir=embodiment_dir,
            basket_dir=basket_dir,
            target_roots=target_roots,
            validate_geometry=validate_geometry,
        )
        self.backend = PlaceObjectBasketPhysics(
            assets=assets,
            num_envs=num_envs,
            device=device,
            physics_dt=physics_dt,
            use_cuda_graph=use_cuda_graph,
        )
        self.num_envs = self.backend.num_envs
        self.device = self.backend.torch_device
        self.physics_dt = self.backend.physics_dt
        self._grasp = BasketGraspStabilizer(self.backend)
        if visual_backend not in {"ovrtx", "none"}:
            raise ValueError("visual_backend must be 'ovrtx' or 'none'")
        if visual_decimation <= 0 or camera_width <= 0 or camera_height <= 0:
            raise ValueError("visual decimation and camera dimensions must be positive")
        self.visual_backend = visual_backend
        self.visual_decimation = int(visual_decimation)
        self.render_decimation = int(
            visual_decimation if render_decimation is None else render_decimation
        )
        self.camera_width = int(camera_width)
        self.camera_height = int(camera_height)
        self.render_width = int(camera_width if render_width is None else render_width)
        self.render_height = int(camera_height if render_height is None else render_height)
        if self.render_decimation <= 0 or self.render_width <= 0 or self.render_height <= 0:
            raise ValueError("render decimation and dimensions must be positive")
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
            # This camera mirrors arbitrary visible Newton bodies; the legacy
            # class name reflects its first user, not task-name branching.
            from litchisim.external.robotwin.adjust_bottle.ovrtx_camera import (
                AdjustBottleOVRTXCamera,
            )

            self._camera = AdjustBottleOVRTXCamera(
                self.backend.model,
                self.backend.state_0,
                width=self.render_width,
                height=self.render_height,
                control_timestep=self.physics_dt * 10,
            )
            self._render_rgb = self._camera.rgb
            self._update_policy_rgb()

        self._target_arm = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._basket_choice = torch.zeros_like(self._target_arm)
        self._target_choice = torch.zeros_like(self._target_arm)
        self._basket_initial_z = torch.zeros(self.num_envs, device=self.device)
        self._target_initial_z = torch.zeros(self.num_envs, device=self.device)
        self._basket_initial_pose = torch.zeros((self.num_envs, 7), device=self.device)
        self._target_initial_pose = torch.zeros((self.num_envs, 7), device=self.device)
        self._reference_actions: torch.Tensor | None = None
        self._diverged = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._contact_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # A/B keep an identical observation topology while tactile is absent.
        # C cannot reach runtime construction without validated real topology.
        self._tactile = torch.zeros((self.num_envs, 8), device=self.device)
        self._tactile_valid = torch.zeros((self.num_envs, 1), device=self.device)
        self._signals: dict[str, torch.Tensor] = {}
        self.reset()

    @property
    def has_reference_actions(self) -> bool:
        return self._reference_actions is not None

    def set_reference_actions(self, actions: torch.Tensor) -> None:
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        if actions.ndim != 2 or actions.shape[1] != 14 or len(actions) == 0:
            raise ValueError("reference actions must have non-empty shape [steps, 14]")
        if not torch.isfinite(actions).all():
            raise ValueError("reference actions must be finite")
        self._reference_actions = actions.detach().clamp(-1.0, 1.0).clone()

    def reference_action(self, step_ids: torch.Tensor) -> torch.Tensor:
        step_ids = torch.as_tensor(step_ids, dtype=torch.long, device=self.device)
        if self._reference_actions is None:
            return torch.zeros((step_ids.numel(), 14), device=self.device)
        return self._reference_actions[step_ids.clamp(0, len(self._reference_actions) - 1)]

    def set_action_targets(self, action: torch.Tensor) -> None:
        self.backend.set_action_targets(action)

    def reset(
        self,
        env_ids: torch.Tensor | None = None,
        *,
        target_arm: torch.Tensor | int | None = None,
        basket_choice: torch.Tensor | int | None = None,
        target_choice: torch.Tensor | int | None = None,
    ) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        count = env_ids.numel()
        forced = (("target_arm", target_arm, 2), ("basket_choice", basket_choice, 2), ("target_choice", target_choice, 3))
        target_arm = torch.randint(0, 2, (count,), device=self.device)
        basket_choice = torch.randint(0, 2, (count,), device=self.device)
        target_choice = torch.randint(0, 3, (count,), device=self.device)
        for name, value, upper in forced:
            if value is None:
                continue
            tensor = torch.as_tensor(value, dtype=torch.long, device=self.device)
            if tensor.ndim == 0:
                tensor = tensor.expand(count)
            if tuple(tensor.shape) != (count,) or ((tensor < 0) | (tensor >= upper)).any():
                raise ValueError(f"{name} must contain {count} values in [0, {upper})")
            if name == "target_arm":
                target_arm = tensor
            elif name == "basket_choice":
                basket_choice = tensor
            else:
                target_choice = tensor

        x_ranges = torch.as_tensor(TARGET_X_RANGES, device=self.device)
        chosen_ranges = x_ranges[target_arm]
        target_x = chosen_ranges[:, 0] + torch.rand(count, device=self.device) * (
            chosen_ranges[:, 1] - chosen_ranges[:, 0]
        )
        target_y = TARGET_Y_RANGE[0] + torch.rand(count, device=self.device) * (
            TARGET_Y_RANGE[1] - TARGET_Y_RANGE[0]
        )
        yaw = TARGET_YAW_RANGE[0] + torch.rand(count, device=self.device) * (
            TARGET_YAW_RANGE[1] - TARGET_YAW_RANGE[0]
        )
        target_heights = torch.as_tensor(
            [target.extents_m[2] for target in self.backend.assets.targets],
            dtype=torch.float32,
            device=self.device,
        )
        target_z = TABLE_TOP_Z + 0.5 * target_heights[target_choice]
        target_pose = torch.cat(
            (torch.stack((target_x, target_y, target_z), dim=-1), yaw_quaternion(yaw)),
            dim=-1,
        )

        basket_x_values = torch.as_tensor(BASKET_X_BY_TARGET_ARM, device=self.device)
        basket_x = basket_x_values[target_arm]
        basket_y = BASKET_Y_RANGE[0] + torch.rand(count, device=self.device) * (
            BASKET_Y_RANGE[1] - BASKET_Y_RANGE[0]
        )
        basket_heights = torch.as_tensor(
            self.backend.basket_spawn_z, dtype=torch.float32, device=self.device
        )
        basket_z = basket_heights[basket_choice]
        basket_quat = torch.as_tensor(
            BASKET_QUAT_XYZW, dtype=torch.float32, device=self.device
        ).expand(count, -1)
        basket_pose = torch.cat(
            (torch.stack((basket_x, basket_y, basket_z), dim=-1), basket_quat), dim=-1
        )

        self._target_arm[env_ids] = target_arm
        self._basket_choice[env_ids] = basket_choice
        self._target_choice[env_ids] = target_choice
        self._basket_initial_z[env_ids] = basket_z
        self._target_initial_z[env_ids] = target_z
        self._basket_initial_pose[env_ids] = basket_pose
        self._target_initial_pose[env_ids] = target_pose
        self.backend.reset_envs(
            env_ids,
            basket_choice=basket_choice,
            target_choice=target_choice,
            basket_pose=basket_pose,
            target_pose=target_pose,
        )
        self._grasp.reset(env_ids)
        self._diverged[env_ids] = False
        self._contact_valid[env_ids] = False
        self._refresh_signals()

    def step(self) -> None:
        self._grasp.update(self._signals)
        grasp_args = {
            "target_right": self._target_arm.bool(),
            "target_choice": self._target_choice,
            "basket_choice": self._basket_choice,
        }
        self._grasp.apply(**grasp_args)
        self.backend.step()
        self._grasp.apply(**grasp_args)
        self._contact_valid.fill_(True)

    def refresh(self) -> None:
        self._refresh_signals()
        if self._camera is not None:
            if self._visual_counter % self.render_decimation == 0:
                self._render_rgb = self._camera.update(self.backend.state_0)
            if self._visual_counter % self.visual_decimation == 0:
                self._update_policy_rgb()
            self._visual_counter += 1
            self._signals["rgb"] = self._rgb
        bad = ~torch.isfinite(self._signals["basket_pose"]).all(dim=-1)
        bad |= ~torch.isfinite(self._signals["target_pose"]).all(dim=-1)
        bad |= ~torch.isfinite(self._signals["controlled_qpos"]).all(dim=-1)
        self._diverged.copy_(bad)
        self._signals["diverged"] = self._diverged
        if bad.any():
            warnings.warn(
                f"[robotwin_place_object_basket] non-finite state in {int(bad.sum())} env(s)",
                RuntimeWarning,
                stacklevel=2,
            )

    def _update_policy_rgb(self) -> None:
        if (self.render_height, self.render_width) == (
            self.camera_height, self.camera_width
        ):
            self._rgb.copy_(self._render_rgb)
        else:
            self._rgb.copy_(torch.nn.functional.interpolate(
                self._render_rgb,
                size=(self.camera_height, self.camera_width),
                mode="area",
            ))

    def _refresh_signals(self) -> None:
        state = self.backend.read_state()
        batch = torch.arange(self.num_envs, device=self.device)
        basket_pose = state["basket_pose_variants"][batch, self._basket_choice]
        basket_twist = state["basket_twist_variants"][batch, self._basket_choice]
        target_pose = state["target_pose_variants"][batch, self._target_choice]
        target_twist = state["target_twist_variants"][batch, self._target_choice]
        table_contact, basket_contact, max_penetration = self.backend.read_contacts(
            self._target_choice, self._basket_choice
        )
        table_contact &= self._contact_valid
        basket_contact &= self._contact_valid
        max_penetration = torch.where(
            self._contact_valid, max_penetration, torch.zeros_like(max_penetration)
        )
        clauses = official_success_clauses(
            basket_pose=basket_pose,
            target_pose=target_pose,
            basket_initial_z=self._basket_initial_z,
            target_initial_z=self._target_initial_z,
            target_contacts_table=table_contact,
            target_contacts_basket=basket_contact,
        )
        arm_mask = self._target_arm.bool().unsqueeze(-1)
        target_ee = torch.where(arm_mask, state["right_ee_pose"], state["left_ee_pose"])
        basket_ee = torch.where(arm_mask, state["left_ee_pose"], state["right_ee_pose"])
        state.update({
            "basket_pose": basket_pose,
            "basket_twist": basket_twist,
            "target_pose": target_pose,
            "target_twist": target_twist,
            "target_arm": self._target_arm,
            "target_arm_one_hot": arm_assignment_one_hot(self._target_arm).to(self.device),
            "basket_arm_one_hot": arm_assignment_one_hot(1 - self._target_arm).to(self.device),
            "basket_choice": self._basket_choice,
            "basket_one_hot": torch.nn.functional.one_hot(
                self._basket_choice, num_classes=2
            ).float(),
            "target_choice": self._target_choice,
            "target_one_hot": torch.nn.functional.one_hot(
                self._target_choice, num_classes=3
            ).float(),
            "target_ee_pose": target_ee,
            "basket_ee_pose": basket_ee,
            "basket_initial_z": self._basket_initial_z,
            "target_initial_z": self._target_initial_z,
            "basket_initial_pose": self._basket_initial_pose,
            "target_initial_pose": self._target_initial_pose,
            "target_contacts_table": table_contact,
            "target_contacts_basket": basket_contact,
            "success_clauses": clauses.as_tensor(),
            "official_success": clauses.all,
            "max_contact_penetration_m": max_penetration,
            "tactile": self._tactile,
            "tactile_valid": self._tactile_valid,
            **self._grasp.diagnostics(),
            "diverged": self._diverged,
            "rgb": self._rgb,
        })
        self._signals = state

    def describe_task(self) -> dict[str, object]:
        return {
            "condition": self.extension_condition.name,
            "refinement_evidence": self.extension_condition.refinement_evidence,
            "target_ids": EXPECTED_TARGET_IDS,
            "target_arm_randomized": True,
            "basket_arm": "opposite target arm",
            "tactile_valid": False,
            "grasp_stabilization": "explicit, release-aware, diagnostic-visible",
            "physics": self.backend.describe_physics(),
        }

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
