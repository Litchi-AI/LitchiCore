"""Two-filled-cup thermal MPM prototype with explicit privileged evaluation."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np
import warp as wp

from demos.food.newton_mpm_pour.scene import build as build_pour
from .config import resolve_camera_response, validate_cup_collision_exterior
from .task import Acceptance, CupGeometry, PourAccounting


def _camera_transform(position, target):
    position, target = np.asarray(position, dtype=float), np.asarray(target, dtype=float)
    forward = target-position
    if forward.shape != (3,) or not np.isfinite(forward).all() or np.linalg.norm(forward) < 1e-9:
        raise ValueError("camera position and target must define a finite direction")
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0., 0., 1.]))
    if np.linalg.norm(right) < 1e-9:
        raise ValueError("camera view cannot be parallel to the configured world up")
    right /= np.linalg.norm(right)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    transform[:3, 3] = position
    return transform


class ThermalPourRuntime:
    """Task diagnostic readout. Snapshot is privileged; observe is surface-only."""
    wall_response = None
    scene_radiance = None

    def __init__(self, readout, cfg, robot_motion=None):
        from litchisim.sensor.thermal import (
            ParticleThermalCamera,
            ThermalCameraConfig,
            ThermalObservationModel,
            ThermalSensorProfile,
        )

        self.readout = readout
        self.cfg = cfg
        self.time_s = 0.0
        self._robot_motion = robot_motion
        self._occluder_script = None
        self._occluder_frame = None
        self.feedback_enabled = cfg.get("robot", {}).get("control_mode", "scripted") == "feedback"
        self.policy_steps = robot_motion.control_steps if self.feedback_enabled else None
        self.geometry = None
        self.mesh_occlusion = None
        self._renderer = None
        self._render_snapshot = None
        self.robot_time_s = 0.0
        self.acceptance = Acceptance(**cfg["task"]["acceptance"])
        collision = cfg["cups"]["collision"]
        geometry = CupGeometry(**{name: collision[name] for name in CupGeometry.__dataclass_fields__})
        self.worlds = getattr(readout, "num_envs", 1)
        self.width = readout.source_particle_count + readout.destination_particle_count
        self.masses = readout.model.particle_mass[:self.width].numpy()
        self.accounting = PourAccounting(
            geometry, self.acceptance, source_count=readout.source_particle_count,
            masses_kg=self.masses, spill_height_m=float(cfg["task"]["spill_height_m"]),
        )
        self.initial_temperature = readout.thermal_sensor.temperature[:self.width].numpy().copy()
        destination_cfg = cfg["cups"]["dest"]
        destination_quaternion = destination_cfg.get(
            "init_quat_xyzw", (0.0, 0.0, 0.0, 1.0)
        )
        self.destination_pose = np.asarray(
            [*destination_cfg["pos_zup"], *destination_quaternion],
            dtype=np.float64,
        )
        self.external_destination_pose = bool(
            destination_cfg.get("external_pose", False)
        )
        camera_cfg = resolve_camera_response(cfg["sensors"]["thermal_camera"])
        self.camera_mount = camera_cfg.get(
            "mount", "right_hand" if robot_motion is not None else "fixed_world"
        )
        if self.camera_mount not in {"right_hand", "fixed_robot_body", "fixed_world"}:
            raise ValueError("thermal camera mount must be right_hand, fixed_robot_body or fixed_world")
        if self.camera_mount == "right_hand" and robot_motion is None:
            raise ValueError("right-hand thermal camera mount requires the supplied robot")
        self.camera_config = ThermalCameraConfig(**camera_cfg["intrinsics"])
        if robot_motion is not None:
            self.world_from_camera = robot_motion.camera_pose()
        elif self.camera_mount == "fixed_robot_body":
            fixed_rig = camera_cfg.get("fixed_rig")
            if not isinstance(fixed_rig, dict):
                raise ValueError(
                    "fixed_robot_body thermal camera requires fixed_rig"
                )
            from .camera_rig import FixedCameraRig
            self.world_from_camera = FixedCameraRig(
                fixed_rig, world_from_body=cfg.get("robot", {}).get("world_from_root")
            ).world_from_camera("thermal")
        else:
            self.world_from_camera = _camera_transform(
                camera_cfg["position"], camera_cfg["look_target"]
            )
        self.camera = ParticleThermalCamera(
            self.camera_config,
            world_from_camera=self.world_from_camera,
            device=readout.model.device,
        )
        self.sensor_profile = None
        self.observation_model = None
        profile_cfg = camera_cfg.get("profile")
        if profile_cfg is not None:
            if not isinstance(profile_cfg, dict) or not isinstance(profile_cfg.get("path"), str):
                raise ValueError("thermal camera profile requires a path")
            self.sensor_profile = ThermalSensorProfile.load(profile_cfg["path"])
            if self.sensor_profile.background_coefficients_c is not None and self.camera_mount == "right_hand":
                raise ValueError("a fixed-view thermal profile requires a stationary camera")
            expected = (
                self.sensor_profile.policy_height,
                self.sensor_profile.policy_width,
            )
            actual = (self.camera_config.height, self.camera_config.width)
            if actual != expected:
                raise ValueError(
                    f"thermal camera intrinsics resolution {actual} does not match "
                    f"profile policy resolution {expected}"
                )
            self.observation_model = ThermalObservationModel(
                self.sensor_profile,
                apply_episode_noise=profile_cfg.get("apply_episode_noise", True),
                fill_non_liquid=profile_cfg.get("fill_non_liquid", True),
                background_temperature_c=profile_cfg.get("background_temperature_c"),
                seed=profile_cfg.get("seed", 0),
            )
        room_shift = 0.0
        scene_prior = camera_cfg.get("scene_radiance")
        if scene_prior is not None:
            from .scene_radiance import SceneRadiance
            if self.observation_model is None or not self.observation_model.fill_non_liquid:
                raise ValueError("scene radiance requires a full-frame thermal profile")
            self.scene_radiance = SceneRadiance(scene_prior, self.camera_config, readout.model.device)
            room_shift = self.scene_radiance.ambient - float(scene_prior["ambient_c"])
        if camera_cfg.get("cup_wall_response") is not None:
            from .wall_observation import CupWallObservation
            if self.observation_model is None or not self.observation_model.fill_non_liquid:
                raise ValueError("cup-wall response requires a full-frame thermal profile")
            wall_settings = dict(camera_cfg["cup_wall_response"])
            wall_settings["ambient_c"] = float(wall_settings["ambient_c"]) + room_shift
            self.wall_response = CupWallObservation(wall_settings, geometry,
                self.observation_model.background_field_c + room_shift, readout.model.device)
        self._occluder_depth = wp.empty((self.camera_config.height, self.camera_config.width),
                                        dtype=wp.float32, device=readout.model.device)
        from .accounting_device import DevicePourAccounting
        self.device_accounting = DevicePourAccounting(
            self.accounting, device=readout.model.device, bodies=readout.state().body_q.size // self.worlds,
            worlds=self.worlds,
            source=readout.source_cup_body,
            destination=readout.destination_cup_body if self.external_destination_pose else -1,
            fixed_pose=self.destination_pose, wall=self.wall_response,
        )
        self._last_state_arrays = None
        self.update_metrics(0.0)
        if "coupling" in self.cfg:
            from .episode_reset import EpisodeReset
            self._reset_selected = EpisodeReset(self.readout, self.device_accounting)

    @property
    def robot_motion(self):
        """Materialize the scripted visual robot only for an explicit read."""
        motion = self._robot_motion
        if self._occluder_script is not None and motion.time_s != self.robot_time_s:
            motion.set_time(self.robot_time_s)
        return motion

    def prepare_occluders(self):
        """Stage rigid mesh poses at each exposure-eligible physics boundary."""
        from math import ceil

        dt = float(self.cfg["sim"]["dt"])
        sub_dt = dt / int(self.cfg["sim"]["substeps"])
        count = ceil(float(self.cfg["sim"]["duration"]) / dt)
        meshes = self.mesh_occlusion
        poses = np.empty((count + 1, len(meshes.names), 7), dtype=np.float32)
        try:
            for frame in range(count + 1):
                # As in update_metrics, the collider uses the last substep's
                # input time. Frame zero is also a possible exposure.
                end = (frame - 1) * dt + dt if frame else 0.0
                self.robot_time_s = max(0.0, end - sub_dt)
                self._update_sensor_geometry()
                for index, name in enumerate(meshes.names):
                    poses[frame, index] = self.geometry.meshes[name]["pose"]
        finally:
            self.robot_time_s = 0.0
            self._update_sensor_geometry()
        self._occluder_script = wp.array(poses, dtype=wp.transform, device=self.readout.model.device)
        self._occluder_frame = 0

    def state_arrays(self):
        """Copy privileged simulation state for diagnostic artifacts, never policy input."""
        state = self.readout.state()
        body_q = state.body_q[:self.device_accounting.bodies].numpy()
        destination_pose = (
            body_q[self.readout.destination_cup_body].copy()
            if self.external_destination_pose
            else self.destination_pose.copy()
        )
        arrays = {
            "positions_world_m": state.particle_q[:self.width].numpy().copy(),
            "velocities_world_m_s": state.particle_qd[:self.width].numpy().copy(),
            "temperature_c": self.readout.thermal_sensor.temperature[:self.width].numpy().copy(),
            "particle_mass_kg": self.masses.copy(),
            "origin_id": (~self.accounting.source_origin).astype(np.int32),
            "source_pose_xyzw": body_q[self.readout.source_cup_body].copy(),
            "destination_pose_xyzw": destination_pose,
        }
        if self.robot_motion is not None:
            arrays.update({"left_arm_q_rad": self.robot_motion.arm_q["left"].copy(),
                           "right_arm_q_rad": self.robot_motion.arm_q["right"].copy(),
                           "world_from_thermal_camera": self.robot_motion.camera_pose().copy()})
        return arrays

    def _destination_pose(self):
        if self.external_destination_pose:
            return self.readout.state().body_q.numpy()[
                self.readout.destination_cup_body
            ]
        return self.destination_pose

    def cached_state_arrays(self):
        """Materialize state on the first diagnostic read of a new step."""
        if self._last_state_arrays is None:
            self._last_state_arrays = self.state_arrays()
        return self._last_state_arrays

    def update_metrics(self, time_s):
        self.time_s = float(time_s)
        if self._robot_motion is not None:
            dt = float(self.cfg["sim"]["dt"])
            sub_dt = dt / int(self.cfg["sim"]["substeps"])
            self.robot_time_s = max(0., self.time_s-sub_dt)
            frame = round(self.time_s / dt)
            if (self._occluder_script is not None and 0 <= frame < self._occluder_script.shape[0]
                    and abs(frame * dt - self.time_s) < 1.e-10):
                self._occluder_frame = frame
            else:
                self._occluder_frame = None
                self._robot_motion.set_time(self.robot_time_s)
                self.world_from_camera = self._robot_motion.camera_pose()
        self._last_state_arrays = None
        state = self.readout.state()
        self.device_accounting.advance(
            self.time_s, state.body_q, state.particle_q, self.readout.thermal_sensor.temperature,
        )

    def snapshot(self):
        """JSON-safe evidence; calling this does not advance holding time or physics."""
        result = self.device_accounting.snapshots()[0]
        result.update({
            "schema": "litchisim.thermal_partial_pour.diagnostic/v1",
            "scene_status": "synthetic_unaligned",
            "controller": "scripted_kinematic_cup_motion",
            "robot_binding": "unbound_dual_franka_with_lingxin_hands",
            "trained_policy": False,
            "feedback_enabled": self.feedback_enabled,
            "acceptance": asdict(self.acceptance),
            "initial_source_mass_kg": self.accounting.initial_source_mass,
            "initial_destination_mass_kg": self.accounting.initial_destination_mass,
            "source_particle_count": self.readout.source_particle_count,
            "destination_particle_count": self.readout.destination_particle_count,
            "initial_source_temperature_c": float(self.initial_temperature[0]),
            "initial_destination_temperature_c": float(self.initial_temperature[-1]),
            "mpm_numerics": self.readout.numerical_diagnostics(),
            "thermal_model": "equal-mass particle advection and effective local diffusion",
            "thermal_transport": {
                "configured_effective_diffusivity_m2_s": float(
                    self.cfg["sensors"]["thermal"].get("diffusivity_m2_s", 5.0e-5)
                ),
                "integration_substeps_per_mpm_substep": int(
                    self.cfg["sensors"]["thermal"].get("integration_substeps", 1)
                ),
                "smoothing_length_m": float(
                    self.cfg["sensors"]["thermal"].get(
                        "smoothing_length",
                        2.0 * float(self.cfg["particles"].get("grid_spacing", 0.009)),
                    )
                ),
                "max_neighbors": int(
                    self.cfg["sensors"]["thermal"].get("max_neighbors", 128)
                ),
                "calibration_status": "provisional_unaligned_effective_transport",
            },
            "camera_model": (
                "episode-profiled hardware-shaped thermal observation over ideal particle surfaces"
                if self.observation_model is not None
                else "ideal opaque particle surfaces with analytic cup and table occlusion"
            ),
            "scene_radiance": self.scene_radiance is not None,
            "sensor_profile": (
                self.sensor_profile.metadata() if self.sensor_profile is not None else None
            ),
            "cup_wall_observation": ("one-way local wall heat response with effective broadband emissivity"
                                     if self.wall_response is not None else None),
            "omissions": ["robot control and grasps", "measured geometry and initial conditions",
                          "two-way cup-wall thermal exchange", "evaporation and radiometric calibration",
                          "learned policy and real-robot evaluation"],
        })
        if "coupling" in self.cfg:
            result.update(
                controller="torque_controlled_contact_grasp",
                robot_binding="Panda_Wuji2",
                feedback_enabled=True,
                robot_physics="free glass with a staggered MPM reaction and fixed receiver",
                grip=self.readout.hand_motion.report,
                worlds=self.worlds,
            )
            result["omissions"][0] = "measured grip calibration and stirrer motor dynamics"
        if self.robot_motion is not None:
            result.update({"scene_status": "provided_robot_with_provisional_scene",
                           "robot_binding": "supplied_dual_fr3_o30i_kinematic",
                           "controller": ("surface_feedback_robot_fk_attached_cup" if self.feedback_enabled
                                          else "scripted_robot_fk_attached_cup"),
                           "robot_motion": self.robot_motion.evidence(),
                           "motion_complete": (self.robot_motion.motion_complete() if self.feedback_enabled else
                                               self.time_s >= self.robot_motion.control.completion_time_s),
                           "camera_attachment": self.camera_mount,
                           "camera_model": (
                               "episode-profiled hardware-shaped thermal observation over ideal "
                               "particle surfaces with analytic/mesh occlusion"
                               if self.observation_model is not None else
                               "ideal opaque particle surfaces with analytic cups/table and "
                               "supplied robot/tool mesh occlusion"
                           ),
                           "robot_physics": "kinematic visualization and rigid tool attachment; articulated contact/dynamics unvalidated"})
            result["omissions"][0] = "learned robot control, dynamic grasping and articulated contact validation"
        return result

    def observe(self):
        """Explicit host observation boundary for existing CPU consumers."""
        reading=self.observe_device()
        if self.observation_model is not None:
            self.observation_model._device_observation.validate()
        result={key:value.numpy().copy() if key in {'temperature_c','depth_m','valid'} else value
                for key,value in reading.items()}
        result['metadata']['ideal_liquid_surface_valid_pixels']=int(np.count_nonzero(self._last_liquid_valid.numpy()))
        return result

    def capture_due_sample(self):
        """Acquire on the physics clock, independently of actor and recorder reads."""
        model = self.observation_model
        if model is not None and model.profile.sample_hold and model.device_sample_due(self.time_s):
            self.observe_device()

    def _project_surfaces(self):
        from .occlusion_device import RigidDepthDevice
        state=self.readout.state()
        if self._robot_motion is not None and self._occluder_frame is None:
            self._update_sensor_geometry()
            self.world_from_camera=self.robot_motion.camera_pose()
            self.camera.set_world_from_camera(self.world_from_camera)
        if not hasattr(self,'_rigid_depth_device'):
            self._rigid_depth_device=RigidDepthDevice(self.camera_config,self.cfg['cups']['collision'],
                self.cfg.get('scene',{}).get('table',{}),source=self.readout.source_cup_body,
                destination=self.readout.destination_cup_body,external_destination=self.external_destination_pose,
                destination_pose=self.destination_pose,device=self.readout.model.device,
                record_cup_hits=self.wall_response is not None or self.scene_radiance is not None)
        self._rigid_depth_device.update(state.body_q,self.world_from_camera,self._occluder_depth)
        if self.mesh_occlusion is not None:
            options = ({"surface_hits": (self.scene_radiance.hit_id, self.scene_radiance.hit_normal)}
                       if self.scene_radiance is not None else {})
            if self._occluder_frame is not None:
                options["device_poses"] = self._occluder_script[self._occluder_frame]
            self.mesh_occlusion.apply(
                self._occluder_depth, self.world_from_camera, self.camera_config, **options
            )
        reading = self.camera.update(
            state.particle_q[:self.width],
            self.readout.thermal_sensor.temperature[:self.width],
            occluder_depth_m=self._occluder_depth,
        )
        self._last_liquid_valid = reading.valid
        return reading

    def observe_device(self):
        """Return measurements and diagnostic depth for the same exposure."""
        model = self.observation_model
        held = model is not None and model.profile.sample_hold and not model.device_sample_due(self.time_s)
        reading = self.camera.reading if held else self._project_surfaces()
        profile_metadata = None
        if model is None:
            actor_temperature, actor_valid = reading.temperature_c, reading.valid
        else:
            visible_temperature, visible_samples = reading.temperature_c, reading.valid
            if self.wall_response is not None and not held:
                visible_temperature, visible_samples = self.wall_response.project(
                    reading, self._rigid_depth_device, self._occluder_depth, self.camera_config)
            if self.scene_radiance is not None and not held:
                visible_temperature, visible_samples = self.scene_radiance.project(
                    visible_temperature, visible_samples, self._rigid_depth_device, self._occluder_depth,
                    self.mesh_occlusion, self.world_from_camera, self.time_s)
            actor_temperature, actor_valid, profile_metadata = model.observe_device(
                visible_temperature, visible_samples, time_s=self.time_s)
        return {
            "temperature_c": actor_temperature,
            "depth_m": reading.depth_m,
            "valid": actor_valid,
            "metadata": {
                "time_s": self.time_s,
                "frame": "opencv_right_down_forward",
                "depth_definition": "optical_z_m",
                "surface_only": self.observation_model is None,
                "rigid_occlusion": (
                    "analytic_cups_table_and_actual_robot_tool_meshes"
                    if self.mesh_occlusion is not None
                    else "analytic_opaque_cups_and_table"
                ),
                "mount": self.camera_mount,
                "hardware_calibrated": False,
                "cup_wall_observation": self.wall_response is not None,
                "scene_radiance": self.scene_radiance is not None,
                "sensor_alignment": (
                    "episode_profiled_interface_timing_and_noise"
                    if self.observation_model is not None else "unverified"
                ),
                "sensor_profile_observation": profile_metadata,
                "ideal_liquid_surface_valid_pixels": None,
                "field_roles": {
                    "temperature_c": (
                        "profile-shaped apparent temperature; ideal liquid surfaces "
                        "plus declared non-liquid background prior"
                        if self.observation_model is not None else
                        "ideal segmented-liquid candidate observation; deployment unconfirmed"
                    ),
                    "valid": (
                        "finite sensor pixel validity; not liquid segmentation"
                        if self.observation_model is not None else
                        "perfect simulated liquid-surface mask; real segmentation pending"
                    ),
                    "depth_m": "simulation diagnostic only; not a declared policy input",
                },
                "invalid_pixel_value": 0.0,
                "world_from_camera": self.world_from_camera.tolist(),
                "intrinsics": asdict(self.camera_config),
            },
        }

    def hand_observations(self):
        """Live GPU proprioception and reduced diagnostics for every coupled world."""
        if "coupling" not in self.cfg:
            raise ValueError("hand observations require the stirred contact rig")
        p = self.readout
        hand = p.hand_motion
        return dict(
            ticks=hand.tick, qpos=hand.rigid.data.qpos, qvel=hand.rigid.data.qvel,
            contacts=hand.loads, reaction=p.reaction, mass_and_heat=self.device_accounting.sums,
            hold_since_s=self.device_accounting.since,
        )

    def set_action(self, action, mask=None):
        if "coupling" not in self.cfg:
            raise ValueError("absolute hand actions require the stirred contact rig")
        self.readout.hand_motion.set_action(action, mask)

    def reset(self, mask=None):
        """Reset the batch, or restart selected episodes on the running sensor clock."""
        if "coupling" not in self.cfg:
            raise ValueError("reset() requires the stirred contact rig")
        if mask is not None:
            self._reset_selected(mask)
            self._last_state_arrays = None
            return
        self.readout.reset()
        self.device_accounting.reset()
        self.update_metrics(0.)
        # The thermal exposure clock and sensor noise are episode-local. Reuse
        # the device buffers and replace the held image with the initial view.
        observation = getattr(self.observation_model, "_device_observation", None)
        if observation is not None:
            from litchisim.sensor.thermal.profile import ExposureClock
            observation.clock = ExposureClock(observation.clock.period_s)
            observation.frame.zero_()
            observation.error.zero_()
        self.capture_due_sample()

    def actor_observation(self):
        """Surface and proprioceptive allowlist, separate from privileged readouts."""
        if not self.feedback_enabled:
            raise ValueError("actor observations require explicit feedback mode")
        from .surface_policy import actor_observation
        return actor_observation(self.observe(), self.robot_motion.arm_q,
                                 self.robot_motion.last_action)

    def apply_action(self, time_s, inputs):
        """Validate step cadence and apply a feedback command before physics."""
        time_s = float(time_s)
        if not np.isfinite(time_s) or abs(time_s - self.time_s) > 1e-8:
            raise ValueError("physics steps must follow the current runtime time")
        if "coupling" in self.cfg:
            if inputs and (not isinstance(inputs, dict) or "action" not in inputs
                           or set(inputs) - {"action", "action_mask"}):
                raise ValueError("the stirred hand accepts action and an optional action_mask")
            return
        if not self.feedback_enabled:
            if inputs:
                raise ValueError("scripted diagnostic has no policy or robot action input yet")
            return
        if not isinstance(inputs, dict) or set(inputs) - {"action"}:
            raise ValueError("feedback step accepts only an action mapping")
        dt = float(self.cfg["sim"]["dt"])
        step_index = round(time_s / dt)
        if abs(step_index * dt - time_s) > 1e-8:
            raise ValueError("feedback physics time must align with dt")
        policy_boundary = step_index % self.policy_steps == 0
        if policy_boundary != ("action" in inputs):
            raise ValueError("one feedback action is required exactly at each policy boundary")
        if policy_boundary:
            self.robot_motion.queue_action(inputs["action"], time_s)

    def render_frame(self, *, width=960, height=720):
        """RGB diagnostic from actual mesh poses and simulated liquid particles."""
        from .visual import OffscreenSceneRenderer
        self._render_snapshot(self.geometry, self.time_s)
        if self._renderer is None:
            self._renderer = OffscreenSceneRenderer(self.geometry, self.cfg["render"]["camera"], width=width, height=height)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def build(cfg: dict):
    """Compose the existing pouring builder; all task vocabulary remains local."""
    cfg = deepcopy(cfg)
    validate_cup_collision_exterior(cfg["cups"]["collision"])
    if cfg.get("mjcf", {}).get("enabled", True):
        raise ValueError("prototype robot must remain disabled until the exact real model is bound")
    for field in ("exact_lemon_visual", "exact_sharpa_contact"):
        if cfg.get("robot", {}).get(field, {}).get("enabled", False):
            raise ValueError(f"robot.{field} cannot substitute for the user's Lingxin hands")
    if cfg["cups"]["source"].get("dynamic", False):
        raise ValueError("this prototype requires explicitly scripted kinematic cup motion")
    thermal = cfg["sensors"]["thermal"]
    if not thermal.get("enabled", False) or any(
        key not in thermal for key in ("source_temperature_c", "destination_temperature_c")
    ):
        raise ValueError("both initial cup temperatures and thermal transport must be configured")
    if not cfg.get("particles", {}).get("destination_fill"):
        raise ValueError("destination_fill is required for a two-prefilled-cup task")
    Acceptance(**cfg["task"]["acceptance"])
    control_mode = cfg.get("robot", {}).get("control_mode", "scripted")
    if control_mode not in {"scripted", "feedback"}:
        raise ValueError("robot.control_mode must be scripted or feedback")
    if control_mode == "feedback":
        if not cfg.get("robot", {}).get("enabled", False):
            raise ValueError("feedback mode requires the supplied robot")
        if "target_temperature_c" in cfg["robot"].get("surface_policy", {}):
            raise ValueError("surface policy target must come from frozen task acceptance")
    robot_motion = None
    robot = None
    if cfg.get("robot", {}).get("enabled", False):
        from .robot import BartenderRobot
        from .robot_motion import RobotPourMotion
        if np.any(np.asarray(cfg.get("motion", {}).get("offset_zup", [0.,0.,0.])) != 0):
            raise ValueError("robot-attached motion is already world-frame; motion.offset_zup must be zero")
        robot = BartenderRobot(cfg["robot"]["asset_root"], world_from_root=cfg["robot"].get("world_from_root"))
        if control_mode == "feedback":
            from .feedback_motion import FeedbackRobotPourMotion
            robot_motion = FeedbackRobotPourMotion(robot, cfg)
        else:
            robot_motion = RobotPourMotion(robot, cfg)
    if "coupling" in cfg:
        if robot_motion is not None:
            raise ValueError("the stirred hand and bartender robot are separate rigs")
        from .stirred import StirredPour
        from litchisim.engine.backend.custom.device import cuda_device
        with wp.ScopedDevice(cuda_device(cfg["sim"].get("device", wp.get_device()))):
            setup = build_pour(cfg, live_hand=StirredPour(cfg))
    else:
        setup = build_pour(cfg, motion=robot_motion)
    runtime = ThermalPourRuntime(setup.runtime_backend, cfg, robot_motion)

    from litchisim.engine.frontend.base import Frontend
    from .visual import thermal_preview

    preview_range = cfg["sensors"]["thermal_camera"].get("display_range_c")
    if preview_range is not None:
        limits = np.asarray(preview_range, dtype=float)
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError("thermal camera display_range_c requires two increasing Celsius values")

    def register(fe):
        setup.register(fe)
        if preview_range is not None:
            fe.add_image("thermal_camera/apparent_temperature", visible=True)
        if robot is not None:
            robot.register(fe)
            if runtime.camera_mount == "right_hand":
                import trimesh
                # Tool dimensions are explicit unmeasured priors in the optical frame.
                for name, part in cfg["robot"]["thermal_gun_visual"].items():
                    mesh = trimesh.creation.box(extents=part["size_m"])
                    mesh.apply_translation(part["center_camera_m"])
                    fe.add_mesh(
                        "thermal_gun_" + name,
                        np.asarray(mesh.vertices),
                        np.asarray(mesh.faces),
                        color=tuple(part["color"]),
                        solid=True,
                    )

    def snapshot(fe, t):
        setup.snapshot(fe, t)
        if preview_range is not None and type(fe).update_image is not Frontend.update_image:
            sample = runtime.observe_device()
            fe.update_image("thermal_camera/apparent_temperature",
                            thermal_preview(sample["temperature_c"].numpy(), sample["valid"].numpy(), limits))
        if robot_motion is not None:
            robot_motion.set_time(runtime.robot_time_s)
            robot.snapshot(fe)
            if runtime.camera_mount == "right_hand":
                camera = robot_motion.camera_pose()
                from scipy.spatial.transform import Rotation
                for name in cfg["robot"]["thermal_gun_visual"]:
                    fe.update_pose(
                        "thermal_gun_" + name, camera[:3, 3],
                        Rotation.from_matrix(camera[:3, :3]).as_quat(),
                    )
        # The physics source pose is authoritative, including its last substep time.
        source = setup.runtime_backend.source_cup_body
        source_pose = setup.runtime_backend.state().body_q[source:source + 1].numpy()[0]
        fe.update_pose("source_cup", source_pose[:3], source_pose[3:])

    from .visual import GeometrySink, MeshOcclusion
    def update_sensor_geometry():
        # Only prescribed robot/tool poses are needed for rigid occlusion.
        # Updating the display's liquid cloud would copy the physical state.
        robot_motion.set_time(runtime.robot_time_s)
        robot.snapshot(runtime.geometry)
        if runtime.camera_mount == 'right_hand':
            camera=robot_motion.camera_pose()
            from scipy.spatial.transform import Rotation
            for name in cfg['robot']['thermal_gun_visual']:
                runtime.geometry.update_pose('thermal_gun_'+name,camera[:3,3],
                    Rotation.from_matrix(camera[:3,:3]).as_quat())

    runtime._update_sensor_geometry=update_sensor_geometry
    runtime.geometry = GeometrySink()
    runtime._render_snapshot = snapshot
    register(runtime.geometry)
    snapshot(runtime.geometry, 0.)
    if robot is not None:
        runtime.mesh_occlusion = MeshOcclusion(runtime.geometry, device=setup.runtime_backend.model.device)
        if control_mode == "scripted" and runtime.camera_mount == "fixed_robot_body":
            runtime.prepare_occluders()
    runtime.capture_due_sample()

    def step(t, inputs):
        runtime.apply_action(t, inputs)
        setup.step(t, inputs if "coupling" in cfg else {})
        runtime.update_metrics(t+setup.dt)
        runtime.capture_due_sample()

    def verify():
        setup.verify()
        runtime.device_accounting.validate()
        if "coupling" in cfg:
            # The common pour check measures the fraction of particles in
            # the receiver. Every particle in this scene has equal mass.
            totals = runtime.device_accounting.sums.numpy()
            captured = (totals[:, 1] + totals[:, 5]) / runtime.masses.sum(dtype=np.float64)
            minimum = float(cfg.get("verification", {}).get("min_destination_fraction", 0.35))
            if np.any(captured < minimum):
                raise RuntimeError("destination captured less than the required particle fraction")
        state = runtime.state_arrays()
        if not np.isfinite(state["temperature_c"]).all():
            raise RuntimeError("thermal_partial_pour produced nonfinite temperature")
        # Physics validation is separate from goal success, which is evidence in snapshot().
        if thermal.get("cooling_rate_per_s", 0.) == 0.:
            initial = float(np.dot(runtime.masses, runtime.initial_temperature))
            current = float(np.dot(runtime.masses, state["temperature_c"]))
            if not np.isclose(initial, current, rtol=1e-4, atol=1e-6):
                raise RuntimeError("closed equal-mass thermal transport failed heat-content conservation")

    def close():
        try:
            runtime.close()
        finally:
            setup.close()

    return replace(setup, step=step, register=register, snapshot=snapshot, verify=verify,
                   close=close, runtime_backend=runtime)
