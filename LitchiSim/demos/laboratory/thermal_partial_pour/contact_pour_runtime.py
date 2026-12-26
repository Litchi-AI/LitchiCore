"""Two-way MuJoCo/O30 and Newton-MPM thermal pouring runtime.

MuJoCo is the sole authority for robot and source-cup rigid state.  Newton MPM
receives the measured cup boundary pose and returns liquid reaction impulse; the
corresponding COM wrench is applied during the next coupling interval.
"""
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from demos.food.newton_mpm_pour.scene import build as build_mpm_pour
from .grasp_runtime import DryGraspRuntime
from .scene import ThermalPourRuntime
from .visual import ArticulatedMeshOcclusion


def _impulse_to_com_wrench(linear_impulse, angular_impulse_world_origin,
                           com_world, dt_s):
    """Convert a world impulse/moment pair into a COM force/torque wrench."""
    dt_s = float(dt_s)
    linear = np.asarray(linear_impulse, dtype=np.float64)
    angular = np.asarray(angular_impulse_world_origin, dtype=np.float64)
    com = np.asarray(com_world, dtype=np.float64)
    if (dt_s <= 0.0 or linear.shape != (3,) or angular.shape != (3,)
            or com.shape != (3,) or not np.isfinite(np.r_[linear, angular, com, dt_s]).all()):
        raise ValueError('finite three-vectors and positive dt_s are required')
    force = linear / dt_s
    torque = angular / dt_s - np.cross(com, force)
    return np.r_[force, torque]


class ContactPourRuntime:
    """One physical contact-pour world with explicit staggered coupling."""

    def __init__(self, config, num_envs):
        self.config = deepcopy(config)
        self.num_envs = int(num_envs)
        if self.num_envs != 1:
            raise ValueError('ContactPourRuntime currently requires exactly one physical world')
        self.simulator_root = Path(__file__).resolve().parents[3]
        self.control_dt_s = float(config.get('coupling_dt_s', 1.0 / 60.0))
        if not np.isfinite(self.control_dt_s) or self.control_dt_s <= 0.0:
            raise ValueError('coupling_dt_s must be positive and finite')

        grasp_config = deepcopy(config['grasp'])
        grasp_config['control_dt_s'] = self.control_dt_s
        self.grasp = DryGraspRuntime(grasp_config, 1)
        self.action_size = self.grasp.action_size
        self.joint_names = tuple(self.grasp.joint_names)
        if len(self.joint_names) != 54 or len(set(self.joint_names)) != 54:
            self.close()
            raise ValueError("contact-pour runtime requires 54 uniquely named scalar joints")
        self.time_s = 0.0
        self.last_fluid_wrenches = {
            name: np.zeros(6, dtype=np.float64)
            for name in ('source', 'destination')
        }
        self.last_fluid_impulses = {
            name: np.zeros(6, dtype=np.float64)
            for name in ('source', 'destination')
        }
        self.last_impulse_sample_counts = {
            name: 0 for name in ('source', 'destination')
        }

        self.mpm_config = self._load_mpm_config(config)
        self._configure_mpm_from_rigid_state()
        self.mpm_setup = build_mpm_pour(self.mpm_config)
        self.mpm_readout = self.mpm_setup.runtime_backend
        if self.mpm_readout.thermal_sensor is None:
            self.close()
            raise ValueError('Contact pouring requires the MPM thermal sensor')
        self.thermal = ThermalPourRuntime(self.mpm_readout, self.mpm_config)
        # Cup walls and table already have analytic visibility in the wet scene.
        # Bind the independently articulated MuJoCo visuals at the same optical pose.
        rigid_scene = self.grasp.scene
        cup_bodies = {rigid_scene.objects["source_cup"], rigid_scene.objects["receiver_cup"]}
        self._robot_occlusion = ArticulatedMeshOcclusion(
            rigid_scene.visuals, cup_bodies, device=self.mpm_readout.model.device)
        self.thermal.mesh_occlusion = self._robot_occlusion
        self._initial_mpm_cup_pose = self._raw_cup_pose().copy()
        self._initial_mpm_destination_pose = self._raw_destination_pose().copy()
        self._assert_mpm_cup_poses(
            self._initial_mpm_cup_pose, self._initial_mpm_destination_pose
        )
        if self.thermal.sensor_profile is not None and self.thermal.sensor_profile.sample_hold:
            self._robot_occlusion.update_body_poses(self.grasp.snapshots()[0]["body_poses"])
            self.thermal.capture_due_sample()

    def _load_mpm_config(self, config):
        if 'mpm' in config:
            return deepcopy(config['mpm'])
        path = Path(config['mpm_config']).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        with path.open() as stream:
            return yaml.safe_load(stream)

    def _raw_cup_pose(self):
        data = self.grasp.data[0]
        return np.r_[data.xpos[self.grasp.cup_body],
                     data.xquat[self.grasp.cup_body][[1, 2, 3, 0]]]

    def _raw_destination_pose(self):
        data = self.grasp.data[0]
        return np.r_[data.xpos[self.grasp.receiver_body],
                     data.xquat[self.grasp.receiver_body][[1, 2, 3, 0]]]

    def _configure_mpm_from_rigid_state(self):
        cfg = self.mpm_config
        sim = cfg.setdefault('sim', {})
        sim['dt'] = self.control_dt_s
        cfg['mjcf'] = {'enabled': False, 'path': None}
        cfg.setdefault('robot', {})['enabled'] = False
        motion = cfg.setdefault('motion', {})
        motion_path = motion.get('path')
        if motion_path:
            path = Path(motion_path).expanduser()
            if not path.is_absolute():
                motion['path'] = str((self.simulator_root / path).resolve())
        pose = self._raw_cup_pose()
        source = cfg.setdefault('cups', {}).setdefault('source', {})
        source.update(dynamic=False, external_pose=True,
                      init_pos_zup=pose[:3].tolist(),
                      init_quat_xyzw=pose[3:].tolist())
        receiver_pose = self._raw_destination_pose()
        destination = cfg['cups'].setdefault('dest', {})
        destination.update(
            separate_collider=True,
            external_pose=True,
            pos_zup=receiver_pose[:3].tolist(),
            init_quat_xyzw=receiver_pose[3:].tolist(),
        )
        profile = self.config.get('thermal_profile')
        if profile is not None:
            profile_path = Path(profile['path']).expanduser()
            if not profile_path.is_absolute():
                profile_path = (Path.cwd() / profile_path).resolve()
            camera = cfg.setdefault('sensors', {}).setdefault('thermal_camera', {})
            camera['profile'] = {
                'path': str(profile_path),
                'apply_episode_noise': bool(profile.get('apply_episode_noise', True)),
                'fill_non_liquid': bool(profile.get('fill_non_liquid', True)),
                'seed': int(profile.get('seed', 0)),
            }

    def _assert_mpm_cup_poses(self, source_expected, destination_expected):
        state = self.mpm_readout.state().body_q.numpy()
        source_actual = state[self.mpm_readout.source_cup_body]
        destination_actual = state[self.mpm_readout.destination_cup_body]
        if not np.allclose(source_actual, source_expected, atol=2.0e-6):
            raise RuntimeError('MPM source boundary is not synchronized to the MuJoCo cup')
        if not np.allclose(
            destination_actual, destination_expected, atol=2.0e-6
        ):
            raise RuntimeError(
                'MPM destination boundary is not synchronized to the MuJoCo cup'
            )

    def _update_fluid_wrenches(self):
        coupling = self.mpm_readout.coupling_readout()
        data = self.grasp.data[0]
        for name, body in (
            ('source', self.grasp.cup_body),
            ('destination', self.grasp.receiver_body),
        ):
            row = coupling[name]
            linear = np.asarray(
                row['linear_impulse_world_ns'], dtype=np.float64
            )
            angular = np.asarray(
                row['angular_impulse_about_world_origin_nms'],
                dtype=np.float64,
            )
            self.last_fluid_wrenches[name] = _impulse_to_com_wrench(
                linear, angular, data.xipos[body].copy(), self.control_dt_s
            )
            self.last_fluid_impulses[name] = np.r_[linear, angular]
            self.last_impulse_sample_counts[name] = int(
                row['impulse_sample_count']
            )

    def reset(self, indices=None):
        if indices is not None:
            values = [indices] if np.isscalar(indices) else indices
            ids = np.asarray(values, dtype=np.int64).reshape(-1)
            if ids.size != 1 or ids[0] != 0:
                raise ValueError('the single contact-pour world has reset index 0')
        self.grasp.reset([0])
        pose = self._raw_cup_pose()
        destination_pose = self._raw_destination_pose()
        if not np.allclose(pose, self._initial_mpm_cup_pose, atol=2.0e-6):
            raise RuntimeError('physical pregrasp reset is not deterministic enough for MPM reset')
        if not np.allclose(
            destination_pose, self._initial_mpm_destination_pose, atol=2.0e-6
        ):
            raise RuntimeError(
                'physical receiver reset is not deterministic enough for MPM reset'
            )
        self.mpm_readout.reset()
        self.thermal.close()
        self.thermal = ThermalPourRuntime(self.mpm_readout, self.mpm_config)
        self.thermal.mesh_occlusion = self._robot_occlusion
        self.time_s = 0.0
        for value in self.last_fluid_wrenches.values():
            value.fill(0.0)
        for value in self.last_fluid_impulses.values():
            value.fill(0.0)
        for name in self.last_impulse_sample_counts:
            self.last_impulse_sample_counts[name] = 0
        self._assert_mpm_cup_poses(pose, destination_pose)
        return self.snapshots()

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (1, self.action_size) or not np.isfinite(actions).all():
            raise ValueError('Expected finite [1, action] commands')
        self.grasp.step(
            actions,
            self.last_fluid_wrenches['source'][None],
            self.last_fluid_wrenches['destination'][None],
        )
        cup_pose = self._raw_cup_pose()
        destination_pose = self._raw_destination_pose()
        self.mpm_setup.step(
            self.time_s,
            {
                'source_cup_pose': cup_pose,
                'destination_cup_pose': destination_pose,
            },
        )
        self.time_s += self.control_dt_s
        # Build/reset validates the pose bridge.  The scene writes each external
        # pose explicitly before every MPM substep, so repeating a full
        # body_q.numpy() audit here only synchronizes the RL hot path.
        self.thermal.update_metrics(self.time_s)
        self._update_fluid_wrenches()
        return self.snapshots()

    def snapshots(self):
        snapshot = self.grasp.snapshots()[0]
        self._robot_occlusion.update_body_poses(snapshot["body_poses"])
        thermal = self.thermal.observe()
        metrics = self.thermal.snapshot()
        metrics.update(
            scene_status='provided_robot_with_two_way_contact_mpm_coupling',
            controller='external_25d_cartesian_hand_command',
            robot_binding='supplied_dual_fr3_o30i_articulated_contact',
            trained_policy=False,
            robot_physics=(
                'MuJoCo articulated dynamics and two free cups; both measured cup '
                'poses drive distinct MPM boundaries and both next-interval fluid '
                'wrenches return to MuJoCo'
            ),
            omissions=['measured cup/fluid parameters', 'metric camera calibration',
                       'real-robot execution and task-completion evidence'],
        )
        arrays = self.thermal.cached_state_arrays()
        snapshot.update(
            joint_names=list(self.joint_names),
            thermal_c=thermal['temperature_c'],
            thermal_valid=thermal['valid'],
            thermal_depth_m=thermal['depth_m'],
            thermal_metadata=thermal['metadata'],
            mpm_source_cup_pose=arrays["source_pose_xyzw"].copy(),
            mpm_destination_cup_pose=arrays["destination_pose_xyzw"].copy(),
            fluid_reaction_impulse_world=
                self.last_fluid_impulses['source'].copy(),
            next_fluid_wrench_world=
                self.last_fluid_wrenches['source'].copy(),
            fluid_impulse_sample_count=
                self.last_impulse_sample_counts['source'],
            destination_fluid_reaction_impulse_world=
                self.last_fluid_impulses['destination'].copy(),
            next_destination_fluid_wrench_world=
                self.last_fluid_wrenches['destination'].copy(),
            destination_fluid_impulse_sample_count=
                self.last_impulse_sample_counts['destination'],
            particle_positions_world_m=arrays["positions_world_m"].copy(),
            particle_velocities_world_m_s=arrays["velocities_world_m_s"].copy(),
            particle_temperature_c=arrays["temperature_c"].copy(),
            particle_mass_kg=arrays["particle_mass_kg"].copy(),
            pour_metrics=metrics,
        )
        return [snapshot]

    def close(self):
        thermal = getattr(self, 'thermal', None)
        if thermal is not None:
            thermal.close()
        setup = getattr(self, 'mpm_setup', None)
        if setup is not None:
            setup.close()
        grasp = getattr(self, 'grasp', None)
        if grasp is not None:
            grasp.close()
