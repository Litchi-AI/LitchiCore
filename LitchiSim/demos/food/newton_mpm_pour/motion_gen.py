"""Pour-demo CuRobo adapter for its legacy dual-arm joint layout.

Wraps ``curobo.wrap.reacher.MotionGen`` to plan collision-aware, time-optimal
joint-space trajectories for the dual-Franka robot and expose them as numpy
arrays that scene.py can step through frame-by-frame.

Joint-space layout
------------------
CuRobo sees the arm as **14 DOFs** (left 7 + right 7).  Newton's full robot
state has **56 DOFs** (each arm is 7, followed by 21 hand/finger DOFs):

    Newton idx   Meaning
    ---------   -------
    0 – 6       left  arm  joints 1-7   (curobo idx 0-6)
    7 – 27      left  hand finger joints            (zeroed / from template)
    28 – 34     right arm  joints 1-7   (curobo idx 7-13)
    35 – 55     right hand finger joints            (zeroed / from template)

The static helpers :meth:`q56_to_q14` and :meth:`q14_to_q56` handle the
conversion in both directions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from loguru import logger


class CuroboMotionGen:
    """Plan smooth, collision-aware trajectories with CuRobo MotionGen.

    After construction (which includes an optional JIT warmup) call:

    * :meth:`plan_to_pose`   — reach a Cartesian target with the EE
    * :meth:`plan_to_config` — reach a joint-space target

    Both return a ``(T, 14)`` float32 numpy array that the caller can replay
    step-by-step, or ``None`` on planning failure.
    """

    # -----------------------------------------------------------------
    # Newton 56-DOF ↔ curobo 14-DOF mapping
    # -----------------------------------------------------------------
    _C14_LEFT  = slice(0,  7)   # curobo   left  arm
    _C14_RIGHT = slice(7,  14)  # curobo   right arm
    _N56_LEFT  = slice(0,  7)   # Newton   left  arm  (robot-space, before hand)
    _N56_RIGHT = slice(28, 35)  # Newton   right arm  (robot-space, after left hand)

    def __init__(
        self,
        robot_cfg_path: str | Path,
        *,
        ee_link: str = "L_hand_base_link",
        ee_tcp_offset: tuple[float, float, float] | None = None,
        time_dilation_factor: float = 0.5,
        interpolation_dt: float = 0.02,
        num_ik_seeds: int = 32,
        num_trajopt_seeds: int = 4,
        warmup: bool = True,
        obstacle_meshes: list[dict] | None = None,
    ) -> None:
        """
        Args:
            robot_cfg_path: Path to the curobo robot YAML.
            ee_link: End-effector link name for Cartesian planning.  Must exist
                in the URDF.  Left-arm options: ``"L_hand_base_link"`` (hand
                mount, default) or ``"left_fr3v2_link7"`` (bare wrist).
                Right-arm: ``"R_hand_base_link"`` / ``"right_fr3v2_link7"``.
            ee_tcp_offset: Optional ``(x, y, z)`` offset **in the ee_link's
                local frame** that defines a virtual TCP.  When provided, a
                fixed child link ``<ee_link>_tcp`` is added via curobo's
                ``extra_links`` and used as the actual planning EE.  For
                ``L_hand_base_link`` the palm opens in the **+Z** direction
                (fingers at Z≈0.057 m), so e.g. ``(0, 0, 0.08)`` places the
                TCP 8 cm in front of the palm centre.
            time_dilation_factor: Scale < 1.0 slows the trajectory (time is
                stretched); > 1.0 speeds it up.  Applied per plan call via
                ``MotionGenPlanConfig.time_dilation_factor``.
            interpolation_dt: Time step (s) for the interpolated output trajectory.
            num_ik_seeds: Number of IK seeds (more → more robust, slower).
            num_trajopt_seeds: Number of trajectory-opt seeds per planning call.
            warmup: Pre-compile CUDA kernels at construction time (recommended).
            obstacle_meshes: Optional list of mesh obstacles to register in the
                curobo world model.  Each entry is a dict with keys:

                    ``name``     – unique string identifier (used for
                                   :meth:`update_obstacle_pose`)
                    ``vertices`` – ``(N, 3)`` float array or nested list
                    ``faces``    – flat or ``(M, 3)`` int array/list
                    ``pose``     – ``[x, y, z, qw, qx, qy, qz]`` world-frame
                                   pose of the mesh local frame at construction
                                   time

                The poses can be updated later via :meth:`update_obstacle_pose`
                without rebuilding the collision checker (safe with CUDA graphs).
        """
        import torch
        from curobo.geom.sdf.world import WorldConfig
        from curobo.geom.types import Cuboid
        from curobo.geom.types import Mesh as CuroboMesh
        from curobo.types.base import TensorDeviceType
        from curobo.types.math import Pose
        from curobo.types.state import JointState
        from curobo.util_file import load_yaml
        from curobo.wrap.reacher.motion_gen import (
            MotionGen,
            MotionGenConfig,
            MotionGenPlanConfig,
        )

        self._torch = torch
        self._Pose = Pose
        self._JointState = JointState
        self._MotionGenPlanConfig = MotionGenPlanConfig
        self._time_dilation_factor = float(time_dilation_factor)

        # ---- resolve paths in the external robot YAML ----
        cfg_path = Path(robot_cfg_path).expanduser().resolve()
        bundle_dir = cfg_path.parent
        cfg_raw = load_yaml(str(cfg_path))

        kin = cfg_raw["robot_cfg"]["kinematics"]
        # urdf_path and collision_spheres are relative to the bundle directory
        if isinstance(kin.get("urdf_path"), str) and not Path(kin["urdf_path"]).is_absolute():
            kin["urdf_path"] = str(bundle_dir / kin["urdf_path"])
        if isinstance(kin.get("collision_spheres"), str) and not Path(
            kin["collision_spheres"]
        ).is_absolute():
            kin["collision_spheres"] = str(bundle_dir / kin["collision_spheres"])
        # asset_root_path must point at the directory that holds the mesh files
        kin["asset_root_path"] = str(bundle_dir)

        # ---- patch link names: the YAML may reference *_hand_tcp links that
        #      don't exist in this URDF; override them with the actual EE link
        #      supplied by the caller so curobo can build the kinematic chain. ----

        # If a TCP offset is requested, inject a virtual child link via
        # extra_links and plan to that link instead of ee_link directly.
        if ee_tcp_offset is not None:
            tcp_link_name = f"{ee_link}_tcp"
            ox, oy, oz = ee_tcp_offset
            # fixed_transform format: [x, y, z, qw, qx, qy, qz]
            # extra_links may be None (YAML: `extra_links: null`) or absent.
            if not isinstance(kin.get("extra_links"), dict):
                kin["extra_links"] = {}
            kin["extra_links"][tcp_link_name] = {
                "link_name": tcp_link_name,
                "joint_name": f"{tcp_link_name}_joint",
                "joint_type": "FIXED",
                "fixed_transform": [ox, oy, oz, 1.0, 0.0, 0.0, 0.0],
                "parent_link_name": ee_link,
            }
            planning_ee = tcp_link_name
            logger.info(
                "CuroboMotionGen: virtual TCP '{}' added at offset ({:.3f}, {:.3f}, {:.3f})"
                " from '{}'",
                tcp_link_name, ox, oy, oz, ee_link,
            )
        else:
            planning_ee = ee_link

        kin["ee_link"] = planning_ee
        # link_names: extra frames curobo tracks.  Use only the planning EE.
        kin["link_names"] = [planning_ee]

        # ---- clear lock_joints: the YAML locks finger joints, but when
        #      ee_link is the hand-mount (L_hand_base_link / R_hand_base_link)
        #      the kinematic chain ends there — finger joints are downstream
        #      branches not in the chain, so curobo cannot find them and raises
        #      a KeyError.  We are only planning arm motion, so no joints need
        #      to be locked. ----
        kin["lock_joints"] = {}

        # ---- build world model ----
        # Always include a floor cuboid so the collision checker has at least
        # one primitive obstacle (empty WorldConfig raises "no obstacles" error).
        # The floor is placed 10 m below the robot base so it never interferes.
        floor = Cuboid(
            name="ground_plane",
            pose=[0.0, 0.0, -10.0, 1.0, 0.0, 0.0, 0.0],
            dims=[100.0, 100.0, 0.02],
        )
        # Optional mesh obstacles (e.g. the target cup).
        _mesh_obs = []
        if obstacle_meshes:
            for _om in obstacle_meshes:
                _verts = np.asarray(_om["vertices"], dtype=np.float32).tolist()
                _faces = np.asarray(_om["faces"], dtype=np.int32).flatten().tolist()
                _mesh_obs.append(CuroboMesh(
                    name=_om["name"],
                    vertices=_verts,
                    faces=_faces,
                    pose=list(_om["pose"]),
                ))
            logger.info(
                "CuroboMotionGen: {} mesh obstacle(s): {}",
                len(_mesh_obs), [m.name for m in _mesh_obs],
            )
        world_model = WorldConfig(
            cuboid=[floor],
            mesh=_mesh_obs if _mesh_obs else None,
        )

        # ---- build MotionGen ----
        tensor_args = TensorDeviceType()
        mg_cfg = MotionGenConfig.load_from_robot_config(
            cfg_raw,
            world_model=world_model,
            tensor_args=tensor_args,
            num_ik_seeds=num_ik_seeds,
            num_trajopt_seeds=num_trajopt_seeds,
            interpolation_dt=interpolation_dt,
            ee_link_name=planning_ee,
        )
        self._mg = MotionGen(mg_cfg)
        self._tensor_args = tensor_args
        self._interp_dt = interpolation_dt

        # Joint names from cspace section (needed for JointState)
        self._joint_names: list[str] = list(
            cfg_raw["robot_cfg"]["kinematics"]["cspace"]["joint_names"]
        )

        # Cache joint position limits for start-state clamping.
        # action_bound_lows/highs are (n_dof,) tensors on the rollout_fn.
        rf = self._mg.rollout_fn
        self._q_lo: np.ndarray = rf.action_bound_lows.cpu().numpy().flatten()
        self._q_hi: np.ndarray = rf.action_bound_highs.cpu().numpy().flatten()
        logger.debug(
            "CuroboMotionGen: joint limits lo={} hi={}", self._q_lo.tolist(), self._q_hi.tolist()
        )

        if warmup:
            logger.info("CuroboMotionGen: compiling CUDA kernels (warmup) …")
            self._mg.warmup(enable_graph=True, warmup_js_trajopt=True)
            logger.info("CuroboMotionGen: warmup complete")

        logger.info(
            "CuroboMotionGen: ee={} joints={} interp_dt={}s",
            ee_link, self._joint_names, interpolation_dt,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _clamp_q14(self, q14: np.ndarray) -> np.ndarray:
        """Clamp joint angles to curobo's position limits.

        Newton initialises all joints at zero, but several joints on the
        Franka FR3 have limits that exclude 0 (e.g. joint4 ``[-3.08, -0.12]``,
        joint6 ``[0.44, 4.62]``).  Passing an out-of-limits start state causes
        ``INVALID_START_STATE_JOINT_LIMITS``; clamping to the nearest feasible
        value lets planning proceed from the actual rest configuration.
        """
        return np.clip(np.asarray(q14, dtype=np.float32), self._q_lo, self._q_hi)

    def update_obstacle_pose(
        self,
        name: str,
        pos_zup: np.ndarray,
        quat_xyzw: np.ndarray,
    ) -> None:
        """Update the world-frame pose of a named obstacle (mesh or cuboid).

        Call before each re-plan to keep the world model synchronised with the
        simulation state.  The update is performed in-place on GPU tensors and
        is safe to call inside a CUDA-graph-captured planning loop.

        Args:
            name: Obstacle name as passed to the ``obstacle_meshes`` list at
                construction time.
            pos_zup: World-frame position ``(3,)`` in Z-up metres.
            quat_xyzw: World-frame orientation quaternion ``(4,)`` in
                ``[x, y, z, w]`` convention.
        """
        torch = self._torch
        dev = self._tensor_args.device
        pos_t = torch.tensor(
            np.asarray(pos_zup, dtype=np.float32), dtype=torch.float32, device=dev
        ).unsqueeze(0)
        # CuRobo Pose is an external wxyz boundary.
        quat_t = torch.tensor(
            np.asarray(quat_xyzw, dtype=np.float32)[[3, 0, 1, 2]],
            dtype=torch.float32,
            device=dev,
        ).unsqueeze(0)
        new_pose = self._Pose(position=pos_t, quaternion=quat_t, normalize_rotation=False)
        self._mg.world_coll_checker.update_obstacle_pose(name=name, w_obj_pose=new_pose)

    def plan_to_pose(
        self,
        start_q14: np.ndarray,
        goal_pos: np.ndarray,
        goal_quat_xyzw: np.ndarray | None = None,
        *,
        max_attempts: int = 4,
    ) -> np.ndarray | None:
        """Plan a smooth trajectory to a Cartesian EE goal.

        Args:
            start_q14: Current joint angles ``(14,)`` — left arm [0:7], right [7:14].
            goal_pos: Target EE position ``(3,)`` in world Z-up frame.
            goal_quat_xyzw: Target orientation ``(4,)`` *xyzw*, or ``None`` to
                leave orientation unconstrained (identity is used internally but
                the rotation cost is negligible at default weight).
            max_attempts: Number of re-planning attempts before giving up.

        Returns:
            ``(T, 14)`` float32 joint positions at ``interpolation_dt`` spacing,
            or ``None`` on failure.
        """
        torch = self._torch
        dev = self._tensor_args.device

        start = self._JointState.from_numpy(
            joint_names=self._joint_names,
            position=self._clamp_q14(start_q14).reshape(1, -1),
        )
        pos_t = torch.tensor(goal_pos, dtype=torch.float32, device=dev).unsqueeze(0)
        if goal_quat_xyzw is not None:
            q_t = torch.tensor(
                np.asarray(goal_quat_xyzw)[[3, 0, 1, 2]],
                dtype=torch.float32,
                device=dev,
            ).unsqueeze(0)
        else:
            # Identity quaternion — position-only goal
            q_t = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=dev).unsqueeze(0)

        goal = self._Pose(position=pos_t, quaternion=q_t, normalize_rotation=True)
        result = self._mg.plan_single(
            start,
            goal,
            self._MotionGenPlanConfig(
                max_attempts=max_attempts,
                enable_finetune_trajopt=True,
                time_dilation_factor=self._time_dilation_factor,
            ),
        )
        return self._extract_traj(result, "plan_to_pose")

    def plan_to_config(
        self,
        start_q14: np.ndarray,
        goal_q14: np.ndarray,
        *,
        max_attempts: int = 4,
    ) -> np.ndarray | None:
        """Plan a joint-space trajectory from start to goal joint angles.

        Args:
            start_q14: Start joint angles ``(14,)``.
            goal_q14: Goal  joint angles ``(14,)``.
            max_attempts: Number of re-planning attempts before giving up.

        Returns:
            ``(T, 14)`` float32 joint positions, or ``None`` on failure.
        """
        start = self._JointState.from_numpy(
            joint_names=self._joint_names,
            position=self._clamp_q14(start_q14).reshape(1, -1),
        )
        goal = self._JointState.from_numpy(
            joint_names=self._joint_names,
            position=self._clamp_q14(goal_q14).reshape(1, -1),
        )
        result = self._mg.plan_single_js(
            start,
            goal,
            self._MotionGenPlanConfig(
                max_attempts=max_attempts,
                enable_finetune_trajopt=True,
                time_dilation_factor=self._time_dilation_factor,
            ),
        )
        return self._extract_traj(result, "plan_to_config")

    # ------------------------------------------------------------------
    # 14-DOF ↔ 56-DOF conversion helpers
    # ------------------------------------------------------------------

    @staticmethod
    def q56_to_q14(q56: np.ndarray) -> np.ndarray:
        """Extract the 14 arm joints from a 56-DOF Newton robot joint_q.

        Args:
            q56: Newton robot-space joint vector ``(56,)`` (NOT the full joint_q
                 which starts with the cup free-joint; pass
                 ``joint_q[robot_offset : robot_offset+56]``).

        Returns:
            ``(14,)`` float32 — left arm [0:7], right arm [7:14].
        """
        q14 = np.empty(14, dtype=np.float32)
        q14[CuroboMotionGen._C14_LEFT]  = q56[CuroboMotionGen._N56_LEFT]
        q14[CuroboMotionGen._C14_RIGHT] = q56[CuroboMotionGen._N56_RIGHT]
        return q14

    @staticmethod
    def q14_to_q56(q14: np.ndarray, q56_template: np.ndarray) -> np.ndarray:
        """Inject 14 arm joints into a 56-DOF Newton robot joint_q.

        Finger/hand DOFs are taken from *q56_template* (unchanged).

        Args:
            q14: New arm joint angles ``(14,)``.
            q56_template: Current full 56-DOF vector to copy finger state from.

        Returns:
            New ``(56,)`` float32 Newton robot joint_q.
        """
        q56 = q56_template.copy()
        q56[CuroboMotionGen._N56_LEFT]  = q14[CuroboMotionGen._C14_LEFT]
        q56[CuroboMotionGen._N56_RIGHT] = q14[CuroboMotionGen._C14_RIGHT]
        return q56

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_traj(self, result, caller: str) -> np.ndarray | None:
        """Pull the joint position trajectory out of a MotionGenResult."""
        if result.success is None or not result.success.any():
            logger.warning("CuroboMotionGen.{}: planning failed ({})", caller, result.status)
            return None
        traj = result.interpolated_plan
        if traj is None:
            traj = result.optimized_plan
        if traj is None:
            logger.warning("CuroboMotionGen.{}: no trajectory in result", caller)
            return None
        arr = traj.position.cpu().numpy().astype(np.float32)
        # Handle batch dimension: result may be (1, T, 14) or (T, 14)
        if arr.ndim == 3:
            arr = arr[0]
        logger.info("CuroboMotionGen.{}: {} steps ({:.2f}s)", caller, len(arr),
                    len(arr) * self._interp_dt)
        return arr
