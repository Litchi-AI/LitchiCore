"""Task-owned Newton physics for a floating Sharpa hand and articulated scissors.

Ported from the regrind (IsaacLab) dexterous stack: a free-floating SharpaWave right
hand (22 actuated finger DoFs) manipulates articulated scissors on a table, tracking a
retargeted human demonstration. This module owns only the task's physics assembly: one replicated
Newton world per env, position-drive finger joints, an SE(3) impedance target on the
hand base, and batched state readback as torch tensors. The task layer chooses targets;
task clocks, observations, rewards, curricula, and learning-library integration
deliberately live outside this module.

Conventions: SI units, Z-up, and Newton-native ``xyzw`` quaternions on every
runtime-facing state and command surface. External trajectory formats are converted
before they reach this backend.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import warp as wp

import newton

# Per-world layout (hand URDF then scissors URDF, fixed joints collapsed):
#   coords: hand free [0:7) fingers [7:29) scissors free [29:36) scissors joint [36]
#   dofs:   hand free [0:6) fingers [6:28) scissors free [28:34) scissors joint [34]
# Free-joint coords are (x, y, z, qx, qy, qz, qw); free-joint dofs are
# (vx, vy, vz, wx, wy, wz).
HAND_NUM_JOINTS = 22
COORDS_PER_WORLD = 37
DOFS_PER_WORLD = 35

# MJWarp 3.11 uses the contact allocation as its broadphase-pair scratch capacity.
# Its convex narrowphase does not clamp the broadphase counter to that capacity, so
# an overflow becomes an out-of-bounds read instead of a recoverable contact overflow.
# The current 58 collision geoms produce 1,183 prefiltered pairs per world; keep one
# aligned spare slot and validate the assumption below after model conversion.
MJWARP_NCONMAX_PER_WORLD = 1184

# Finger joints in URDF order — identical to regrind's ACTUATED_JOINT_NAMES and to the
# column order of the retargeted trajectory's `robot_joints`.
ACTUATED_JOINT_NAMES = [
    "right_thumb_CMC_FE", "right_thumb_CMC_AA", "right_thumb_MCP_FE", "right_thumb_MCP_AA", "right_thumb_IP",
    "right_index_MCP_FE", "right_index_MCP_AA", "right_index_PIP", "right_index_DIP",
    "right_middle_MCP_FE", "right_middle_MCP_AA", "right_middle_PIP", "right_middle_DIP",
    "right_ring_MCP_FE", "right_ring_MCP_AA", "right_ring_PIP", "right_ring_DIP",
    "right_pinky_CMC", "right_pinky_MCP_FE", "right_pinky_MCP_AA", "right_pinky_PIP", "right_pinky_DIP",
]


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
    """Rotate vectors by Newton-native ``xyzw`` quaternions."""

    xyz, w = q[..., 0:3], q[..., 3:4]
    cross = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * cross + torch.cross(xyz, cross, dim=-1)

def _fingertip_offsets(urdf_path) -> dict[str, tuple[list[float], list[float]]]:
    """Compose the DP->fingertip fixed-joint chain from the URDF, per finger.

    Returns finger -> (position, xyzw quaternion) in the DP link frame. The vendor
    URDF chains DP -> elastomer -> fingertip with pure-translation fixed joints, but
    rotations are composed anyway for safety.
    """
    import xml.etree.ElementTree as ET

    from scipy.spatial.transform import Rotation as R

    root = ET.parse(str(urdf_path)).getroot()
    joints = {}
    for j in root.findall("joint"):
        if j.get("type") != "fixed":
            continue
        parent = j.find("parent").get("link")
        child = j.find("child").get("link")
        origin = j.find("origin")
        xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
        rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
        joints[child] = (parent, xyz, rpy)

    out = {}
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        link = f"right_{finger}_fingertip"
        chain = []
        while link != f"right_{finger}_DP":
            parent, xyz, rpy = joints[link]
            chain.append((xyz, rpy))
            link = parent
        # Compose T_DP->tip = T1 ∘ T2 ∘ ... (chain was collected child-to-parent).
        pos_acc, rot_acc = [0.0, 0.0, 0.0], R.identity()
        for xyz, rpy in reversed(chain):
            step_rot = R.from_euler("xyz", rpy)
            pos_acc = (rot_acc.apply(xyz) + pos_acc).tolist()
            rot_acc = rot_acc * step_rot
        q = rot_acc.as_quat()  # xyzw
        out[finger] = (pos_acc, q.tolist())
    return out


class ScissorsManipulationBackend:
    """Replicated Newton worlds: floating Sharpa hand + articulated scissors + table."""

    def __init__(
        self,
        *,
        num_envs: int,
        device: str,
        asset_dir: str | Path,
        physics_dt: float = 1.0 / 120.0,
        substeps: int = 2,
        table_top_z: float = 0.952,
        table_size: tuple[float, float, float] = (0.7, 0.7, 0.4),
        hand_gravity_compensation: bool = True,
        use_cuda_graph: bool = True,
        startup_randomization: bool = True,
    ) -> None:
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        asset_dir = Path(asset_dir)
        self.num_envs = int(num_envs)
        self.device = wp.get_device(device)
        self.torch_device = torch.device(str(self.device))
        self.physics_dt = float(physics_dt)
        self.substeps = int(substeps)
        self._sub_dt = self.physics_dt / self.substeps
        self._hand_gravity_compensation = bool(hand_gravity_compensation)
        self.startup_randomization = bool(startup_randomization)

        env = newton.ModelBuilder(up_axis=newton.Axis.Z)
        # The hand loads from the vendor MJCF: its actuator gains, armature and joint
        # friction are calibrated by Sharpa against the real robot, which is what keeps
        # the contact-rich grasp numerically stable (hand-tuned URDF gains diverged).
        # Fixed-joint bodies (elastomer/fingertip annotations) are merged at finalize();
        # fingertip positions are recovered from the DP body poses plus the URDF
        # fixed-joint offsets (see _fingertip_offsets).
        hand_urdf = asset_dir / "right_sharpa_wave" / "right_sharpa_wave_retarget.urdf"
        env.add_mjcf(
            str(asset_dir / "right_sharpa_wave" / "right_sharpa_wave.xml"),
            floating=True,
            xform=wp.transform((0.0, 0.0, table_top_z + 0.35), wp.quat_identity()),
            collapse_fixed_joints=True,
        )
        self._n_hand_bodies = env.body_count
        env.add_urdf(
            str(asset_dir / "scissors" / "scissors.urdf"),
            joint_damping_mode="drive",
            floating=True,
            xform=wp.transform((0.0, 0.0, table_top_z + 0.05), wp.quat_identity()),
            collapse_fixed_joints=True,
        )
        self._n_bodies_per_world = env.body_count
        # Static table (top surface at table_top_z) and a safety ground plane.
        env.add_shape_box(
            body=-1,
            xform=wp.transform((0.0, 0.0, table_top_z - table_size[2] / 2.0), wp.quat_identity()),
            hx=table_size[0] / 2.0,
            hy=table_size[1] / 2.0,
            hz=table_size[2] / 2.0,
        )
        env.add_ground_plane()

        if env.joint_coord_count != COORDS_PER_WORLD or env.joint_dof_count != DOFS_PER_WORLD:
            raise RuntimeError(
                f"Unexpected articulation layout: coords={env.joint_coord_count}, dofs={env.joint_dof_count}; "
                "the assets changed relative to the Sharpa/scissors layout constants."
            )
        # Verify finger-joint ordering against the builder's labels once, at build time.
        # Fixed joints carry no dofs, so only dof-bearing joints define the coord layout.
        labels = [name.split("/")[-1] for name in env.joint_label]
        moving = [l for l in labels if not l.endswith("_fix_joint") and "floating_base" not in l]
        if moving[:HAND_NUM_JOINTS] != ACTUATED_JOINT_NAMES:
            raise RuntimeError(f"Finger joint order mismatch: {moving[:HAND_NUM_JOINTS]}")

        main = newton.ModelBuilder(up_axis=newton.Axis.Z)
        main.replicate(env, world_count=self.num_envs, spacing=(0.0, 0.0, 0.0))
        self.model = main.finalize(device=self.device)

        self._apply_nominal_physics()
        if self.startup_randomization:
            self._apply_startup_randomization()

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        # Constraint/contact capacity: a 23-body hand grasping multi-convex scissors
        # produces more broadphase candidates than true contacts. MJWarp 3.11 reuses
        # nconmax for both buffers and can read past the candidate buffer on overflow,
        # so this must cover the complete prefiltered pair list, not merely the expected
        # contacts. Solver iterations remain at MuJoCo defaults.
        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            njmax=512,
            nconmax=MJWARP_NCONMAX_PER_WORLD,
        )
        pair_count = int(self.solver.mjw_model.nxn_geom_pair_filtered.shape[0])
        capacity_per_world = self.solver.mjw_data.naconmax // self.solver.mjw_data.nworld
        if pair_count > capacity_per_world:
            raise RuntimeError(
                "MJWarp broadphase capacity is smaller than the Sharpa collision-pair list: "
                f"{capacity_per_world} < {pair_count}. Increase "
                "MJWARP_NCONMAX_PER_WORLD before running physics."
            )
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self._reset_world_mask = wp.zeros(
            self.num_envs + 1,
            dtype=wp.bool,
            device=self.device,
        )
        self._reset_world_mask_torch = wp.to_torch(self._reset_world_mask)

        # CUDA graph capture of the solver step (~28x per-substep speedup at 2048 envs:
        # mjwarp launches hundreds of small kernels per step and the workload is
        # launch-bound). Two graphs cover the state_0/state_1 ping-pong; the captured
        # sequence includes the newton->mjData sync, so per-env resets written into
        # state.joint_q propagate on replay. Verified: graph-vs-eager trajectory
        # difference equals eager run-to-run nondeterminism (atomics), i.e. no
        # additional error.
        self._graphs = None
        self._graph_flip = 0
        if use_cuda_graph and self.device.is_cuda:
            self.solver.step(self.state_0, self.state_1, self.control, None, self._sub_dt)
            self.solver.step(self.state_1, self.state_0, self.control, None, self._sub_dt)
            wp.synchronize_device(self.device)
            with wp.ScopedCapture(self.device) as cap_a:
                self.solver.step(self.state_0, self.state_1, self.control, None, self._sub_dt)
            with wp.ScopedCapture(self.device) as cap_b:
                self.solver.step(self.state_1, self.state_0, self.control, None, self._sub_dt)
            self._graphs = (cap_a.graph, cap_b.graph)
            # The warmup steps advanced the state; restore the build pose.
            self.state_0.joint_q.assign(self.model.joint_q)
            self.state_0.joint_qd.assign(self.model.joint_qd)
            newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)

        # Torch views over warp arrays (zero-copy, same device).
        self._joint_q = wp.to_torch(self.state_0.joint_q).view(self.num_envs, COORDS_PER_WORLD)
        self._joint_qd = wp.to_torch(self.state_0.joint_qd).view(self.num_envs, DOFS_PER_WORLD)
        self._joint_q_1 = wp.to_torch(self.state_1.joint_q).view(self.num_envs, COORDS_PER_WORLD)
        self._joint_qd_1 = wp.to_torch(self.state_1.joint_qd).view(self.num_envs, DOFS_PER_WORLD)
        self._target_pos = wp.to_torch(self.control.joint_target_q).view(self.num_envs, COORDS_PER_WORLD)
        self._joint_effort = wp.to_torch(
            self.solver.mjw_data.qfrc_actuator
        ).view(self.num_envs, DOFS_PER_WORLD)

        # Body bookkeeping.
        body_labels = [name.split("/")[-1] for name in self.model.body_label[: self._n_bodies_per_world]]
        self._body_labels = tuple(body_labels)
        self._joint_labels = tuple(labels)
        self._hand_base_body = body_labels.index("right_hand_C_MC")
        self._dp_bodies = [body_labels.index(f"right_{f}_DP") for f in ("thumb", "index", "middle", "ring", "pinky")]
        # Local DP->fingertip transforms from the URDF's fixed-joint chain.
        offsets = _fingertip_offsets(hand_urdf)
        self._tip_offset_pos = torch.tensor(
            [offsets[f][0] for f in ("thumb", "index", "middle", "ring", "pinky")],
            dtype=torch.float32, device=self.torch_device,
        )  # (5, 3)
        masses = wp.to_torch(self.model.body_mass).view(self.num_envs, self._n_bodies_per_world)
        self._hand_masses = masses[:, : self._n_hand_bodies].clone()  # (N, n_hand_bodies)
        self._gravity = 9.81

        # SE(3) impedance target for the hand base. The PD wrench is recomputed every
        # substep from fresh state (matching regrind's apply_actions, which ran at the
        # sim rate) — computing it once per policy step destabilizes the base.
        self._base_target_pos = torch.zeros(self.num_envs, 3, device=self.torch_device)
        self._base_target_quat = torch.zeros(self.num_envs, 4, device=self.torch_device)
        self._base_target_quat[:, 3] = 1.0
        self._base_gains = (300.0, 30.0, 3.0, 0.3)  # kp_pos, kd_pos, kp_rot, kd_rot
        self._generation = 0

    def _apply_nominal_physics(self) -> None:
        """Apply deterministic constants that define the physical assembly."""

        friction = self.model.joint_friction.numpy().reshape(
            self.num_envs, DOFS_PER_WORLD
        )
        friction[:, 34] = 0.2
        self.model.joint_friction.assign(friction.reshape(-1))

    def _apply_startup_randomization(self) -> None:
        """Per-env physics randomization matching regrind's startup events.

        Ranges: robot friction U(0.7,1.3); table/object friction U(0.5,1.5); robot mass
        x U(0.95,1.05); object mass x U(0.8,1.2); actuator ke/kd x logU(0.9,1.1);
        scissors bottom-part COM offset (+-12/5/2 mm); scissors joint friction 0.2
        (regrind's implicit-actuator friction). Restitution range is (0,0) = default.
        """
        N, B = self.num_envs, self._n_bodies_per_world
        # Seeded from torch's global seed so runs are reproducible via the task seed
        # yet different draws per seed (the audit flagged a hardcoded seed here).
        rng = np.random.default_rng(int(torch.initial_seed()) % 2**32)

        mass = self.model.body_mass.numpy().reshape(N, B)
        mass[:, : self._n_hand_bodies] *= rng.uniform(0.95, 1.05, (N, self._n_hand_bodies))
        mass[:, self._n_hand_bodies :] *= rng.uniform(0.8, 1.2, (N, 1))
        self.model.body_mass.assign(mass.reshape(-1))

        mu = self.model.shape_material_mu.numpy()
        S = mu.shape[0] // N
        mu = mu.reshape(N, S)
        labels = self.model.shape_label[:S]
        hand_mask = np.array([lbl.startswith("right_sharpa_wave") for lbl in labels])
        scissors_mask = np.array([lbl.startswith("scissors") for lbl in labels])
        static_mask = ~hand_mask & ~scissors_mask  # table box + ground
        # Regrind: robot 0.7-1.3; scissors override 0.7-1.3; table 0.5-1.5 — all
        # independent draws.
        mu[:, hand_mask] = rng.uniform(0.7, 1.3, (N, 1))
        mu[:, scissors_mask] = rng.uniform(0.7, 1.3, (N, 1))
        mu[:, static_mask] = rng.uniform(0.5, 1.5, (N, 1))
        self.model.shape_material_mu.assign(mu.reshape(-1))

        # Per-joint log-uniform gain scaling (regrind draws per joint, not per hand).
        ke = self.model.joint_target_ke.numpy().reshape(N, DOFS_PER_WORLD)
        kd = self.model.joint_target_kd.numpy().reshape(N, DOFS_PER_WORLD)
        ke[:, 6 : 6 + HAND_NUM_JOINTS] *= np.exp(rng.uniform(np.log(0.9), np.log(1.1), (N, HAND_NUM_JOINTS)))
        kd[:, 6 : 6 + HAND_NUM_JOINTS] *= np.exp(rng.uniform(np.log(0.9), np.log(1.1), (N, HAND_NUM_JOINTS)))
        self.model.joint_target_ke.assign(ke.reshape(-1))
        self.model.joint_target_kd.assign(kd.reshape(-1))

        com = self.model.body_com.numpy().reshape(N, B, 3)
        for body in (self._n_hand_bodies, self._n_hand_bodies + 1):  # both scissors parts
            com[:, body, 0] += rng.uniform(-0.012, 0.012, N)
            com[:, body, 1] += rng.uniform(-0.005, 0.005, N)
            com[:, body, 2] += rng.uniform(-0.002, 0.002, N)
        self.model.body_com.assign(com.reshape(N * B, 3))

    # ------------------------------------------------------------------ gravity/pushes
    def set_gravity(self, g_z: float) -> None:
        """Set world gravity (curriculum); mjw reads opt.gravity each graph replay."""
        g = self.solver.mjw_model.opt.gravity
        arr = np.tile(np.array([0.0, 0.0, g_z], dtype=np.float32), (g.shape[0], 1))
        g.assign(arr)
        self._gravity = abs(float(g_z))

    def push_roots(self, env_ids: torch.Tensor, hand_delta: torch.Tensor | None, object_delta: torch.Tensor | None) -> None:
        """Add velocity deltas (lin3+ang3, world frame) to the floating roots."""
        qd = self._joint_qd
        if hand_delta is not None:
            qd[env_ids, 0:3] += hand_delta[:, 0:3]
            qd[env_ids, 3:6] += hand_delta[:, 3:6]
        if object_delta is not None:
            qd[env_ids, 28:31] += object_delta[:, 0:3]
            qd[env_ids, 31:34] += object_delta[:, 3:6]

    # ------------------------------------------------------------------ commands
    def set_joint_targets(
        self, targets: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> None:
        """Write finger targets for all worlds or selected rows."""

        rows = slice(None) if env_ids is None else env_ids
        self._target_pos[rows, 7 : 7 + HAND_NUM_JOINTS] = targets

    def set_base_pose_target(
        self,
        pos: torch.Tensor,
        quat: torch.Tensor,  # xyzw
        gains: tuple[float, float, float, float] | None = None,
        env_ids: torch.Tensor | None = None,
    ) -> None:
        """Pose setpoint for the per-substep SE(3) impedance controller on the hand base."""
        rows = slice(None) if env_ids is None else env_ids
        self._base_target_pos[rows] = pos
        self._base_target_quat[rows] = quat
        if gains is not None:
            self._base_gains = gains

    # ------------------------------------------------------------------ stepping
    def _apply_body_forces(self, state: newton.State, joint_q: torch.Tensor, joint_qd: torch.Tensor) -> None:
        kp_pos, kd_pos, kp_rot, kd_rot = self._base_gains
        pos = joint_q[:, 0:3]
        quat = joint_q[:, 3:7]
        # newton free-joint dof order: linear first, then angular.
        lin_vel, ang_vel = joint_qd[:, 0:3], joint_qd[:, 3:6]

        force = kp_pos * (self._base_target_pos - pos) - kd_pos * lin_vel
        q_err = _quat_mul(self._base_target_quat, _quat_conjugate(quat))
        q_err = torch.where(q_err[:, 3:4] < 0.0, -q_err, q_err)
        angle = 2.0 * torch.atan2(q_err[:, 0:3].norm(dim=-1, keepdim=True), q_err[:, 3:4])
        axis = q_err[:, 0:3] / q_err[:, 0:3].norm(dim=-1, keepdim=True).clamp(min=1e-8)
        torque = kp_rot * axis * angle - kd_rot * ang_vel

        body_f = wp.to_torch(state.body_f).view(self.num_envs, self._n_bodies_per_world, 6)
        # newton body_f layout: (force[0:3], torque[3:6]), world frame, at the body COM.
        body_f[:, self._hand_base_body, 0:3] += force
        body_f[:, self._hand_base_body, 3:6] += torque
        if self._hand_gravity_compensation:
            body_f[:, : self._n_hand_bodies, 2] += self._hand_masses * self._gravity

    def step(self) -> None:
        for _ in range(self.substeps):
            self.state_0.clear_forces()
            self._apply_body_forces(self.state_0, self._joint_q, self._joint_qd)
            if self._graphs is not None:
                # Graphs are bound to concrete state buffers: graph 0 steps the
                # original state_0 -> state_1, graph 1 the reverse. `_graph_flip`
                # tracks which buffer currently plays the role of state_0.
                wp.capture_launch(self._graphs[self._graph_flip])
                self._graph_flip = 1 - self._graph_flip
            else:
                # SolverMuJoCo runs MuJoCo's own collision pipeline; Newton contacts
                # are unused.
                self.solver.step(self.state_0, self.state_1, self.control, None, self._sub_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0
            self._joint_q, self._joint_q_1 = self._joint_q_1, self._joint_q
            self._joint_qd, self._joint_qd_1 = self._joint_qd_1, self._joint_qd
        self._generation += 1

    # ------------------------------------------------------------------ state io
    def reset_envs(
        self,
        env_ids: torch.Tensor,
        hand_pos: torch.Tensor,
        hand_quat: torch.Tensor,  # xyzw
        finger_pos: torch.Tensor,
        object_pos: torch.Tensor,
        object_quat: torch.Tensor,  # xyzw
        object_joint: torch.Tensor,
        velocities: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """Write generalized coordinates (and, matching regrind's RSI, the reference
        velocities) for the selected envs. Without `velocities`, velocities are zeroed."""
        q = self._joint_q
        q[env_ids, 0:3] = hand_pos
        q[env_ids, 3:7] = hand_quat
        q[env_ids, 7 : 7 + HAND_NUM_JOINTS] = finger_pos
        q[env_ids, 29:32] = object_pos
        q[env_ids, 32:36] = object_quat
        q[env_ids, 36] = object_joint
        qd = self._joint_qd
        qd[env_ids] = 0.0
        if velocities is not None:
            qd[env_ids, 0:3] = velocities["hand_lin_vel"]
            qd[env_ids, 3:6] = velocities["hand_ang_vel"]
            qd[env_ids, 6 : 6 + HAND_NUM_JOINTS] = velocities["finger_vel"]
            qd[env_ids, 28:31] = velocities["object_lin_vel"]
            qd[env_ids, 31:34] = velocities["object_ang_vel"]
            qd[env_ids, 34] = velocities["object_joint_vel"]
        self._target_pos[env_ids, 7 : 7 + HAND_NUM_JOINTS] = finger_pos
        self._base_target_pos[env_ids] = hand_pos
        self._base_target_quat[env_ids] = hand_quat
        self._reset_world_mask_torch.zero_()
        self._reset_world_mask_torch[env_ids] = True
        self.solver.reset(
            self.state_0,
            world_mask=self._reset_world_mask,
            flags=0,
        )
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self._generation += 1

    @property
    def generation(self) -> int:
        """Monotonic state generation used to detect cached-view invalidation."""

        return self._generation

    def describe_physics(self) -> dict[str, object]:
        """Return the stable metadata needed by an external RL Engine adapter."""

        return {
            "num_envs": self.num_envs,
            "device": str(self.device),
            "physics_dt": self.physics_dt,
            "substeps": self.substeps,
            "startup_randomization": self.startup_randomization,
            "capabilities": (
                "articulation",
                "floating_base",
                "joint_effort",
                "rigid",
                "selected_reset",
            ),
            "quaternion_order": "xyzw",
            "view_lifetime": "until the next step or selected reset",
            "layout": {
                "joint_q": {
                    "hand_root_position": (0, 3),
                    "hand_root_quaternion_xyzw": (3, 7),
                    "hand_finger_position": (7, 29),
                    "scissors_root_position": (29, 32),
                    "scissors_root_quaternion_xyzw": (32, 36),
                    "scissors_hinge_position": (36, 37),
                },
                "joint_qd": {
                    "hand_root_linear_velocity": (0, 3),
                    "hand_root_angular_velocity": (3, 6),
                    "hand_finger_velocity": (6, 28),
                    "scissors_root_linear_velocity": (28, 31),
                    "scissors_root_angular_velocity": (31, 34),
                    "scissors_hinge_velocity": (34, 35),
                },
                "finger_joint_names": tuple(ACTUATED_JOINT_NAMES),
                "joint_names": self._joint_labels,
                "body_names": self._body_labels,
            },
            "fields": {
                "joint_q": {
                    "shape": (self.num_envs, COORDS_PER_WORLD),
                    "dtype": "float32",
                    "unit": "mixed: metre, radian, unit quaternion",
                    "frame": "joint/root coordinates; root in world",
                    "quaternion_order": "xyzw",
                    "access": "read; write through reset_envs",
                    "zero_copy": True,
                },
                "joint_qd": {
                    "shape": (self.num_envs, DOFS_PER_WORLD),
                    "dtype": "float32",
                    "unit": "mixed: metre/second, radian/second",
                    "frame": "world for floating roots",
                    "quaternion_order": None,
                    "access": "read; write through reset_envs/push_roots",
                    "zero_copy": True,
                },
                "joint_effort": {
                    "shape": (self.num_envs, DOFS_PER_WORLD),
                    "dtype": "float32",
                    "unit": "mixed: newton, newton metre",
                    "frame": "generalized joint coordinates",
                    "quaternion_order": None,
                    "access": "read-only",
                    "zero_copy": True,
                    "sample_timing": "latest completed physics substep",
                },
                "body_pose_xyzw": {
                    "shape": (self.num_envs, self._n_bodies_per_world, 7),
                    "dtype": "float32",
                    "unit": "position metre; orientation unit quaternion",
                    "frame": "world",
                    "quaternion_order": "xyzw",
                    "access": "read-only",
                    "zero_copy": True,
                },
                "body_twist": {
                    "shape": (self.num_envs, self._n_bodies_per_world, 6),
                    "dtype": "float32",
                    "unit": "linear metre/second; angular radian/second",
                    "frame": "world, linear velocity referenced at body COM",
                    "component_order": "linear_xyz, angular_xyz",
                    "quaternion_order": None,
                    "access": "read-only",
                    "zero_copy": True,
                },
                "fingertip_position": {
                    "shape": (self.num_envs, 5, 3),
                    "dtype": "float32",
                    "unit": "metre",
                    "frame": "world",
                    "quaternion_order": None,
                    "access": "read-only",
                    "zero_copy": False,
                    "lifetime": "derived snapshot at the reported generation",
                },
            },
        }

    def read_physics(self) -> dict[str, torch.Tensor]:
        """Return current batch-first device views at the native ``xyzw`` seam.

        The returned joint and body tensors alias the active Newton state. They
        must not be cached across :meth:`step` or :meth:`reset_envs`; callers can
        compare :attr:`generation` when retaining derived state.
        """

        body_pose = wp.to_torch(self.state_0.body_q).view(
            self.num_envs, self._n_bodies_per_world, 7
        )
        body_twist = wp.to_torch(self.state_0.body_qd).view(
            self.num_envs, self._n_bodies_per_world, 6
        )
        public = self.read_state()
        return {
            "joint_q": self._joint_q,
            "joint_qd": self._joint_qd,
            "joint_effort": self._joint_effort,
            "body_pose_xyzw": body_pose,
            "body_twist": body_twist,
            "fingertip_position": public["fingertip_pos"],
        }

    def close(self) -> None:
        """Release hook for solver consumers; Newton arrays are reference owned."""

        return None

    def read_state(self) -> dict[str, torch.Tensor]:
        """Batched state snapshot; quaternions ``xyzw``, velocities world-frame."""
        q, qd = self._joint_q, self._joint_qd
        body_q = wp.to_torch(self.state_0.body_q).view(self.num_envs, self._n_bodies_per_world, 7)
        dp = body_q[:, self._dp_bodies]  # (N, 5, 7) pos + quat xyzw
        tips = dp[..., 0:3] + _quat_apply(dp[..., 3:7], self._tip_offset_pos.unsqueeze(0))
        return {
            "hand_pos": q[:, 0:3],
            "hand_quat": q[:, 3:7],
            "hand_lin_vel": qd[:, 0:3],
            "hand_ang_vel": qd[:, 3:6],
            "finger_pos": q[:, 7 : 7 + HAND_NUM_JOINTS],
            "finger_vel": qd[:, 6 : 6 + HAND_NUM_JOINTS],
            "object_pos": q[:, 29:32],
            "object_quat": q[:, 32:36],
            "object_lin_vel": qd[:, 28:31],
            "object_ang_vel": qd[:, 31:34],
            "object_joint": q[:, 36:37],
            "object_joint_vel": qd[:, 34:35],
            "fingertip_pos": tips,
        }
