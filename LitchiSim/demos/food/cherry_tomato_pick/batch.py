"""CUDA rollout and selected reset for the registered press-and-pick task."""

from __future__ import annotations

import numpy as np
import torch
import warp as wp

from litchisim.engine.backend.custom.tomato_attachment_failure import Bond, Failure

from .device_control import Feedback, Pose
from .device_feedback import Signals, Task

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _reset_control(
    mask: wp.array(dtype=wp.bool),
    seed: int,
    episodes: wp.array(dtype=int),
    ranges: wp.vec3,
    task: Task,
    initial: wp.array(dtype=Pose),
    pregrasp: wp.array(dtype=wp.transformd),
    current: wp.array(dtype=Pose),
    feedback: wp.array(dtype=Feedback),
    tasks: wp.array(dtype=Task),
    offsets: wp.array(dtype=wp.vec3),
    masses: wp.array(dtype=float),
    capacity: wp.array2d(dtype=int),
):
    w = wp.tid()
    if not mask[w]:
        return
    # An episode's distribution must not depend on which neighbours reset.
    rng = wp.rand_init(seed, w + episodes[w] * episodes.shape[0])
    episodes[w] += 1
    x = wp.randf(rng, -ranges[0], ranges[0])
    y = wp.randf(rng, -ranges[0], ranges[0])
    delta = wp.vec3(x, y, 0.0)
    p = task
    p.start += delta
    p.break_N *= 1.0 + wp.randf(rng, -ranges[1], ranges[1])
    tasks[w] = p
    masses[w] = 1.0 + wp.randf(rng, -ranges[2], ranges[2])
    offsets[w] = delta
    for side in range(2):
        arm = initial[side]
        if pregrasp:
            goal = pregrasp[side]
            arm.goal = wp.transformd(
                wp.transform_get_translation(goal) + wp.vec3d(delta),
                wp.transform_get_rotation(goal),
            )
        current[2 * w + side] = arm
    feedback[w] = Feedback()
    capacity[w, 0] = 0
    capacity[w, 1] = 0


@wp.kernel
def _reset_cluster(
    mask: wp.array(dtype=wp.bool),
    tasks: wp.array(dtype=Task),
    offsets: wp.array(dtype=wp.vec3),
    mass_scale: wp.array(dtype=float),
    q_starts: wp.array(dtype=int),
    nominal_mass: wp.array(dtype=float),
    nominal_inertia: wp.array(dtype=wp.mat33),
    nominal_inverse: wp.array(dtype=wp.mat33),
    q0: wp.array(dtype=float),
    q1: wp.array(dtype=float),
    mass: wp.array(dtype=float),
    inv_mass: wp.array(dtype=float),
    inertia: wp.array(dtype=wp.mat33),
    inv_inertia: wp.array(dtype=wp.mat33),
    bonds: wp.array(dtype=Bond),
    state: wp.array(dtype=Failure),
    armed: wp.array(dtype=int),
    steps: wp.array(dtype=int),
    reference: wp.array(dtype=wp.transform),
):
    i = wp.tid()
    count = bonds.shape[0] // tasks.shape[0]
    w = i // count
    if not mask[w]:
        return
    bond = bonds[i]
    bond.strength = tasks[w].break_N
    bonds[i] = bond
    state[i] = Failure()
    armed[i] = 0
    for side in range(2):
        steps[2 * i + side] = 0
        reference[2 * i + side] = wp.transform_identity()
    # Each bond owns its fruit. Translate the common branch exactly once.
    child = bond.child
    for j in range(3):
        q0[q_starts[child] + j] += offsets[w][j]
        q1[q_starts[child] + j] += offsets[w][j]
        if i % count == 0:
            q0[q_starts[bond.parent] + j] += offsets[w][j]
            q1[q_starts[bond.parent] + j] += offsets[w][j]
    local = child % nominal_mass.shape[0]
    scale = mass_scale[w]
    mass[child] = scale * nominal_mass[local]
    inv_mass[child] = 1.0 / mass[child]
    inertia[child] = nominal_inertia[local] * scale
    inv_inertia[child] = nominal_inverse[local] / scale


class PickBatch:
    """One model, one contact manifold and disjoint histories for all worlds."""

    def __init__(self, scene, *, randomize, seed):
        self.scene = scene
        self.n = scene.worlds
        ctrl, obs, solver = scene.controller, scene.observations, scene.solver
        self.device = solver.model.device
        rl = scene.cfg["rl"]
        params = rl.get("randomization", {}) if randomize else {}
        ranges = tuple(float(params.get(k, 0.0)) for k in (
            "position_xy_m", "break_force_fraction", "tomato_mass_fraction"
        ))
        if not np.isfinite(ranges).all() or min(ranges) < 0 or max(ranges[1:]) >= 1:
            raise ValueError("Expected finite nonnegative jitter and fractional ranges below one")
        self.ranges = wp.vec3(*ranges)
        self.vary_mass = ranges[2] != 0
        self.pregrasp = None
        if randomize and rl.get("start_from_pregrasp", True):
            self.pregrasp = wp.array(
                np.stack((scene.robot.left_pregrasp_tcp, scene.robot.right_pregrasp_tcp)),
                dtype=wp.transformd,
            )
        self.initial = wp.clone(ctrl.current[:2])
        self.poses = wp.to_torch(ctrl.poses).view(self.n, -1, 7)
        self.initial_poses = self.poses[0].clone()
        self.commands = wp.to_torch(ctrl.action).view(self.n, 10)
        # Newton reserves the final mask entry for global bodies.
        self.mask = wp.zeros(self.n + 1, dtype=wp.bool)
        self.joint_mask = wp.zeros(solver.model.joint_count, dtype=wp.bool)
        self.episodes = wp.zeros(self.n, dtype=int)
        self.seed_value = int(seed)
        self.offsets = wp.zeros(self.n, dtype=wp.vec3)
        self.mass_scale = wp.ones(self.n, dtype=float)
        model = solver.model
        self.nominal = tuple(wp.clone(a[:solver.n_bodies]) for a in (
            model.body_mass, model.body_inertia, model.body_inv_inertia
        ))
        layout = np.dtype(Signals.numpy_dtype())
        record = wp.types.vector(length=layout.itemsize // 4, dtype=wp.float32)
        self.signals = wp.to_torch(obs.signals.view(record).view(wp.float32)).view(self.n, -1)
        self.fruit = wp.to_torch(obs.fruit).view(self.n, -1, 2)
        self.capacity = wp.to_torch(solver.capacity)
        self.pressure = None
        if scene.tactile_sensor is not None:
            field = scene.tactile_pressure()
            self.pressure = field.view(self.n, -1, *field.shape[-2:])
        # Every quantity read before the next solve must be reset selectively.
        self.clear = [
            self.commands, wp.to_torch(ctrl.rates),
            wp.to_torch(scene.cluster.sensor.total_force),
            wp.to_torch(scene.cluster.sensor.force_matrix),
            wp.to_torch(solver._commanded_body_forces),
            wp.to_torch(solver._commanded_body_torques),
        ]
        if self.pressure is not None:
            self.clear.append(self.pressure)
        self.reset()
        self.graphs = []
        self.index = 0
        if scene.cfg["solver"].get("use_capture", False):
            # Capture both directions. Replay must swap the Python references too.
            for _ in range(2):
                with wp.ScopedCapture(device=self.device) as capture:
                    scene._advance_physics()
                self.graphs.append(capture.graph)

    def seed(self, seed):
        self.seed_value = int(seed)
        self.episodes.zero_()

    def reset(self, env_ids=None):
        with wp.ScopedDevice(self.device):
            mask = wp.to_torch(self.mask)[:self.n]
            if env_ids is None:
                mask.fill_(True)
            else:
                # SignalRuntime validates device IDs before dispatch. Keep
                # the old IndexError for a direct list or host array.
                if not torch.is_tensor(env_ids) or not env_ids.is_cuda:
                    indices = np.asarray(env_ids, dtype=np.int64)
                    if np.any((indices < 0) | (indices >= self.n)):
                        raise IndexError("environment index out of range")
                ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.commands.device).flatten()
                mask.zero_()
                mask.scatter_(0, ids, True)
            scene = self.scene
            solver, ctrl, obs = scene.solver, scene.controller, scene.observations
            model, cluster = solver.model, scene.cluster
            for state in (solver.state_0, solver.state_1):
                solver.solver.reset(state, self.mask)
            wp.launch(
                _reset_control, dim=self.n,
                inputs=(self.mask, self.seed_value, self.episodes, self.ranges,
                        obs.task, self.initial, self.pregrasp),
                outputs=(ctrl.current, ctrl.feedback, obs.tasks, self.offsets,
                         self.mass_scale, solver.capacity),
            )
            wp.launch(
                _reset_cluster, dim=cluster.count,
                inputs=(self.mask, obs.tasks, self.offsets, self.mass_scale,
                        model.joint_q_start, *self.nominal),
                outputs=(solver.state_0.joint_q, solver.state_1.joint_q,
                         model.body_mass, model.body_inv_mass, model.body_inertia,
                         model.body_inv_inertia, cluster.batch.bonds, cluster.batch.state,
                         cluster.batch.armed, cluster.steps, cluster.reference),
            )
            if self.vary_mass:
                solver.solver.notify_model_changed(solver._newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
            # Damping acts on joint velocities after the solve. An unmasked
            # FK here would overwrite neighbouring worlds' solved body twists.
            wp.to_torch(self.joint_mask).view(self.n, -1).copy_(mask[:, None])
            for state in (solver.state_0, solver.state_1):
                solver._newton.eval_fk(
                    model, state.joint_q, state.joint_qd, state, joint_mask=self.joint_mask
                )
            for value in self.clear:
                value.view(self.n, -1).masked_fill_(mask[:, None], 0)
            torch.where(mask[:, None, None], self.initial_poses, self.poses, out=self.poses)
            obs.update(scene, 0.0, self.mask)

    def step(self, script_time=None):
        scene = self.scene
        solver = scene.solver
        with wp.ScopedDevice(self.device):
            time = -1.0 if script_time is None else float(script_time)
            scene.controller.drive(scene, time)
            if self.graphs:
                wp.capture_launch(self.graphs[self.index])
                self.index = 1 - self.index
                solver.state_0, solver.state_1 = solver.state_1, solver.state_0
            else:
                scene._advance_physics()
            scene.observations.update(scene, time)

    def read_signals(self):
        # Snapshots must survive the next control tick and partial reset.
        values = self.scene.observations.unpack(self.signals.clone())
        fruit = self.fruit.clone()
        values["fruit_detached"] = fruit[:, :, 0]
        values["fruit_attachment_load"] = fruit[:, :, 1]
        # A truncated contact set cannot certify a harvest. Mask only this
        # snapshot so reading signals cannot mutate the physical history.
        overflow = self.capacity[:, :1]
        values["solver_overflow"] = overflow.float()
        values["success"].masked_fill_(overflow != 0, 0.0)
        if self.pressure is not None:
            values["tactile_pressure_Pa"] = self.pressure.clone()
        return values
