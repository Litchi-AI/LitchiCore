"""Newton contact rollout shared by the one- and many-world cut policies."""

from copy import copy
from typing import Any

import newton
import numpy as np
import warp as wp

from litchisim.engine.backend.newton_rigid import _set_free_joint_states
from litchisim.sensor import NewtonContactSensor

from .device import _drive
from .device_control import D, HandState


@wp.kernel(enable_backward=False)
def _restore(ids: wp.array(dtype=wp.int64), initial: wp.array(dtype=Any), out: wp.array(dtype=Any)):
    row, column = wp.tid()
    out[int(ids[row]) * initial.shape[0] + column] = initial[column]


@wp.kernel(enable_backward=False)
def _copy_terminal(mask: wp.array(dtype=int), source: wp.array(dtype=Any), dest: wp.array(dtype=Any)):
    e, col = wp.tid()
    if mask[e] != 0:
        i = e*(source.shape[0] // mask.shape[0]) + col
        dest[i] = source[i]


@wp.kernel(enable_backward=False)
def _load_pairs(matrix: wp.array2d(dtype=wp.vec3), links: wp.array2d(dtype=int),
                stride: int, steps: int, loads: wp.array2d(dtype=D)):
    # Same per-link summation order and substep average as device._load.
    e, sensor = wp.tid()
    column = int(sensor >= 5 and sensor < 11)
    total = wp.vec3()
    magnitude = float(0.)
    for i in range(links.shape[1]):
        body = links[sensor, i]
        if body < 0:
            break
        force = matrix[e * stride + body, column]
        total += force
        magnitude += wp.length(force)
    row = e * 12 + sensor
    for k in range(3):
        loads[row, k] += D(total[k] / float(steps))
    loads[row, 3] += D(magnitude / float(steps))


@wp.kernel(enable_backward=False)
def _check_capacity(bits: wp.array(dtype=int), iterations: wp.array(dtype=int),
                    overflow: wp.array(dtype=int), peak: wp.array(dtype=int)):
    e = wp.tid()
    overflow[e] = overflow[e] | bits[e] | bits[overflow.shape[0]]
    peak[e] = wp.max(peak[e], iterations[e])


class ContactBatch:
    """Replicate the unsevered scene, including both complete Sharpa hands.

    Only the pickup is shared. It is integrated once with the authored controller
    and active contact filters. No engagement, object pose or load is prescribed.
    """

    def __init__(self, world, controller, count):
        self.device = d = world.interval.device
        self.n = count
        self.steps = world.interval.steps
        if self.steps <= 0 or self.steps % 2:
            raise ValueError("wax-apple training needs an even number of contact substeps")
        self.dt = world.dt
        self.start = int(round(controller.motion.cut_start / self.dt))
        source = world.solver
        self.stride = source.model.body_count
        self.fruit = source._body_indices[world.fruit_indices[0]]
        self.tool = source._body_indices[world.knife_index]

        # Replay the real approach and grasp. The script and policy have the
        # same initial condition at the tick just before cut_start.
        for frame in range(self.start):
            controller.prepare(world, frame * self.dt, np.zeros(3), {})
            world.interval.advance(world, controller)
        self.action, _ = controller.action(self.start * self.dt, np.zeros(3), {})

        builder = newton.ModelBuilder()
        builder.replicate(source.extensions[0].builder, count)
        self.model = m = builder.finalize(device=d)
        m.set_gravity(wp.vec3(*world.cfg["sim"]["gravity"]))
        if (m.world_count != count or m.body_count != count * self.stride
                or self.fruit >= self.tool or m.joint_count != m.body_count):
            raise RuntimeError("unexpected replicated rigid body layout")
        # Same contact law, solver iterations and substep as FruitContactWorld.
        # Reserve smaller per-world contact buffers, and latch any overflow.
        self.pipeline = newton.CollisionPipeline(
            m, reduce_contacts=True, rigid_contact_max=128 * count, broad_phase="sap")
        self.solver = newton.solvers.SolverMuJoCo(
            m, use_mujoco_contacts=False, solver="newton", integrator="implicitfast",
            cone="elliptic", njmax=1024, nconmax=128, iterations=30, ls_iterations=100, impratio=1.0)
        self.contacts = self.pipeline.contacts()
        kind = self.solver.ObservableKind
        self.obs = self.solver.observables({kind.CONTACT_F, kind.OVERFLOW}, contacts=self.contacts)
        self.a, self.b = m.state(), m.state()
        self.control = m.control()
        self.controller = c = copy(controller)
        c.count = count
        c.states = wp.empty(2 * count, dtype=HandState, device=d)
        c.minimum = wp.empty(count, dtype=D, device=d)

        driven = np.asarray(source._body_indices)[world.driven_indices]
        self.hands = len(driven)
        offsets = np.arange(count, dtype=np.int32)[:, None] * self.stride
        rows = (offsets + driven).ravel()
        columns = (offsets + [self.fruit, self.tool]).ravel()
        self.sensor = NewtonContactSensor(
            m, sensing_bodies=rows.tolist(), counterpart_bodies=columns.tolist(), measure_total=False)
        if (self.sensor.force_matrix.shape != (count * self.hands, 2)
                or not np.array_equal(self.sensor.sensing_indices, rows)):
            raise RuntimeError("unexpected Newton sensor layout")
        links = np.full((12, self.hands), -1, dtype=np.int32)
        lookup = {body: i for i, body in enumerate(driven)}
        for i, sensor in enumerate(source.contact_sensors.values()):
            indices = [lookup[b] for b in sensor.sensing_indices]
            links[i, :len(indices)] = indices
        self.links = wp.array(links, dtype=int, device=d)
        self.loads = wp.empty((count * 12, 4), dtype=D, device=d)
        self.previous = wp.empty(len(rows), dtype=wp.transformd, device=d)
        self.target = wp.empty_like(self.previous)
        self.com = wp.array(np.tile(world.interval.com.numpy(), (count, 1)), dtype=wp.vec3d, device=d)
        self.poses = wp.empty((len(rows), 7), dtype=float, device=d)
        self.velocities = wp.empty((len(rows), 6), dtype=float, device=d)
        joints = np.argsort(m.joint_child.numpy())[rows]
        self.q = wp.array(m.joint_q_start.numpy()[joints], dtype=int, device=d)
        self.qd = wp.array(m.joint_qd_start.numpy()[joints], dtype=int, device=d)
        self.overflow = wp.empty(count, dtype=int, device=d)
        self.peak_iterations = wp.empty(count, dtype=int, device=d)

        self.initial = []
        scratch = set()
        for state in (self.a, self.b):
            for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
                saved = getattr(source.state_0, name)
                if name == "body_q":
                    saved = wp.clone(saved)
                out = getattr(state, name)
                self.initial.append((saved, out))
                if state is self.b:
                    scratch.add(out.ptr)
        # MuJoCo Warp pushes joint coordinates each substep. Preserve warm
        # starts too, so a selected reset cannot inherit old impulses.
        for name in ("qacc_warmstart", "time"):
            start = getattr(source.solver.mjw_data, name)
            batch = getattr(self.solver.mjw_data, name)
            self.initial.append((start.flatten(), batch.flatten()))
        zero = wp.zeros(1, dtype=int, device=d)
        self.initial.extend([
            (world.interval.overflow, self.overflow), (zero, self.peak_iterations),
            (controller.states, c.states), (world.interval.previous, self.previous),
            (world.interval.loads.flatten(), self.loads.flatten()),
        ])
        if any(a.size * count != b.size for a, b in self.initial):
            raise RuntimeError("pickup and batched solver layouts differ")

        # Decimation or waiting for a neighbouring policy must never let a
        # finished world continue with an intact fruit collider. Keep the
        # persistent state at its actual terminal sample. State b is scratch.
        self.terminal = [(out, wp.empty_like(out)) for _, out in self.initial
                         if out.ptr not in scratch]

    def _preserve(self, mask, *, restore):
        for state, saved in self.terminal:
            src, dst = (saved, state) if restore else (state, saved)
            wp.launch(_copy_terminal, (self.n, src.size // self.n), device=self.device,
                      inputs=[mask, src, dst])

    def reset(self, ids):
        for initial, out in self.initial:
            wp.launch(_restore, (len(ids), len(initial)), inputs=[ids, initial, out], device=self.device)

    def advance(self, centers, terminal, cutting):
        self._preserve(terminal, restore=False)
        d, n = self.device, self.n
        self.controller.boundaries(self.action, self.a.body_q, self.fruit, self.tool,
                                   self.target, centers=centers)
        self.loads.zero_()
        for i in range(self.steps):
            wp.launch(_drive, len(self.target), device=d, inputs=[
                self.previous, self.target, self.com, (i+1)/self.steps, self.dt,
                self.poses, self.velocities])
            for state in (self.a, self.b):
                wp.launch(_set_free_joint_states, len(self.target), device=d, inputs=[
                    state.joint_q, state.joint_qd, self.q, self.qd, self.poses, self.velocities])
                newton.eval_fk(self.model, state.joint_q, state.joint_qd, state,
                               body_flag_filter=newton.BodyFlags.KINEMATIC)
            self.pipeline.collide(self.a, self.contacts)
            self.a.clear_forces()
            cutting.apply(self.a, terminal)
            self.solver.step(self.a, self.b, self.control, self.contacts, self.dt/self.steps,
                             observables=self.obs)
            self.a, self.b = self.b, self.a
            self.sensor.update(self.a, self.contacts, observables=self.obs)
            wp.launch(_load_pairs, (n, 12), device=d, inputs=[
                self.sensor.force_matrix, self.links, self.hands, self.steps, self.loads])
            wp.launch(_check_capacity, n, device=d, inputs=[
                self.obs.overflow, self.solver.mjw_data.solver_niter, self.overflow, self.peak_iterations])
        wp.copy(self.previous, self.target)
        self.controller.feedback(self.loads)
        self._preserve(terminal, restore=True)
