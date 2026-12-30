"""CUDA motor control and two-way pad forces for the upright fruit."""

import numpy as np
import warp as wp

from litchisim.engine.backend.cuda_mj import CudaMjStep, ImplicitData

from .peel_batch import device_command


@wp.kernel
def _motor(
    cursor: wp.array[float], rate: wp.array[float], target: wp.array2d[wp.vec2], gains: wp.array[wp.vec2],
    preload: wp.array[float], limits: wp.array[float], action: wp.array2d[float],
    q: wp.array2d[float], v: wp.array2d[float], bias: wp.array2d[float],
    ctrl: wp.array2d[float], peak: wp.array2d[float], invalid: wp.array[int],
):
    e, j = wp.tid()
    # The table samples the desired motion at motor tick midpoints. At
    # unit speed the ordinary controller still addresses exact table rows.
    t = wp.clamp(cursor[e] + 0.5 * (rate[e] - 1.0), 0.0, float(target.shape[0] - 1))
    i = int(t)
    goal = target[i, j]
    if rate[e] != 1.0 or t != float(i):
        goal = wp.lerp(goal, target[wp.min(i + 1, target.shape[0] - 1), j], t - float(i))
        goal = wp.vec2(goal[0], rate[e] * goal[1])
    error = wp.vec2(goal[0] - q[e, j], goal[1] - v[e, j])
    residual = action[e, j]
    if not wp.isfinite(residual):
        wp.atomic_max(invalid, e, 1)
        residual = 0.0
    tau = bias[e, j] + wp.dot(gains[j], error) + preload[j] + residual
    ctrl[e, j] = wp.clamp(tau, -limits[j], limits[j])
    wp.atomic_max(peak, e, 0, wp.abs(ctrl[e, j]) / limits[j])
    wp.atomic_max(peak, e, 2, wp.abs(error[0]))


@wp.kernel
def _wrenches(
    fruit: int, frame: wp.mat33, tips: wp.array[int], local: wp.array[wp.vec3],
    x: wp.array2d[wp.vec3], r: wp.array2d[wp.mat33], com: wp.array2d[wp.vec3],
    load: wp.array2d[wp.vec3], external: wp.array2d[wp.spatial_vector],
):
    # MJWarp's xfrc_applied is (force, moment) about the body COM, in world axes.
    # Apply both halves of each force pair at the same moving contact point.
    e = wp.tid()
    orientation = r[e, fruit] * frame
    opposite = wp.spatial_vector()
    for j in range(2):
        b = tips[j]
        point = x[e, b] + r[e, b] * local[j]
        force = orientation * load[e, j]
        external[e, b] = wp.spatial_vector(force, wp.cross(point - com[e, b], force))
        opposite -= wp.spatial_vector(force, wp.cross(point - com[e, fruit], force))
    external[e, fruit] = opposite


@wp.kernel
def _contacts(
    count: wp.array[int], worlds: wp.array[int], geoms: wp.array[wp.vec2i],
    address: wp.array2d[int], forces: wp.array2d[float], channels: wp.array2d[int],
    cross: wp.array[int], support: wp.array2d[int], normal: wp.array[float],
):
    k = wp.tid()
    if k >= count[0]:
        return
    e = worlds[k]
    pair = geoms[k]
    if pair[0] < 0 or pair[1] < 0:
        return
    channel = channels[pair[0], pair[1]]
    if channel == -2:
        wp.atomic_add(cross, e, 1)
    # The assembled model uses an elliptic cone. The first row is normal force.
    row = address[k, 0]
    if channel >= 0 and row >= 0 and row < forces.shape[1]:
        load = forces[e, row]
        wp.atomic_add(normal, e, load)
        if load > 0.01:
            wp.atomic_max(support, e, channel, 1)


@wp.kernel
def _after_motor(
    v: wp.array2d[float], speeds: wp.array[float], peak: wp.array2d[float],
    tick: wp.array[int], cursor: wp.array[float], rate: wp.array[float],
):
    e, j = wp.tid()
    wp.atomic_max(peak, e, 1, wp.abs(v[e, j]) / speeds[j])
    if j == 0:
        tick[e] += 1
        cursor[e] += rate[e]


@wp.kernel
def _measure(
    fruit: int, frame: wp.mat33, center: wp.vec3, tips: wp.array[int], local: wp.array[wp.vec3],
    x: wp.array2d[wp.vec3], r: wp.array2d[wp.mat33], support: wp.array2d[int],
    normal: wp.array[float], tick: wp.array[int], settle_ticks: int, stats: wp.array2d[float],
    tool: wp.array2d[wp.vec3], rotation: wp.array2d[wp.quat],
):
    e = wp.tid()
    pos = x[e, fruit]
    axes = r[e, fruit]
    inverse = wp.transpose(axes * frame)
    for j in range(2):
        b = tips[j]
        point = x[e, b] + r[e, b] * local[j]
        tool[e, j] = inverse * (point - pos)
        rotation[e, j] = wp.quat_from_matrix(inverse * r[e, b])
    z = (frame * (0.5 * (tool[e, 0] + tool[e, 1])))[2]
    if tick[e] > settle_ticks:
        digits = int(0)
        for j in range(support.shape[1]):
            digits += support[e, j]
        stats[e, 0] = wp.min(stats[e, 0], float(digits))
        stats[e, 1] += normal[e]
        stats[e, 2] += 1.0
    stats[e, 3] = wp.max(stats[e, 3], wp.length(pos - center))
    stats[e, 4] = wp.max(stats[e, 4], wp.acos(wp.clamp(axes[2, 2], -1.0, 1.0)))
    stats[e, 5] = wp.max(stats[e, 5], z)
    stats[e, 6] = z


@wp.kernel
def _forces(
    q: wp.array2d[wp.vec3], tool: wp.array2d[wp.vec3], owner: wp.array2d[int],
    grip: wp.array2d[wp.vec3], pressure: wp.array2d[float], net: wp.array2d[wp.vec3],
):
    e, i = wp.tid()
    if wp.length_sq(grip[e, i]) > 0.0:
        wp.atomic_add(net, e, owner[e, i], grip[e, i])
    for j in range(2):
        magnitude = pressure[e, j * q.shape[1] + i]
        if magnitude > 0.0:
            delta = q[e, i] - tool[e, j]
            wp.atomic_add(net, e, j, delta * (magnitude / wp.max(1.0e-9, wp.length(delta))))


@wp.kernel
def _filter(
    net: wp.array2d[wp.vec3], inverse_h2: float, reaction: wp.array2d[wp.vec3],
    stats: wp.array2d[float],
):
    # XPBD multipliers from the last shell substep have units N s^2.
    e = wp.tid()
    for j in range(2):
        reaction[e, j] = 0.85 * reaction[e, j] - (0.15 * inverse_h2) * net[e, j]
    stats[e, 7] = wp.max(stats[e, 7], wp.length(reaction[e, 0] + reaction[e, 1]))


def _contact_channels(model):
    types = model.geom_contype
    channels = np.full((model.ngeom, model.ngeom), -1, np.int32)
    channels[(types[:, None] == 1) & (types == 2)] = -2
    names = [model.geom(i).name for i in range(model.ngeom)]
    fruit = [i for i, name in enumerate(names) if name.startswith("fruit")]
    digits = {}
    for i, name in enumerate(names):
        if name.startswith("left_"):
            digit = name.split("_")[1]
            channels[i, fruit] = digits.setdefault(digit, len(digits))
    return np.where(channels == -1, channels.T, channels), len(digits)


class UprightBatch:
    """Integrate the two 29-DOF manipulators and the free core in each world."""

    def __init__(self, task, frame, center):
        self.shell = task.solver
        self.n = n = self.shell.num_envs
        self.device = dev = self.shell.device
        self.frame = wp.mat33(*frame.ravel())
        self.center = wp.vec3(*center)
        self.fruit_id = self.model.body("fruit").id
        self.servo.reset(self.reference(0.0))
        # Upload the rest coordinates without the scratch FK's contact list.
        initial = ImplicitData(self.model)
        initial.qpos[:] = self.data.qpos
        self.rigid = CudaMjStep(self.model, initial, device=dev, num_envs=n, contacts=128, rows=768)
        with wp.ScopedDevice(dev):
            # Only desired joint angles/rates are tabulated. Measured joint,
            # fingertip and fruit trajectories come from the Newton solve.
            samples = len(task.batch.times) * self.substeps
            if "reference_duration_s" in self.cfg:
                samples = round(self.cfg["reference_duration_s"] / self.rigid.dt)
            times = (np.arange(samples) + 0.5) * self.rigid.dt
            desired = np.stack((self.reference(times), self.reference(times, 1)), axis=-1)
            self.target = wp.array(desired, dtype=wp.vec2)
            self.gains = wp.array(np.column_stack((self.servo.kp, self.servo.kd)), dtype=wp.vec2)
            self.limits = wp.array(self.servo.limit, dtype=float)
            self.speeds = wp.array(self.servo.speeds, dtype=float)
            self.bias_torque = wp.array(self.servo.preload, dtype=float)
            self.bodies = wp.array([i for i, _ in self.tips], dtype=int)
            self.offsets = wp.array(np.asarray([p for _, p in self.tips]), dtype=wp.vec3)
            channels, digits = _contact_channels(self.model)
            self.channels = wp.array(channels, dtype=int)
            self.tick = wp.zeros(n, dtype=int)
            self.cursor = wp.zeros(n, dtype=float)
            self.rate = wp.ones(n, dtype=float)
            self.action = wp.zeros((n, self.model.nu), dtype=float)
            self.invalid = wp.zeros(n, dtype=int)
            self.peak = wp.zeros((n, 3), dtype=float)
            self.reaction = wp.zeros((n, 2), dtype=wp.vec3)
            self.net = wp.zeros_like(self.reaction)
            self.cross = wp.zeros(n, dtype=int)
            self.support = wp.zeros((n, digits), dtype=int)
            self.normal = wp.zeros(n, dtype=float)
            self.stats = wp.zeros((n, 8), dtype=float)
        self.reset()

    def reset(self):
        self.rigid.reset()
        self.rigid.data.qacc_warmstart.zero_()
        self.rigid.data.overflow.zero_()
        self.rate.fill_(1.0)
        for buf in (self.tick, self.cursor, self.action, self.invalid, self.peak, self.reaction, self.net,
                    self.cross, self.support, self.normal, self.stats):
            buf.zero_()
        self.stats[:, 0].fill_(float(self.support.shape[1]))
        self.stats[:, 5].fill_(-float("inf"))
        # Make the first observation valid before any motor step. Otherwise
        # the initial shell tools still belong to the horizontal source rig.
        self.measure(0.0)

    def _motor_step(self):
        d = self.rigid.data
        wp.launch(_motor, self.action.shape, inputs=[
            self.cursor, self.rate, self.target, self.gains, self.bias_torque, self.limits, self.action,
            d.qpos, d.qvel, d.qfrc_bias, d.ctrl, self.peak, self.invalid,
        ], device=self.device)
        wp.launch(_wrenches, self.n, inputs=[
            self.fruit_id, self.frame, self.bodies, self.offsets, d.xpos, d.xmat, d.xipos,
            self.reaction, d.xfrc_applied,
        ], device=self.device)
        self.rigid.integrate()
        self.rigid.check_step()
        self.normal.zero_()
        self.support.zero_()
        wp.launch(_contacts, d.naconmax, inputs=[
            d.nacon, d.contact.worldid, d.contact.geom, d.contact.efc_address, d.efc.force,
            self.channels, self.cross, self.support, self.normal,
        ], device=self.device)
        wp.launch(_after_motor, self.action.shape, inputs=[
            d.qvel, self.speeds, self.peak, self.tick, self.cursor, self.rate,
        ], device=self.device)

    def advance(self, t, inputs):
        residual = inputs.get("motor_torque_nm")
        if residual is None:
            self.action.zero_()
        else:
            device_command(residual, self.action, "motor_torque_nm")
        self.integrate(t)

    def integrate(self, t=None):
        """Advance held device controls and measure both fingers on the fruit."""
        for _ in range(self.substeps):
            self.rigid.step(self._motor_step)
        self.measure(t)

    def measure(self, t):
        d, b = self.rigid.data, self.shell.worlds
        # The demo supplies its original pre-step time. Training has
        # independent clocks and can reset any row between policy calls.
        settle = round(0.2 / self.rigid.dt) + self.substeps
        if t is not None:
            settle = -1 if t > 0.2 else 2147483647
        wp.launch(_measure, self.n, inputs=[
            self.fruit_id, self.frame, self.center, self.bodies, self.offsets,
            d.xpos, d.xmat, self.support, self.normal, self.tick, settle, self.stats,
            b.tool, b.tool_rotation,
        ], device=self.device)

    def feedback(self):
        b = self.shell.worlds
        self.net.zero_()
        wp.launch(_forces, b.q.shape, inputs=[
            b.q, b.tool, b.grip_owner, b.grip_lambda, b.pad_lambda, self.net,
        ], device=self.device)
        h = self.shell.dt / self.shell.substeps
        wp.launch(_filter, self.n, inputs=[
            self.net, 1.0 / (h * h), self.reaction, self.stats,
        ], device=self.device)

    def observe(self):
        """Read only world zero at a recording boundary."""
        self.rigid.observe(self.data)
        d = self.rigid.data
        for key in ("xpos", "xquat", "xmat"):
            field = getattr(self.data, key)
            field[:] = getattr(d, key)[:1].numpy()[0].reshape(field.shape)

    def readings(self):
        self.rigid.validate()
        if self.invalid.numpy().any():
            raise ValueError("non-finite motor torque action")
        peak, stats = self.peak.numpy(), self.stats.numpy()
        if not np.isfinite(peak).all() or not np.isfinite(stats).all():
            raise RuntimeError("non-finite upright measurements")
        flags = self.rigid.data.overflow.numpy() & self.rigid.iteration_flags
        return zip(peak, stats, self.cross.numpy(), flags, strict=True)
