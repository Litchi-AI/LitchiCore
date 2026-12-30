"""Online Panda control and world-local rigid feedback for the stirred thermal pour."""

import numpy as np
import warp as wp

from demos.food.newton_mpm_pour.cup_hand import Carry, Glass, HandMotion, RATE
from litchisim.engine.backend.cuda_hand import Hand, clamp3, drive, rotate, xyz
from litchisim.engine.mujoco_fixture import fixture_setup


@wp.struct
class _Grip:
    airborne: int
    opposed: int
    peak_tilt: float
    collision: float
    late_support: float
    late_contact: float


@wp.kernel(enable_backward=False)
def _command(
    h: Hand, tick: wp.array(dtype=int), p: wp.array2d(dtype=float),
    x: wp.array2d(dtype=wp.vec3), m: wp.array2d(dtype=wp.mat33),
    control: wp.array2d(dtype=float), err: wp.array2d(dtype=wp.vec3),
    b: int, handle: wp.vec3, axis: wp.vec3, dt: float, enable: float, speed: float,
    targets: wp.array2d(dtype=float), override: wp.array(dtype=bool),
    invalid: wp.array(dtype=int), residual: wp.array2d(dtype=float),
):
    i = wp.tid()
    k = wp.min(tick[i], p.shape[0] - 1)
    a = p[k, 3] * (1.0 + 0.125 * residual[i, 0])
    goal = wp.vec3(p[k, 0], p[k, 1], p[k, 2])
    grasp = p[k, 4]
    blend = p[k, 5] * enable
    active = p[k, 6]
    if override[i]:
        for j in range(5):
            if not wp.isfinite(targets[i, j]):
                invalid[i] = 2
                return
        goal = wp.vec3(targets[i, 0], targets[i, 1], targets[i, 2])
        a = targets[i, 3]
        grasp = wp.clamp(targets[i, 4], 0.0, 1.0)
        blend = enable * grasp
        active = 1.0
    turn = wp.quat_to_matrix(wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), a))
    # Finite wrist/hand efforts are the only way the controller moves the cup.
    d = goal - (x[i, b] + m[i, b] * axis)
    u = wp.quat_from_matrix(turn * wp.transpose(m[i, b]))
    if u[3] < 0.0:
        u = -u
    e = wp.vec3(u[0], u[1], u[2]) * 2.0
    gain = blend * active * dt * speed
    err[i, 0] = clamp3(err[i, 0] + clamp3(d, 0.012) * gain, 0.030)
    err[i, 1] = clamp3(err[i, 1] + clamp3(e, 0.14) * gain, 0.55)
    center = goal + blend * (err[i, 0] + 0.25 * active * clamp3(d, 0.012))
    rot = rotate(blend * (err[i, 1] + 0.3 * active * clamp3(e, 0.20))) * turn
    drive(i, control, h, center + rot * (handle - axis), grasp, rot, xyz(rot))


@wp.func
def _pose(q: wp.array2d(dtype=float), i: int):
    return wp.transform(wp.vec3(q[i, 0], q[i, 1], q[i, 2]),
                        wp.quat(q[i, 4], q[i, 5], q[i, 6], q[i, 3]))


@wp.kernel(enable_backward=False)
def _sense(
    tick: wp.array(dtype=int), q: wp.array2d(dtype=float), v: wp.array2d(dtype=float),
    loads: wp.array2d(dtype=float), poses: wp.array2d(dtype=wp.transform),
    data: wp.array2d(dtype=float), stats: wp.array(dtype=_Grip),
):
    i = wp.tid()
    k = tick[i] + 1
    tick[i] = k
    pose = _pose(q, i)
    # Keep only an interval and its preceding endpoint per world. World zero
    # also supplies the complete 960 Hz contact record to the film exporter.
    poses[i, k % poses.shape[1]] = pose
    s = stats[i]
    if q[i, 2] > 0.01:
        s.airborne += 1
        if loads[i, 0] > 0.001 and loads[i, 1] > 0.001:
            s.opposed += 1
    z = wp.quat_rotate(wp.transform_get_rotation(pose), wp.vec3(0., 0., 1.))
    s.peak_tilt = wp.max(s.peak_tilt, wp.atan2(z[0], z[2]))
    s.collision = wp.max(s.collision, loads[i, 4])
    if k >= data.shape[0] - RATE // 4:
        s.late_support += loads[i, 3]
        for j in range(3):
            s.late_contact = wp.max(s.late_contact, loads[i, j])
    stats[i] = s
    if i == 0 and k < data.shape[0]:
        for j in range(q.shape[1]):
            data[k, j] = q[i, j]
        for j in range(loads.shape[1]):
            data[k, q.shape[1] + j] = loads[i, j]
        for j in range(7):
            data[k, q.shape[1] + loads.shape[1] + j] = v[i, 6 + j]


class CoupledHand(Carry):
    """Identical finger contacts and Panda servos to the ordinary pour."""

    def __init__(self, cfg, steps_per_interval):
        self.rate = RATE
        self.duration = float(cfg["sim"]["duration"])
        self.origin = np.array(cfg["motion"]["offset_zup"])
        self.steps_per_interval = steps_per_interval
        world = Glass(cfg)
        steps = round(RATE * self.duration)
        super().__init__(world, steps)
        self.fixture = fixture_setup(cfg, world, observe=self.observe)
        self.nq = world.model.nq
        self.err = wp.zeros((self.n, 2), dtype=wp.vec3, device=self.device)
        self.tick = wp.zeros(self.n, dtype=int, device=self.device)
        self.stats = wp.zeros(self.n, dtype=_Grip, device=self.device)
        self.residual = wp.zeros((self.n, 2), dtype=float, device=self.device)
        self.targets = wp.zeros((self.n, 5), dtype=float, device=self.device)
        self.override = wp.zeros(self.n, dtype=bool, device=self.device)
        self.poses = wp.empty((self.n, steps_per_interval + 1), dtype=wp.transform, device=self.device)
        self.parked = wp.transform(wp.vec3(*self.origin), wp.quat_identity())
        self._home = wp.array(world.data.qpos.astype(np.float32), dtype=float, device=self.device)
        self.reset_task()

    def reset_task(self):
        self.tick.zero_()
        self.stats.zero_()
        self.poses.fill_(self.parked)
        self.history.zero_()
        wp.copy(self.history.flatten(), self._home, count=self.nq)
        self.err.zero_()
        self.override.zero_()
        self.targets.zero_()
        self.residual.zero_()
        self.report = {}

    def command(self):
        d = self.rigid.data
        wp.launch(_command, self.n, inputs=[
            self.h, self.tick, self.goals, d.xpos, d.xmat, d.ctrl, self.err, self.b,
            self.handle, self.axis, self.rigid.dt, self.enable, self.speed, self.targets,
            self.override, self.rigid.invalid, self.residual,
        ], device=self.device)

    def feedback(self):
        d = self.rigid.data
        wp.launch(_sense, self.n, inputs=[
            self.tick, d.qpos, d.qvel, self.loads, self.poses, self.history, self.stats,
        ], device=self.device)

    def read_visible(self):
        self.world.data.time = float(self.tick[:1].numpy()[0]) / RATE

    def set_action(self, action, mask=None):
        """CUDA absolute pivot XYZ (m), Y rotation (rad) and grip closure."""
        if action is None:
            self.override.zero_()
            return
        if (not isinstance(action, wp.array) or action.dtype != wp.float32
                or action.device != self.device or action.shape != (self.n, 5)
                or not action.is_contiguous):
            raise ValueError("expected contiguous CUDA float32 actions of shape (N,5)")
        if mask is not None and (not isinstance(mask, wp.array) or mask.dtype != wp.bool
                                 or mask.device != self.device or mask.shape != (self.n,)
                                 or not mask.is_contiguous):
            raise ValueError("expected a contiguous CUDA bool mask of shape (N,)")
        wp.copy(self.targets, action)
        if mask is None:
            self.override.fill_(True)
        else:
            wp.copy(self.override, mask)

    def validate(self):
        self.rigid.validate()
        self.observe()
        lengths = self.tick.numpy()
        if np.any(lengths != self.history.shape[0] - 1):
            raise RuntimeError("grasp verification needs a complete interval in every world")
        tr = self.history.numpy()
        self.trace = tr
        self.loads_record = tr[:, self.nq:self.nq + 8]
        self.pose = tr[:, [0, 1, 2, 4, 5, 6, 3]].astype(float)
        # Use the original grasp acceptance function on the full world-zero record.
        from types import SimpleNamespace
        measured = SimpleNamespace(
            trace=tr, loads=self.loads_record, world=self.world, pose=self.pose,
            duration=self.duration, origin=self.origin,
        )
        self.report = HandMotion._report(measured)
        stats = self.stats.numpy()
        q = self.rigid.data.qpos.numpy()
        s = stats["airborne"]
        ok = ((s == 0) | (stats["opposed"] > 0.95 * s)) & (stats["collision"] < 0.01)
        if self.duration >= 8.0:
            upright = 1. - 2. * (q[:, 4]**2 + q[:, 5]**2)
            ok &= ((stats["late_contact"] < .01) & (stats["late_support"] > RATE // 4)
                   & (np.abs(q[:, 2]) < .002) & (upright > .999)
                   & (np.linalg.norm(q[:, :2] - self.origin[:2], axis=1) < .025)
                   & (stats["peak_tilt"] > np.deg2rad(65.)) & (s > 4 * RATE))
        self.report.update(worlds=self.n, successful_grasps=int(ok.sum()))
        if not self.report["success"] or not ok.all():
            raise RuntimeError(f"unstable free glass grip in worlds {np.flatnonzero(~ok)[:8]}")

    def pose_at(self, t):
        """Only the current endpoint is needed by the capture pose check."""
        q = self.rigid.data.qpos[:1].numpy()[0]
        return q[:3], q[[4, 5, 6, 3]]

    def register(self, frontend):
        HandMotion.register(self, frontend)

    def snapshot(self, frontend, t):
        self.fixture.snapshot(frontend, t)
