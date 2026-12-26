"""Coupled FR3 and Sharpa servo for a live articulated workpiece."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from .device_cut import CuttingWork, Process, account, brake
from litchisim.engine.backend.cuda_mj import CudaMjStep
from litchisim.engine.robot.panda_device import F, J67, V7, _project_null, xyzw


@wp.struct
class Arm:
    palm: int
    bottom: int
    top: int
    hinge: int
    hinge_q: int
    dt: F
    kp: F
    kd: F
    limit: F
    translation: F
    rotation: F
    integral: F
    zero: wp.quatd
    reference: V7
    path: wp.array2d(dtype=F)
    robot: wp.array(dtype=int)


@wp.struct
class Trace:
    step: int
    translation: wp.vec3d
    rotation: wp.vec3d
    friction: F
    error: F
    torque: F
    grip: wp.vec2d
    peak: F
    invalid: int


@wp.func
def _bounded(x: wp.vec3d, limit: F):
    return x * wp.min(F(1.), limit / wp.max(wp.length(x), F(1.e-12)))


@wp.func
def _rotation(delta: wp.quatd):
    q = delta
    if q[3] < F(0.):
        q = -q
    axis = wp.vec3d(q[0], q[1], q[2])
    return wp.normalize(axis) * (F(2.) * wp.atan2(wp.length(axis), q[3]))


@wp.kernel(enable_backward=False)
def _drive(p: Arm, state: wp.array(dtype=Trace), anchor: wp.array2d(dtype=wp.vec3),
           axis: wp.array2d(dtype=wp.vec3), xpos: wp.array2d(dtype=wp.vec3),
           xquat: wp.array2d(dtype=wp.quat), q: wp.array2d(dtype=float),
           v: wp.array2d(dtype=float), bias: wp.array2d(dtype=float), out: wp.array2d(dtype=float)):
    a = state[0]
    i = a.step
    if i >= p.path.shape[0]:
        a.invalid = 1
        state[0] = a
        return
    goal = wp.vec3d(p.path[i, 0], p.path[i, 1], p.path[i, 2])
    home = wp.vec3d(p.path[i, 3], p.path[i, 4], p.path[i, 5])
    wrist = wp.quatd(p.path[i, 6], p.path[i, 7], p.path[i, 8], p.path[i, 9])
    offset = _bounded(goal - wp.vec3d(xpos[0, p.bottom]), F(.012))
    turn = _bounded(_rotation(p.zero * wp.quat_inverse(xyzw(xquat[0, p.bottom]))), F(.15))
    a.translation = _bounded(a.translation + p.integral*p.dt*offset, F(.025))
    a.rotation = _bounded(a.rotation + p.integral*p.dt*turn, F(.25))
    rotvec = p.rotation * turn + a.rotation
    correction = wp.quat_from_axis_angle(wp.normalize(rotvec), wp.length(rotvec))
    target = goal + wp.quat_rotate(correction, home-goal) + p.translation * offset + a.translation
    actual = wp.vec3d(xpos[0, p.palm])
    dx = target - actual
    spin = _rotation(correction * wrist * wp.quat_inverse(xyzw(xquat[0, p.palm])))
    a.error = wp.length(dx)
    jac = J67()
    posture = V7()
    linear = wp.vec3d()
    angular = wp.vec3d()
    for j in range(7):
        direction = wp.vec3d(axis[0, j])
        tangent = wp.cross(direction, actual-wp.vec3d(anchor[0, j]))
        for k in range(3):
            jac[k, j] = tangent[k]
            jac[k+3, j] = direction[k]
        omega = F(v[0, j])
        linear += tangent * omega
        angular += direction * omega
        posture[j] = F(12.) * (p.reference[j] - F(q[0, j])) - F(3.) * omega
    force = F(2500.)*dx - F(90.)*linear
    moment = F(60.)*spin - F(6.)*angular
    null = _project_null(jac, posture)
    for j in range(7):
        u = F(bias[0, j]) + null[j]
        for k in range(3):
            u += jac[k, j]*force[k] + jac[k+3, j]*moment[k]
        limit = F(87.) if j < 4 else F(12.)
        out[0, j] = float(wp.clamp(u, -limit, limit))
    for j in range(7, 29):
        value = p.kp*(p.path[i, j+3]-F(q[0, j])) - p.kd*F(v[0, j]) + F(bias[0, j])
        torque = wp.clamp(value, -p.limit, p.limit)
        out[0, j] = float(torque)
        a.torque = wp.max(a.torque, wp.abs(torque))
    state[0] = a


FRICTION = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)


@wp.kernel(enable_backward=False)
def _reaction(p: Arm, state: wp.array(dtype=Trace), n: wp.array(dtype=int),
              kind: wp.array2d(dtype=int), index: wp.array2d(dtype=int), force: wp.array2d(dtype=float)):
    a = state[0]
    a.friction = F(0.)
    for j in range(wp.min(n[0], force.shape[1])):
        if kind[0, j] == FRICTION and index[0, j] == p.hinge:
            a.friction += F(force[0, j])
    state[0] = a


@wp.kernel(enable_backward=False)
def _read(p: Arm, work: Process, state: wp.array(dtype=Trace), q: wp.array2d(dtype=float),
          pos: wp.array2d(dtype=wp.vec3), basis: wp.array2d(dtype=wp.mat33),
          count: wp.array(dtype=int), pairs: wp.array(dtype=wp.vec2i), rows: wp.array2d(dtype=int),
          body: wp.array(dtype=int), force: wp.array2d(dtype=float)):
    a = state[0]
    a.step += 1
    account(work, F(q[0, p.hinge_q]), pos[0, p.top], basis[0, p.top], a.friction)
    a.grip = wp.vec2d()
    for i in range(wp.min(count[0], pairs.shape[0])):
        row = rows[i, 0]
        if row < 0 or row+2 >= force.shape[1]:
            continue
        pair = pairs[i]
        for j in range(2):
            link = body[pair[j]]
            other = body[pair[1-j]]
            if p.robot[other] and (link == p.bottom or link == p.top):
                w = wp.vec3d(F(force[0, row]), F(force[0, row+1]), F(force[0, row+2]))
                k = 0 if link == p.bottom else 1
                a.grip[k] += wp.length(w)
    a.peak = wp.max(a.peak, a.grip[0] + a.grip[1])
    state[0] = a


class Servo:
    def __init__(self, world, device):
        w = world
        m, robot = w.model, w.robot
        # Preserve the native contact margins. MuJoCo Warp supports them
        # only with single-point convex mesh contact.
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        self.cuda = CudaMjStep(m, w.data, device=device, num_envs=1, contacts=512, rows=2048, ccd_contacts=512)
        self.dev = self.cuda.device
        cfg = w.cfg["control"]
        if not (np.array_equal(robot.aq, np.arange(7)) and np.array_equal(robot.ad, robot.aq)
                and np.array_equal(robot.hq, np.arange(7, 29)) and np.array_equal(robot.hd, robot.hq)):
            raise ValueError("expected seven arm hinges followed by 22 finger joints")
        p = Arm()
        p.palm, p.bottom, p.top = robot.palm, w.bottom, w.top
        p.hinge, p.hinge_q, p.dt = w.card.hinge_dof, w.hinge_q, w.h
        p.kp = cfg.get("finger_kp", 10.)
        p.kd = cfg.get("finger_kd", .2)
        p.limit = cfg.get("finger_torque_limit_Nm", 1.2) if cfg.get("finger_torque_enabled", True) else 0.
        p.translation = cfg.get("tool_position_gain", 3.)
        p.rotation = cfg.get("tool_rotation_gain", 3.)
        p.integral = cfg.get("tool_integral_gain_s", 8.)
        p.reference = V7(*robot.reference)
        p.zero = wp.quatd(*w.tool_rotation.as_quat())
        p.robot = wp.array(np.isin(np.arange(m.nbody), list(w.robot_bodies)).astype(np.int32),
                           dtype=int, device=self.dev)
        n = round(w.cfg["sim"]["duration"]/w.dt) * w.substeps
        path = np.empty((n, 32))
        lower, upper = m.jnt_range[robot.hand_joints].T
        self.phases = []
        for i in range(n):
            t = i*w.h
            position, rotation, fingers = w.target(t)
            path[i] = np.r_[w.tool_goal(t), position, Rotation.from_matrix(rotation).as_quat(),
                            np.clip(fingers, lower, upper)]
            self.phases.append(w.phase)
        w.phase = self.phases[0]
        p.path = wp.array(path, dtype=F, device=self.dev)
        self.params = p
        self.work = CuttingWork(w.card, self.dev)
        self.trace = wp.zeros(1, dtype=Trace, device=self.dev)
        self.bodies = wp.array(m.geom_bodyid, dtype=int, device=self.dev)
        self.cuda.evaluate()

    def _integrate(self):
        r, p = self.cuda, self.params
        d = r.data
        wp.launch(brake, 1, device=self.dev,
                  inputs=[self.work.params, p.hinge, d.qvel, r.model.dof_frictionloss])
        wp.launch(_drive, 1, device=self.dev, inputs=[p, self.trace, d.xanchor, d.xaxis,
                  d.xpos, d.xquat, d.qpos, d.qvel, d.qfrc_bias, d.qfrc_applied])
        r.integrate()
        r.check_step()
        wp.launch(_reaction, 1, device=self.dev,
                  inputs=[p, self.trace, d.nefc, d.efc.type, d.efc.id, d.efc.force])
        r.evaluate()
        wp.launch(_read, 1, device=self.dev, inputs=[p, self.work.params, self.trace, d.qpos, d.xpos, d.xmat,
                  d.nacon, d.contact.geom, d.contact.efc_address, self.bodies, d.efc.force])

    def step(self, card):
        if (self.cuda.steps+1) % 4 == 0:
            self.work.sample(card)
        card.apply(self.cuda.steps * self.cuda.dt)
        self.cuda.step(self._integrate)

    def observe(self, w):
        r = self.cuda
        self.work.observe(w.card)
        a = self.trace.numpy()[0]
        if a["invalid"] or a["step"] != r.steps:
            raise RuntimeError("CUDA controller exhausted the configured path")
        w.phase = self.phases[r.steps-1]
        w.bottom_grip_force, w.top_grip_force = map(float, a["grip"])
        w.grip_force = w.bottom_grip_force + w.top_grip_force
        w.peak_grip_force = float(a["peak"])
        w.palm_error = float(a["error"])
        w.robot.maximum_torque = float(a["torque"])
        self.cuda.validate()
        self.cuda.observe(w.data)
        w.data.xpos[:] = self.cuda.data.xpos.numpy()[0]
        w.data.xmat[:] = self.cuda.data.xmat.numpy()[0].reshape(-1, 9)
