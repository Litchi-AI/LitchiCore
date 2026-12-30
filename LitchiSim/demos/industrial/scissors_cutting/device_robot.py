"""Coupled FR3 and Sharpa servo for a live articulated workpiece."""
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from .device_cut import Closure, CuttingWork, Process, account, brake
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
    action: wp.array2d(dtype=float)
    neutral: wp.vec3d
    wrist: wp.quatd
    fingers: wp.array(dtype=F)
    stride: int


@wp.struct
class Trace:
    step: int
    reset_step: int
    translation: wp.vec3d
    rotation: wp.vec3d
    friction: F
    error: F
    torque: F
    grip: wp.vec2d
    peak: F
    tool_peak: F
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
    e = wp.tid()
    a = state[e]
    i = a.step
    if i >= p.path.shape[0]:
        a.invalid = 1
        state[e] = a
        return
    goal = wp.vec3d(p.path[i, 0], p.path[i, 1], p.path[i, 2])
    home = wp.vec3d(p.path[i, 3], p.path[i, 4], p.path[i, 5])
    wrist = wp.quatd(p.path[i, 6], p.path[i, 7], p.path[i, 8], p.path[i, 9])
    action = wp.vec3d(F(p.action[e, 1]), F(p.action[e, 2]), F(p.action[e, 3]))
    close = F(p.action[e, 0])
    if not wp.isfinite(action) or not wp.isfinite(close) or close < F(0.) or close > F(1.):
        a.invalid = 1
        state[e] = a
        return
    if close != F(1.):
        home = wp.lerp(goal+p.neutral, home, close)
        wrist = wp.quat_slerp(p.wrist, wrist, close)
    goal += action
    home += action
    offset = _bounded(goal - wp.vec3d(xpos[e, p.bottom]), F(.012))
    turn = _bounded(_rotation(p.zero * wp.quat_inverse(xyzw(xquat[e, p.bottom]))), F(.15))
    a.translation = _bounded(a.translation + p.integral*p.dt*offset, F(.025))
    a.rotation = _bounded(a.rotation + p.integral*p.dt*turn, F(.25))
    rotvec = p.rotation * turn + a.rotation
    correction = wp.quat_from_axis_angle(wp.normalize(rotvec), wp.length(rotvec))
    target = goal + wp.quat_rotate(correction, home-goal) + p.translation * offset + a.translation
    actual = wp.vec3d(xpos[e, p.palm])
    dx = target - actual
    spin = _rotation(correction * wrist * wp.quat_inverse(xyzw(xquat[e, p.palm])))
    a.error = wp.length(dx)
    jac = J67()
    posture = V7()
    linear = wp.vec3d()
    angular = wp.vec3d()
    for j in range(7):
        direction = wp.vec3d(axis[e, j])
        tangent = wp.cross(direction, actual-wp.vec3d(anchor[e, j]))
        for k in range(3):
            jac[k, j] = tangent[k]
            jac[k+3, j] = direction[k]
        omega = F(v[e, j])
        linear += tangent * omega
        angular += direction * omega
        posture[j] = F(12.) * (p.reference[j] - F(q[e, j])) - F(3.) * omega
    force = F(2500.)*dx - F(90.)*linear
    moment = F(60.)*spin - F(6.)*angular
    null = _project_null(jac, posture)
    for j in range(7):
        u = F(bias[e, j]) + null[j]
        for k in range(3):
            u += jac[k, j]*force[k] + jac[k+3, j]*moment[k]
        limit = F(87.) if j < 4 else F(12.)
        out[e, j] = float(wp.clamp(u, -limit, limit))
    for j in range(7, 29):
        finger = p.path[i, j+3]
        if close != F(1.):
            finger = wp.lerp(p.fingers[j-7], finger, close)
        value = p.kp*(finger-F(q[e, j])) - p.kd*F(v[e, j]) + F(bias[e, j])
        torque = wp.clamp(value, -p.limit, p.limit)
        out[e, j] = float(torque)
        a.torque = wp.max(a.torque, wp.abs(torque))
    state[e] = a


FRICTION = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)


@wp.kernel(enable_backward=False)
def _reaction(p: Arm, state: wp.array(dtype=Trace), n: wp.array(dtype=int),
              kind: wp.array2d(dtype=int), index: wp.array2d(dtype=int), force: wp.array2d(dtype=float)):
    e = wp.tid()
    a = state[e]
    a.friction = F(0.)
    for j in range(wp.min(n[e], force.shape[1])):
        if kind[e, j] == FRICTION and index[e, j] == p.hinge:
            a.friction += F(force[e, j])
    state[e] = a


@wp.kernel(enable_backward=False)
def _grip(p: Arm, count: wp.array(dtype=int), worlds: wp.array(dtype=int),
          pairs: wp.array(dtype=wp.vec2i), rows: wp.array2d(dtype=int),
          body: wp.array(dtype=int), force: wp.array2d(dtype=float), loads: wp.array2d(dtype=F)):
    i = wp.tid()
    if i >= count[0]:
        return
    row = rows[i, 0]
    if row < 0 or row+2 >= force.shape[1]:
        return
    e = worlds[i]
    pair = pairs[i]
    for j in range(2):
        link = body[pair[j]]
        other = body[pair[1-j]]
        if p.robot[other] and (link == p.bottom or link == p.top):
            w = wp.vec3d(F(force[e, row]), F(force[e, row+1]), F(force[e, row+2]))
            k = 0 if link == p.bottom else 1
            wp.atomic_add(loads, e, k, wp.length(w))


@wp.kernel(enable_backward=False)
def _read(p: Arm, work: Process, state: wp.array(dtype=Trace), q: wp.array2d(dtype=float),
          pos: wp.array2d(dtype=wp.vec3), basis: wp.array2d(dtype=wp.mat33),
          loads: wp.array2d(dtype=F)):
    e = wp.tid()
    a = state[e]
    a.step += 1
    account(work, e, F(q[e, p.hinge_q]), pos[e, p.top], basis[e, p.top], a.friction)
    a.grip = wp.vec2d(loads[e, 0], loads[e, 1])
    a.peak = wp.max(a.peak, a.grip[0]+a.grip[1])
    if a.step%p.stride == 0 and a.step < p.path.shape[0]:
        i = a.step
        goal = wp.vec3d(p.path[i, 0], p.path[i, 1], p.path[i, 2])
        a.tool_peak = wp.max(a.tool_peak, wp.length(wp.vec3d(pos[e, p.bottom])-goal))
    state[e] = a


@wp.kernel(enable_backward=False)
def _restore_rows(mask: wp.array(dtype=bool), src: wp.array2d(dtype=Any), dst: wp.array2d(dtype=Any)):
    e, j = wp.tid()
    if mask[e]:
        dst[e, j] = src[e, j]


@wp.kernel(enable_backward=False)
def _restart(mask: wp.array(dtype=bool), state: wp.array(dtype=Trace), steps: int,
             invalid: wp.array(dtype=int), work: Process, initial: wp.array(dtype=Closure),
             hull_errors: wp.array(dtype=int), peak: wp.array(dtype=F), size: wp.array(dtype=int),
             prior: wp.array(dtype=int)):
    e = wp.tid()
    if mask[e]:
        a = Trace()
        a.reset_step = steps
        state[e] = a
        invalid[e] = 0
        work.state[e] = initial[e]
        work.pending[e] = 0
        for j in range((work.path.shape[0]-1)*2):
            hull_errors[e*2*(work.path.shape[0]-1)+j] = 0
        peak[e] = F(0.)
        size[e] = 0
        prior[e] = 0


class Servo:
    def __init__(self, world, device):
        w = world
        m, robot = w.model, w.robot
        # Preserve the native contact margins. MuJoCo Warp supports them
        # only with single-point convex mesh contact.
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        self.n = n = w.num_envs
        self.cuda = CudaMjStep(m, w.data, device=device, num_envs=n, contacts=128,
                               rows=512, ccd_contacts=128, batch_sizes={"dof_frictionloss": n})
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
        p.action = wp.empty((n, 4), dtype=float, device=device)
        self.default_action = wp.array(w.actions, dtype=float, device=device)
        self.loads = wp.zeros((n, 2), dtype=F, device=device)
        p.stride = w.substeps
        p.neutral = wp.vec3d(*w.tool_rotation.apply(w.relative_positions[0]))
        p.wrist = wp.quatd(*(w.tool_rotation*w.relative_slerp(0.)).as_quat())
        p.fingers = wp.array(w.grips[0], dtype=F, device=device)
        n = round(w.cfg["sim"]["duration"]/w.dt) * w.substeps
        path = np.empty((n+1, 32))
        lower, upper = m.jnt_range[robot.hand_joints].T
        self.phases = []
        for i in range(n+1):
            t = i*w.h
            position, rotation, fingers = w.target(t)
            path[i] = np.r_[w.tool_goal(t), position, Rotation.from_matrix(rotation).as_quat(),
                            np.clip(fingers, lower, upper)]
            self.phases.append(w.phase)
        w.phase = self.phases[0]
        p.path = wp.array(path, dtype=F, device=self.dev)
        self.params = p
        self.work = CuttingWork(w.card, self.dev, self.cuda.data)
        self.trace = wp.zeros(self.n, dtype=Trace, device=self.dev)
        self.bodies = wp.array(m.geom_bodyid, dtype=int, device=self.dev)
        self.initial_loss = wp.clone(self.cuda.model.dof_frictionloss)
        self.card = w.card
        self.reset_rows = None

    def reset(self, mask=None):
        if mask is not None:
            self._restart(mask)
            return
        self.divergent = False
        self.work.reset()
        self.trace.zero_()
        wp.copy(self.params.action, self.default_action)
        wp.copy(self.cuda.model.dof_frictionloss, self.initial_loss)
        self.cuda.data.xfrc_applied.zero_()
        self.cuda.data.qfrc_applied.zero_()
        self.cuda.reset()
        self.card.contact.reset()
        if self.reset_rows is None:
            # Save only the derived quantities read before the next forward
            # pass. Evaluating an extra solve in a live neighbor would alter
            # its warm start even if its integration state were restored.
            r, d = self.cuda, self.cuda.data
            self.reset_rows = [(r.initial_q, d.qpos), (r.initial_v, d.qvel),
                               (self.initial_loss, r.model.dof_frictionloss),
                               (self.default_action, self.params.action)]
            for value in (d.qacc, d.qacc_warmstart, d.xpos, d.xquat, d.xmat, d.xipos,
                          d.xanchor, d.xaxis, d.geom_xpos, d.geom_xmat, d.qfrc_bias):
                self.reset_rows.append((wp.clone(value), value))

    def _restart(self, mask):
        r, work, contact = self.cuda, self.work, self.card.contact.params
        self.divergent |= r.steps%4 != 0
        r.solver.import_mujoco()[1].reset_data(r.model, r.data, reset=mask)
        for src, dst in self.reset_rows:
            wp.launch(_restore_rows, dst.shape, inputs=[mask, src, dst])
        wp.launch(_restart, self.n, inputs=[mask, self.trace, r.steps, r.invalid, work.params,
                  work.initial, work.sweep.hulls.invalid, contact.peak, contact.size, contact.prior_size])

    def _integrate(self):
        r, p = self.cuda, self.params
        d = r.data
        self.card.batch.step(self.card.contact)
        wp.launch(brake, self.n, device=self.dev,
                  inputs=[self.work.params, p.hinge, d.qvel, r.model.dof_frictionloss])
        wp.launch(_drive, self.n, device=self.dev, inputs=[p, self.trace, d.xanchor, d.xaxis,
                  d.xpos, d.xquat, d.qpos, d.qvel, d.qfrc_bias, d.qfrc_applied])
        r.integrate()
        r.check_step()
        wp.launch(_reaction, self.n, device=self.dev,
                  inputs=[p, self.trace, d.nefc, d.efc.type, d.efc.id, d.efc.force])
        r.evaluate()
        r.check_step()
        self.loads.zero_()
        wp.launch(_grip, d.naconmax, device=self.dev, inputs=[p, d.nacon, d.contact.worldid, d.contact.geom,
                  d.contact.efc_address, self.bodies, d.efc.force, self.loads])
        wp.launch(_read, self.n, device=self.dev, inputs=[p, self.work.params, self.trace,
                  d.qpos, d.xpos, d.xmat, self.loads])

    def step(self):
        if self.divergent or (self.cuda.steps+1) % 4 == 0:
            self.work.sample()
        self.cuda.step(self._integrate)

    def observe(self, w):
        r = self.cuda
        self.work.observe(w.card)
        a = self.trace[:1].numpy()[0]
        if a["invalid"] or a["step"]+a["reset_step"] != r.steps:
            raise RuntimeError("CUDA controller exhausted the configured path")
        w.phase = self.phases[max(int(a["step"])-1, 0)]
        w.bottom_grip_force, w.top_grip_force = map(float, a["grip"])
        w.grip_force = w.bottom_grip_force + w.top_grip_force
        w.peak_grip_force = float(a["peak"])
        w.palm_error = float(a["error"])
        w.robot.maximum_torque = float(a["torque"])
        self.cuda.observe(w.data)
        w.data.time = int(a["step"])*w.h
        w.data.xpos[:] = self.cuda.data.xpos[:1].numpy()[0]
        w.data.xmat[:] = self.cuda.data.xmat[:1].numpy()[0].reshape(-1, 9)
