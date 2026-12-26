"""CUDA tracking for the live FR3 pinch and lift in the board fixture."""
import numpy as np
import warp as wp

from litchisim.engine.robot.workcell.fr3_device import Arm, D, Joints, forward


def calibrate(cell, device):
    """Measure the chain in the live hand TCP convention, preserving both IK margins."""
    side = "left"
    k = cell.ik
    k._forward(cell.target)
    tcp = k._pose(side)
    arm = Arm()
    arm.flange = wp.transformd(wp.vec3d(*tcp[:3]), wp.quatd(*tcp[3:]))
    ids = cell.arm[side]
    joints = cell.act_joint[ids]
    arm.reference = Joints(*cell.target[ids])
    lo, hi = cell.model.jnt_range[joints].T.copy()
    sim = cell.cfg["sim"]
    margin = float(sim.get("left_ik_margin", sim["ik_margin"])) * (hi - lo)
    arm.lower = Joints(*(lo + margin))
    arm.upper = Joints(*(hi - margin))
    arm.anchors = wp.array(k.data.xanchor[joints], dtype=wp.vec3d, device=device)
    arm.axes = wp.array(k.data.xaxis[joints], dtype=wp.vec3d, device=device)
    return arm


@wp.func
def _rotvec(dq: wp.quatd):
    q = wp.normalize(dq)
    if q[3] < D(0.):
        q = -q
    vec = wp.vec3d(q[0], q[1], q[2])
    mag = wp.length(vec)
    return vec * (D(2.) * wp.atan2(mag, q[3]) / wp.max(mag, D(1.e-25)))


@wp.func
def _error(arm: Arm, target: wp.transformd, q: Joints):
    flange, jac = forward(arm, q)
    pos = wp.transform_get_translation(target) - wp.transform_get_translation(flange)
    rot = _rotvec(wp.transform_get_rotation(target) * wp.quat_inverse(wp.transform_get_rotation(flange)))
    return pos, rot, jac


Normal = wp.types.matrix(shape=(7, 7), dtype=D)


@wp.func
def _bounded_step(a: Normal, b: Joints, arm: Arm, q: Joints):
    # The unconstrained damped step may go outside the retained joint range.
    # Pin the first blocking joint at the limit and solve again for the others.
    x = Joints()
    for sweep in range(8):
        l = Normal()
        x = b
        for i in range(7):
            for j in range(i + 1):
                h = a[i, j]
                for k in range(j):
                    h -= l[i, k] * l[j, k]
                if j == i:
                    l[i, i] = wp.sqrt(h)
                else:
                    l[i, j] = h / l[j, j]
                    x[i] -= l[i, j] * x[j]
            x[i] /= l[i, i]
        for i in range(6, -1, -1):
            for k in range(i + 1, 7):
                x[i] -= l[k, i] * x[k]
            x[i] /= l[i, i]
        hit = int(-1)
        cutoff = D(1.)
        offset = D(0.)
        for j in range(7):
            dz = wp.clamp(q[j]+x[j], arm.lower[j], arm.upper[j]) - q[j]
            if wp.abs(x[j]) > wp.abs(dz) + D(1.e-11) and wp.abs(dz/x[j]) < cutoff:
                hit = j
                cutoff = wp.abs(dz/x[j])
                offset = dz
        if hit < 0:
            break
        for j in range(7):
            b[j] -= a[j, hit] * offset
            a[j, hit] = D(0.)
            a[hit, j] = D(0.)
        a[hit, hit] = D(1.)
        b[hit] = offset
    return x


@wp.func
def _track(arm: Arm, target: wp.transformd, seed: Joints):
    # The prescribed right arm and initial pose use Cell.solve at setup.
    # For the warm-started left arm retain exactly the TCP weights, midpoint
    # and prior-joint regularization of that bounded least squares problem.
    q = seed
    for step in range(15):
        pos, rot, jac = _error(arm, target, q)
        if wp.length(pos) + D(.05)*wp.length(rot) < D(5.e-9):
            break
        for i in range(3, 6):
            for j in range(7):
                jac[i, j] *= D(.15)
        rot *= D(.15)
        err = wp.spatial_vectord(pos[0], pos[1], pos[2], rot[0], rot[1], rot[2])
        a = wp.transpose(jac) * jac
        b = wp.transpose(jac) * err
        for j in range(7):
            mid = (arm.upper[j] + arm.lower[j]) * D(.5)
            w = D(1.e-5) / (arm.upper[j] - arm.lower[j])
            a[j, j] += D(9.e-8) + w*w
            b[j] += D(9.e-8)*(seed[j] - q[j]) + w*w*(mid - q[j])
        dx = _bounded_step(a, b, arm, q)
        if wp.length(dx) < D(1.e-8):
            break
        q += dx
    pos, rot, jac = _error(arm, target, q)
    return q, wp.length(pos) + D(.05)*wp.length(rot)

V = wp.vec3d
R = wp.quatd
T = wp.transformd
P = wp.transform_get_translation
Q = wp.transform_get_rotation
rotate = wp.quat_rotate


@wp.struct
class Path:
    start: T
    bottom: V
    pivot: V
    height: D
    carry: D
    begin: D
    hover: D
    lower: D
    press: D
    ramp: D
    offset: D
    force: D
    admittance: D
    half: D
    initial: T
    release: D
    rise: D
    lifting: int


@wp.struct
class Feedback:
    goal: Joints
    prior: Joints
    command: T
    grasp: T
    previous: T
    adjustment: T
    carrying: int
    pressing: int
    peak_error: D
    lift_start: T
    lift_initial: T


@wp.func
def _ease(s: D):
    u = wp.clamp(s, D(0.), D(1.))
    return u*u*u*(D(10.) - D(15.)*u + D(6.)*u*u)


@wp.func
def _clamp(v: V, cap: D):
    return V(wp.clamp(v[0], -cap, cap), wp.clamp(v[1], -cap, cap), wp.clamp(v[2], -cap, cap))


@wp.func
def _rotation(v: V):
    angle = wp.length(v)
    factor = wp.sin(angle * D(.5)) / wp.max(angle, D(1.e-24))
    a = v * factor
    return R(a[0], a[1], a[2], wp.cos(angle * D(.5)))


@wp.func
def _correct(desired: R, measured: R, gain: D):
    return _rotation(_clamp(gain * _rotvec(desired * wp.quat_inverse(measured)), D(.003)))


@wp.func
def _carry(path: Path, f: Feedback, t: D, end: D, board: T):
    if f.carrying == 0:
        f.grasp = board
        f.previous = board
        f.carrying = 1
    high = path.bottom + V(D(0.), D(0.), D(.0755))
    u = _ease((end - path.carry)/(path.hover - path.carry))
    p = P(f.grasp) + u*(high - P(f.grasp)) + _ease((end - path.lower)/(path.press - path.lower))*(path.bottom - high)
    r = _rotation((D(1.) - u) * _rotvec(Q(f.grasp)))
    # During lowering use the edge at the wet seam to measure lateral error.
    edge = V()
    kp = D(.05)
    kr = D(.03)
    if t >= path.lower:
        edge[2] = -path.half
        kp = D(.2)
        kr = D(.5)
    err = wp.transform_point(f.previous, edge) - wp.transform_point(board, edge)
    if t >= path.press - D(.5):
        err[2] = D(0.)
    dp = p - P(f.previous) + _clamp(kp * err, D(.0004))
    dr = (r * wp.quat_inverse(Q(f.previous))) * _correct(Q(f.previous), Q(board), kr)
    f.previous = T(p, r)
    f.command = T(P(board) + rotate(dr, P(f.command)-P(board)) + dp, wp.normalize(dr * Q(f.command)))
    return f


@wp.func
def _press(path: Path, f: Feedback, end: D, board: T, hand_load: D):
    if f.pressing == 0:
        f.grasp = f.command
        f.pressing = 1
    u = _ease((end - path.press)/path.ramp)
    edge = V(D(0.), D(0.), -path.half)
    dp = D(.2) * (path.bottom + edge - wp.transform_point(board, edge))
    dp[2] = -wp.clamp(path.admittance*(hand_load + path.force*u), D(-.0003), D(.0003))
    p = P(f.adjustment) + _clamp(dp, D(.0004))
    p[2] = wp.max(p[2], -path.offset)
    r = wp.normalize(_correct(wp.quat_identity(dtype=D), Q(board), D(.5)) * Q(f.adjustment))
    f.adjustment = T(p, r)
    target = path.pivot + rotate(r, P(f.grasp)-path.pivot) + p
    target[2] -= path.offset*u
    f.command = T(target, wp.normalize(r*Q(f.grasp)))
    return f


@wp.func
def _lift(path: Path, f: Feedback, t: D, end: D, board: T):
    p = P(f.adjustment)
    r = Q(f.adjustment)
    if t >= path.release:
        err = P(path.initial) - P(board)
        err[2] += path.height * _ease((t - path.release)/path.rise)
        p += _clamp(D(.2)*err, D(.0005))
        r = wp.normalize(_correct(Q(path.initial), Q(board), D(.2))*r)
        f.adjustment = T(p, r)
    target = P(path.initial) + rotate(r, P(path.start)-P(path.initial)) + p
    target[2] += path.height * _ease((end - path.release)/path.rise)
    f.command = T(target, wp.normalize(r*Q(path.start)))
    return f


@wp.kernel
def _plan(path: Path, state: wp.array(dtype=Feedback), arm: Arm, t: D, dt: D, body: int,
          pos: wp.array2d(dtype=wp.vec3), mat: wp.array2d(dtype=wp.mat33),
          readings: wp.array(dtype=float), invalid: wp.array(dtype=int)):
    f = state[0]
    f.prior = f.goal
    end = t + dt
    if path.lifting == 0 and end <= path.begin:
        state[0] = f
        return
    board = T(V(pos[0, body]), wp.normalize(wp.quat_from_matrix(wp.mat33d(mat[0, body]))))
    if path.lifting == 1:
        path.start = f.lift_start
        path.initial = f.lift_initial
        f = _lift(path, f, t, end, board)
    elif t < path.carry - D(1.e-7):
        p = P(path.start)
        p[2] += path.height * _ease((end-path.begin)/(path.carry-path.begin))
        f.command = T(p, Q(path.start))
    elif t >= path.press - D(1.e-8):
        f = _press(path, f, end, board, D(readings[3]))
    else:
        f = _carry(path, f, t, end, board)
    goal, error = _track(arm, f.command, f.prior)
    if not wp.isfinite(error) or error > D(.001):
        wp.atomic_max(invalid, 0, 4)
        return
    if path.lifting == 0:
        for j in range(7):
            goal[j] = f.prior[j] + wp.clamp(goal[j] - f.prior[j], D(-.025), D(.025))
    f.goal = goal
    f.peak_error = wp.max(f.peak_error, error)
    state[0] = f

@wp.struct
class Inputs:
    source: wp.array2d(dtype=wp.vec2)
    # Seven arm actuators, 22 loaded fingers, seven bottle joints and a fixed hand.
    role: wp.array(dtype=wp.vec2i)
    qadr: wp.array(dtype=int)
    closed: wp.array(dtype=D)
    loaded: wp.array(dtype=D)
    start: wp.array(dtype=wp.vec2)
    preload: D
    gain: D
    jaw: D
    dt: D


@wp.kernel
def _load_hand(g: Inputs, q: wp.array2d(dtype=float)):
    j = wp.tid()
    g.loaded[j] = D(q[0, g.qadr[j]])


@wp.kernel
def _commands(path: Path, g: Inputs, state: wp.array(dtype=Feedback), t: D, first: int,
              dst: wp.array2d(dtype=wp.vec2), ramp: wp.array(dtype=wp.vec2)):
    i, j = wp.tid()
    role = g.role[j]
    out = g.start[j]
    phase = t + D(i)*g.dt
    gain = D(1.)
    jaw = D(0.)
    fingers = D(1.)
    if path.lifting == 0:
        z = _ease((phase-path.press)/path.ramp)
        gain += (g.gain - D(1.))*z
        fingers = (D(1.) + (g.preload - D(1.))*z)/gain
        if role[0] == 2:
            out = g.source[first+i, role[1]]
    else:
        gain = g.gain
        z = _ease(phase/path.release)
        fingers += g.preload*z
        jaw = g.jaw*z
    if j == 0:
        ramp[i] = wp.vec2(float(gain), float(jaw))
    k = role[1]
    if role[0] == 0:
        u = D(i+1)/D(dst.shape[0])
        a = state[0].prior[k]
        dx = state[0].goal[k] - a
        vel = D(30.)*u*u*(D(1.)-u)*(D(1.)-u)*dx/(D(dst.shape[0])*g.dt)
        out = wp.vec2(float(a + _ease(u)*dx), float(vel))
    elif role[0] == 1:
        v = g.closed[k]
        if path.lifting == 1 or state[0].pressing == 1:
            v = g.loaded[k] + (v - g.loaded[k])*fingers
        out = wp.vec2(float(v), 0.)
    dst[i, j] = out


def _pose(point, rot):
    return T(V(*point), R(*rot.as_quat()))


@wp.kernel(enable_backward=False)
def _transfer(qmap: wp.array(dtype=int), vmap: wp.array(dtype=int),
              q0: wp.array2d(dtype=float), v0: wp.array2d(dtype=float),
              q: wp.array2d(dtype=float), v: wp.array2d(dtype=float), pose: wp.array(dtype=D)):
    i = wp.tid()
    if i < qmap.shape[0]:
        j = qmap[i]
        q[0, j] = q0[0, i]
        pose[j] = D(q0[0, i])
    if i < vmap.shape[0]:
        v[0, vmap[i]] = v0[0, i]


@wp.kernel(enable_backward=False)
def _release_target(g: Inputs, last: wp.array2d(dtype=wp.vec2), q: wp.array2d(dtype=float)):
    j = wp.tid()
    cmd = last[last.shape[0]-1, j]
    g.start[j] = cmd
    role = g.role[j]
    if role[0] == 1:
        k = role[1]
        g.loaded[k] = D(q[0, g.qadr[k]])
        g.closed[k] = D(cmd[0])


@wp.kernel(enable_backward=False)
def _release_pose(arm: Arm, target: wp.array(dtype=wp.vec2), left: wp.array(dtype=int),
                  body: int, pos: wp.array2d(dtype=wp.vec3), mat: wp.array2d(dtype=wp.mat33),
                  state: wp.array(dtype=Feedback)):
    q = Joints()
    for i in range(7):
        q[i] = D(target[left[i]][0])
    tcp, jac = forward(arm, q)
    f = state[0]
    f.goal = q
    f.command = tcp
    f.lift_start = tcp
    f.lift_initial = T(V(pos[0, body]), wp.normalize(wp.quat_from_matrix(wp.mat33d(mat[0, body]))))
    state[0] = f


def _joint_map(seated, released, velocity):
    """Map every existing joint by name. The lower board starts in its fixture."""
    size = seated.nv if velocity else seated.nq
    slots = np.full(size, -1, dtype=np.int32)
    for j in range(seated.njnt):
        name = seated.joint(j).name
        if not name:
            raise ValueError("all press joints need a name for release")
        dst = released.joint(name).id
        if released.jnt_type[dst] != seated.jnt_type[j]:
            raise ValueError(f"joint type changed at release: {name}")
        indices = seated.jnt_dofadr if velocity else seated.jnt_qposadr
        start = indices[j]
        end = indices[j+1] if j+1 < seated.njnt else size
        offset = released.jnt_dofadr[dst] if velocity else released.jnt_qposadr[dst]
        slots[start:end] = np.arange(offset, offset+end-start)
    if np.min(slots) < 0 or len(set(slots)) != size:
        raise ValueError("incomplete joint map at release")
    return slots



class Controller:
    """Update targets once per frame and interpolate them on the rigid step clock."""

    def __init__(self, shot, *, lifting=False):
        c = shot.cell
        self.rigid = g = c.gpu
        dev = g.device
        self.arm = calibrate(c, dev)
        cfg = c.cfg
        fps = float(cfg["render"]["fps"])
        self.dt = 1./fps
        n = self.n = round(self.dt / c.dt)
        if n % g.block:
            raise ValueError("nonintegral number of MPM intervals per frame")
        self.frame = 0
        self.under_load = False
        a, b = cfg["scene"]["board_a"], cfg["scene"]["board_b"]
        sh = cfg["shot"]
        imp = sh["press_impedance"]
        p = self.path = Path()
        p.lifting = int(lifting)
        p.half = b["size"][2]/2
        p.bottom = V(*(np.array(a["center"]) + [0., 0., a["size"][2]/2+b["size"][2]/2+.0005]))
        p.pivot = V(*(np.array(a["center"]) + [0., 0., a["size"][2]/2+b["size"][2]-cfg["grasp"]["grip_depth"]]))
        p.begin = sh["t"]["board_start"]
        p.carry, p.hover, p.lower, p.press = [sh["t"][k] for k in ("carry","hover","lower","press")]
        p.ramp, p.offset, p.force, p.admittance = [imp[k] for k in ("ramp","offset","force_n","admittance")]
        inp = self.inputs = Inputs()
        inp.gain = imp["kp_scale"]
        inp.dt = c.dt
        if lifting:
            lift = cfg["lift"]
            p.release = lift["release_s"]
            p.rise = lift["rise_s"]
            p.height = lift["height_m"]
            p.start = T(V(), R(0., 0., 0., 1.))
            inp.jaw = lift["jaw_open_m"]
            inp.preload = shot.load_ratio
            inp.loaded = wp.empty(len(c.hand['left']), dtype=D, device=dev)
            inp.closed = wp.empty_like(inp.loaded)
            inp.source = wp.zeros((1, 7), dtype=wp.vec2, device=dev)
        else:
            p.height = sh["lift_height"]
            p.start = _pose(shot.motion.start, shot.motion.rotation)
            inp.preload = imp["grip_preload_scale"]
            inp.loaded = wp.zeros(len(c.hand["left"]), dtype=D, device=dev)
            inp.closed = wp.array(shot.motion.closed, dtype=D, device=dev)
            # Only the right-hand bottle track is independent of board feedback.
            count = (int(np.ceil(sh["duration"]*fps)) + 1) * n
            clock = np.empty(count)
            clock[0] = 0.
            clock[1:] = np.cumsum(np.full(count-1, c.dt))
            source = np.stack([np.stack([np.interp(clock, shot.ik_t, v[:, j]) for j in range(7)],
                                         axis=1) for v in (shot.ik_q, shot.ik_v)], axis=2)
            inp.source = wp.array(source, dtype=wp.vec2, device=dev)
        roles = np.full((g.n, 2), -1, dtype=np.int32)
        for j, group in enumerate((c.arm["left"], c.hand["left"], c.arm["right"])):
            roles[group] = np.c_[np.full(len(group), j), np.arange(len(group))]
        inp.role = wp.array(roles, dtype=wp.vec2i, device=dev)
        inp.start = wp.array(np.c_[c.target, c.target_velocity], dtype=wp.vec2, device=dev)
        inp.qadr = wp.array(c.qadr[c.hand["left"]], dtype=int, device=dev)
        f = Feedback()
        f.goal = self.arm.reference
        f.command = p.start
        f.adjustment = T(V(), R(0., 0., 0., 1.))
        self.state = wp.array([f], dtype=Feedback, device=dev)
        g.s.reference = wp.empty((n, g.n), dtype=wp.vec2, device=dev)
        g.s.ramp = wp.empty(n, dtype=wp.vec2, device=dev)
        g.stepper.graph = None
        g.stepper.steps = 0
        g.planned = True

    def begin(self, t):
        g = self.rigid
        if not self.path.lifting:
            if (self.frame+1)*self.n > len(self.inputs.source):
                raise RuntimeError("past the planned bottle motion")
            if not self.under_load and t >= float(self.path.press)-1.e-8:
                wp.launch(_load_hand, len(self.inputs.loaded), device=g.device,
                          inputs=[self.inputs, g.data.qpos])
                self.under_load = True
        wp.launch(_plan, 1, device=g.device, inputs=[
            self.path, self.state, self.arm, t, self.dt, g.cell.board,
            g.data.xpos, g.data.xmat, g.s.readings, g.p.fault])
        wp.launch(_commands, (self.n, g.n), device=g.device, inputs=[
            self.path, self.inputs, self.state, t, self.frame*self.n, g.s.reference, g.s.ramp])
        self.frame += 1
        g.s.cursor.zero_()
        g.begin_frame()

    def prepare_transfer(self, seated):
        c = self.rigid.cell
        if not self.path.lifting or c.names != seated.names:
            raise ValueError("the release model needs the same actuators as the press model")
        dev = self.rigid.device
        self.maps = tuple(wp.array(_joint_map(seated.model, c.model, velocity), dtype=int, device=dev)
                          for velocity in (False, True))
        self.left = wp.array(c.arm["left"], dtype=int, device=dev)

    def activate(self, seated):
        """Seed both the new rigid state and the feedback controller on CUDA."""
        g, src = self.rigid, seated.gpu
        dev = g.device
        qmap, vmap = self.maps
        d = g.data
        wp.launch(_transfer, max(len(qmap), len(vmap)), device=dev,
                  inputs=[qmap, vmap, src.data.qpos, src.data.qvel, d.qpos, d.qvel, g.p.pose])
        # The prebuilt lift world has not taken a step. Its startup
        # acceleration belongs to the initial pose, not the seated pose.
        d.qacc_warmstart.zero_()
        g.stepper.evaluate()
        g.stepper.check_step()
        g.observe(frame=True, device_only=True)
        wp.launch(_release_target, g.n, device=dev, inputs=[self.inputs, src.s.reference, d.qpos])
        wp.launch(_release_pose, 1, device=dev,
                  inputs=[self.arm, self.inputs.start, self.left, g.cell.board, d.xpos, d.xmat, self.state])
