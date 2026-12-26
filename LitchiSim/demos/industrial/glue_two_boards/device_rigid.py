"""Device integration of the two-arm fixture and both uncured-joint controls."""
import numpy as np
import warp as wp

from litchisim.engine.backend.cuda_mj import CudaMjStep, vec10

from .cell import FR3_SPEED
from .device_film import Board, Reaction, F, V, W
from .device_lift import Pair, Impulse, _rotation, _lin, _ang, _join
from .face_query import FaceQuery


@wp.struct
class Boundary:
    pos: wp.vec3
    com: wp.vec3
    rotation: wp.mat33
    linear: wp.vec3
    angular: wp.vec3


@wp.kernel
def _boundary(rows: wp.array(dtype=wp.vec2i), p: wp.array2d(dtype=wp.vec3),
              com: wp.array2d(dtype=wp.vec3), r: wp.array2d(dtype=wp.mat33),
              v: wp.array2d(dtype=wp.spatial_vector), origin: wp.array2d(dtype=wp.vec3),
              values: wp.array(dtype=Boundary)):
    i = wp.tid()
    b = rows[i][0]
    row = Boundary()
    row.pos = p[0, b]
    row.rotation = r[0, b]
    row.com = com[0, b]
    row.angular = wp.spatial_top(v[0, b])
    row.linear = wp.spatial_bottom(v[0, b])+wp.cross(row.angular, row.com-origin[0, rows[i][1]])
    values[i] = row


@wp.struct
class Workpieces:
    pose: wp.array(dtype=F)
    dofs: wp.array(dtype=int)
    upper: wp.vec2i
    lower: wp.vec2i
    mass: F
    inertia: V
    dt: F
    fault: wp.array(dtype=int)
    predicted: wp.array(dtype=wp.spatial_vector)


@wp.func
def _position(p: Workpieces, slot: int):
    return V(p.pose[slot], p.pose[slot+1], p.pose[slot+2])


@wp.func
def _attitude(p: Workpieces, slot: int):
    return wp.vec4d(p.pose[slot+3], p.pose[slot+4], p.pose[slot+5], p.pose[slot+6])


@wp.func
def _motion(vel: wp.array2d(dtype=float), slot: int):
    v = W()
    for j in range(6):
        v[j] = F(vel[0, slot+j])
    return v


@wp.kernel
def _advance(p: Workpieces, pose: wp.array2d(dtype=float), vel: wp.array2d(dtype=float)):
    # Retain sub-float32 displacements at the native 200 microsecond step.
    # Free rotations use angular velocity in the joint's local frame.
    i = wp.tid()
    j = p.dofs[i]
    if j >= 0:
        updated = p.pose[i]+F(vel[0, j])*p.dt
        p.pose[i] = updated
        pose[0, i] = float(updated)
    elif j < -1:
        start = -j-2
        local = V(F(vel[0,start]), F(vel[0,start+1]), F(vel[0,start+2]))
        q = wp.quatd(p.pose[i+1], p.pose[i+2], p.pose[i+3], p.pose[i])
        theta = wp.length(local)*p.dt
        if theta > F(0.):
            q = q*wp.quat_from_axis_angle(wp.normalize(local), theta)
        out = wp.normalize(q)
        for k in range(4):
            p.pose[i+k] = out[(k+3)%4]
            pose[0, i+k] = float(out[(k+3)%4])


@wp.kernel
def _press_input(p: Workpieces, vel: wp.array2d(dtype=float), boards: wp.array(dtype=Board)):
    b = Board()
    b.position = _position(p, p.upper[0])
    r = _rotation(_attitude(p, p.upper[0]))
    b.rotation = r
    v = _motion(vel, p.upper[1])
    # The contact solve saw the last strip reaction. Remove just that
    # impulse before solving this step's film load, including on separation.
    prev = W()
    for j in range(6):
        prev[j] = F(p.predicted[0][j])
    linear = _lin(v) - p.dt * _lin(prev) / p.mass
    local = _ang(v) - p.dt * wp.cw_div(wp.transpose(r) * _ang(prev), p.inertia)
    b.free = _join(linear, r*local)
    b.inertia = r*wp.diag(p.inertia)*wp.transpose(r)
    b.mass = p.mass
    b.dt = p.dt
    boards[0] = b


@wp.kernel
def _press_output(p: Workpieces, vel: wp.array2d(dtype=float), vals: wp.array(dtype=Reaction),
                  readings: wp.array(dtype=float)):
    row = vals[0]
    if row.error != 0:
        p.fault[0] = row.error
    # An inactive strip solve returns the free velocity and zero wrench.
    prediction = wp.spatial_vector()
    r = _rotation(_attitude(p,p.upper[0]))
    v = _join(_lin(row.velocity), wp.transpose(r)*_ang(row.velocity))
    for j in range(6):
        vel[0, p.upper[1]+j] = float(v[j])
        prediction[j] = float(row.wrench[j])
    p.predicted[0] = prediction
    # Keep control feedback instantaneous. Accumulate separate frame totals for reporting.
    readings[11] += readings[0]   # normal squeeze across the pads
    readings[12] += readings[3]   # signed hand force along world Z
    readings[13] += prediction[2]
    if readings[4] > 0.8 * readings[0] and readings[3] < -0.1:
        readings[14] += 1.0


@wp.func
def _free(v: W, q: wp.vec4d, mass: F, inertia: V, dt: F, guess: wp.spatial_vector):
    # Subtract the applied predictor in the velocity frame of each free joint.
    # Leave external MPM wrenches and the hand contact response intact.
    force = V(wp.spatial_top(guess))
    moment = V(wp.spatial_bottom(guess))
    return _join(_lin(v) - dt*force/mass, _ang(v) - dt*wp.cw_div(wp.transpose(_rotation(q))*moment, inertia))


@wp.kernel
def _joint_input(p: Workpieces, vel: wp.array2d(dtype=float), pairs: wp.array(dtype=Pair)):
    row = pairs[0]
    row.pa = _position(p,p.lower[0])
    row.qa = _attitude(p,p.lower[0])
    row.va = _free(_motion(vel,p.lower[1]), row.qa, row.ma, row.ia, row.dt, p.predicted[1])
    row.pb = _position(p,p.upper[0])
    row.qb = _attitude(p,p.upper[0])
    row.vb = _free(_motion(vel,p.upper[1]), row.qb, row.mb, row.ib, row.dt, p.predicted[0])
    pairs[0] = row


@wp.kernel
def _joint_output(p: Workpieces, vel: wp.array2d(dtype=float), vals: wp.array(dtype=Impulse),
                  pairs: wp.array(dtype=Pair), totals: wp.array(dtype=float)):
    row = vals[0]
    if row.error != 0:
        p.fault[0] = row.error
    # Separation returns the two free velocities and zero prediction.
    pair = pairs[0]
    for j in range(6):
        vel[0, p.lower[1]+j] = float(row.lower[j])
        vel[0, p.upper[1]+j] = float(row.upper[j])
    totals[9] += float(row.force[2])
    # Predict both reactions from the impulses that were actually delivered.
    a, b = row.lower - pair.va, row.upper - pair.vb
    fa = _join(_lin(a) * pair.ma, _rotation(pair.qa)*wp.cw_mul(pair.ia, _ang(a)))/pair.dt
    fb = _join(_lin(b) * pair.mb, _rotation(pair.qb)*wp.cw_mul(pair.ib, _ang(b)))/pair.dt
    lower, upper = wp.spatial_vector(), wp.spatial_vector()
    for k in range(6):
        lower[k] = float(fa[k])
        upper[k] = float(fb[k])
    p.predicted[1] = lower
    p.predicted[0] = upper


@wp.struct
class Servos:
    reference: wp.array2d(dtype=wp.vec2)
    ramp: wp.array(dtype=wp.vec2)
    gain: wp.array(dtype=wp.vec2)
    limits: wp.array(dtype=wp.vec2)
    rates: wp.array(dtype=float)
    addr: wp.array(dtype=int)
    varying: wp.array(dtype=int)
    cursor: wp.array(dtype=int)
    left: wp.array(dtype=int)
    robot: wp.array(dtype=int)
    body: wp.array(dtype=int)
    board: int
    upper: float
    lower: int
    jaw: int
    readings: wp.array(dtype=float)


@wp.kernel
def _servo(s: Servos, bias: wp.array2d(dtype=float), gain: wp.array2d(dtype=vec10),
           params: wp.array2d(dtype=vec10), ctrl: wp.array2d(dtype=float)):
    j = wp.tid()
    i = s.cursor[0]
    cmd = s.reference[i, j]
    ramp = s.ramp[i]
    k = s.gain[j]
    kp, kv = k[0], k[1]
    if s.varying[j] == 1:
        kp *= ramp[0]
        kv *= wp.sqrt(ramp[0])
        gp = gain[0, j]
        bp = params[0, j]
        gp[0] = kp
        bp[1] = -kp
        bp[2] = -kv
        gain[0, j] = gp
        params[0, j] = bp
    q = cmd[0]
    if s.rates[j] > 0.:
        q += (bias[0, s.addr[j]] + kv*cmd[1])/kp
    ctrl[0, j] = wp.clamp(q, s.limits[j][0], s.limits[j][1])


@wp.kernel
def _tick(s: Servos, v: wp.array2d(dtype=float)):
    j = wp.tid()
    if j == 0:
        s.cursor[0] += 1
        for k in range(5):
            s.readings[k] = 0.
    if s.rates[j] > 0.:
        wp.atomic_max(s.readings, 5, wp.abs(v[0, s.addr[j]]) / s.rates[j])


@wp.kernel
def _grip(s: Servos, n: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i),
          pos: wp.array(dtype=wp.vec3), frame: wp.array(dtype=wp.mat33),
          adr: wp.array2d(dtype=int), force: wp.array2d(dtype=float),
          p: wp.array2d(dtype=wp.vec3), r: wp.array2d(dtype=wp.mat33)):
    i = wp.tid()
    if i >= n[0]:
        return
    a = s.body[geom[i][0]]
    b = s.body[geom[i][1]]
    if (a == s.board and s.left[b] != 0) or (b == s.board and s.left[a] != 0):
        f = wp.vec3()
        for k in range(3):
            row = adr[i, k]
            if row >= 0 and row < force.shape[1]:
                f[k] = force[0, row]
        load = wp.max(f[0], 0.)
        wp.atomic_add(s.readings, 0, load)
        direction = wp.where(b == s.board, 1., -1.)
        load_xyz = direction * (wp.transpose(frame[i]) @ f)
        for j in range(3):
            wp.atomic_add(s.readings, 1+j, load_xyz[j])
        if (wp.transpose(r[0, s.board]) @ (pos[i] - p[0, s.board]))[2] > s.upper:
            wp.atomic_add(s.readings, 4, load)


@wp.kernel
def _jaw(s: Servos, mocap: wp.array2d(dtype=wp.vec3)):
    p = mocap[0, s.jaw]
    p[0] = s.ramp[s.cursor[0]][1]
    mocap[0, s.jaw] = p


@wp.kernel
def _support(s: Servos, n: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i),
             frame: wp.array(dtype=wp.mat33), adr: wp.array2d(dtype=int),
             force: wp.array2d(dtype=float), gap: wp.array(dtype=float)):
    i = wp.tid()
    if i >= n[0] or gap[i] > 0.:
        return
    a = s.body[geom[i][0]]
    b = s.body[geom[i][1]]
    if a == s.lower or b == s.lower:
        other = wp.where(a == s.lower, b, a)
        if s.robot[other] != 0:
            wp.atomic_add(s.readings, 7, 1.)
        f = wp.vec3()
        for j in range(3):
            k = adr[i, j]
            if k >= 0 and k < force.shape[1]:
                f[j] = force[0, k]
        sign = wp.where(b == s.lower, 1., -1.)
        wp.atomic_add(s.readings, 6, wp.max(0., sign*(wp.transpose(frame[i]) @ f)[2]))


@wp.kernel
def _penetration(s: Servos, n: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i),
                 gap: wp.array(dtype=float)):
    i = wp.tid()
    if i < n[0] and (s.body[geom[i][0]] == s.board or s.body[geom[i][1]] == s.board):
        wp.atomic_max(s.readings,10,-gap[i])


@wp.kernel
def _frame(s: Servos):
    for i in range(6, s.readings.shape[0]):
        s.readings[i] = 0.


@wp.kernel
def _load(s: Servos, p: Workpieces, w: wp.array(dtype=wp.spatial_vector),
          fx: wp.array2d(dtype=wp.spatial_vector)):
    # Contact must feel the wet strip support during the rigid solve. The
    # free glue load is held for the MPM block, the film changes each tick.
    applied = w[0] + p.predicted[0]
    fx[0,s.board] = applied
    p.predicted[0] = applied - w[0]
    if s.lower >= 0:
        lower = w[1] + p.predicted[1]
        fx[0,s.lower] = lower
        p.predicted[1] = lower - w[1]


@wp.kernel
def _lift_grip(s: Servos):
    s.readings[8] += s.readings[4]

class Fixture:
    """Integrate between MPM exchanges using live contact and measured finger forces."""
    def __init__(self, cell, device):
        self.cell = c = cell
        self.n = c.robot_nu
        self.block = int(c.cfg["sim"]["mpm_every"])
        self.stepper = CudaMjStep(c.model, c.data, device=device, num_envs=1, contacts=512, rows=2048, ccd_contacts=512)
        self.model = self.stepper.model
        self.model.opt.tolerance.fill_(float(c.model.opt.tolerance))
        self.data = self.stepper.data
        self.device = dev = self.stepper.device
        self.query = FaceQuery(c.model, self.model, dev)
        self.inputs = np.empty((self.block, self.n, 2), dtype=np.float32)
        self.ramps = np.empty((self.block, 2), dtype=np.float32)
        self.used = self.time_steps = 0
        self.planned = False
        self.coupled = False
        self.wet = False
        self.pair = None
        self.film = None
        s = self.s = Servos()
        s.reference = wp.empty((self.block, self.n), dtype=wp.vec2, device=dev)
        s.ramp = wp.empty(self.block, dtype=wp.vec2, device=dev)
        s.cursor = wp.zeros(1, dtype=int, device=dev)
        rates = np.zeros(self.n)
        rates[np.r_[c.arm["left"], c.arm["right"]]] = np.tile(FR3_SPEED, 2)
        s.rates = wp.array(rates, dtype=float, device=dev)
        s.addr = wp.array(c.vadr, dtype=int, device=dev)
        s.gain = wp.array(np.c_[c.base_kp, c.base_kv], dtype=wp.vec2, device=dev)
        s.limits = wp.array(np.c_[c.lo, c.hi], dtype=wp.vec2, device=dev)
        s.varying = wp.array([int(x.startswith("left_")) for x in c.names], dtype=int, device=dev)
        s.board, s.upper = c.board, c.upper_grip_z
        s.lower = c.model.body("lower_board").id if c.release_vise else -1
        s.jaw = int(c.model.body("moving_jaw").mocapid[0]) if c.release_vise else -1
        s.left = wp.array([int(i in c.left_bodies) for i in range(c.model.nbody)], dtype=int, device=dev)
        robot = [int(c.model.body(i).name.startswith(("left_", "right_")) or i == c.bottle)
                 for i in range(c.model.nbody)]
        s.robot = wp.array(robot, dtype=int, device=dev)
        s.body = wp.array(c.model.geom_bodyid, dtype=int, device=dev)
        s.readings = wp.zeros(15, dtype=float, device=dev)
        self.loads = wp.zeros(2, dtype=wp.spatial_vector, device=dev)
        self.wrenches = np.zeros((2, 6), dtype=np.float32)
        p = self.p = Workpieces()
        p.pose = wp.array(c.data.qpos.copy(), dtype=F, device=dev)
        dofs = np.full(c.model.nq, -1, dtype=np.int32)
        dofs[c.qadr] = c.vadr
        for body in ([s.lower, s.board] if c.release_vise else [s.board]):
            joint = c.model.body_jntadr[body]
            i, j = int(c.model.jnt_qposadr[joint]), int(c.model.jnt_dofadr[joint])
            dofs[i:i+3] = np.arange(j, j+3)
            dofs[i+3] = -2-(j+3)
            if body == s.board:
                p.upper = wp.vec2i(i, j)
            else:
                p.lower = wp.vec2i(i, j)
        if np.count_nonzero(dofs == -1) != (6 if c.release_vise else 3):
            raise ValueError("unexpected free joint layout")
        p.dofs = wp.array(dofs, dtype=int, device=dev)
        p.dt = c.dt
        p.mass = float(c.model.body_mass[s.board])
        p.inertia = V(*c.model.body_inertia[s.board])
        p.fault = wp.zeros(1, dtype=int, device=dev)
        p.predicted = wp.zeros(2, dtype=wp.spatial_vector, device=dev)
        self.ids = [s.board, c.bottle, c.model.body("right_hand_C_MC").id]
        if c.release_vise:
            self.ids.append(s.lower)
        self.index = {int(b): i for i,b in enumerate(self.ids)}
        self.rows = wp.array(np.c_[self.ids,c.model.body_rootid[self.ids]], dtype=wp.vec2i, device=dev)
        self.boundaries = wp.empty(len(self.ids), dtype=Boundary, device=dev)
        self.stepper.evaluate()
        self.stepper.check_step()

    def _rigid(self):
        m, d, s, p = self.model, self.data, self.s, self.p
        dev = self.device
        if self.cell.release_vise:
            wp.launch(_jaw, 1, device=dev, inputs=[s, d.mocap_pos])
        wp.launch(_load, 1, device=dev, inputs=[s, p, self.loads, d.xfrc_applied])
        self.stepper.solver.prepare_control()
        wp.launch(_servo, self.n, device=dev, inputs=[
            s, d.qfrc_bias, m.actuator_gainprm, m.actuator_biasprm, d.ctrl])
        self.stepper.integrate()
        self.stepper.check_step()
        wp.launch(_tick, self.n, device=dev, inputs=[s, d.qvel])
        wp.launch(_grip, d.naconmax, device=dev, inputs=[
            s, d.nacon, d.contact.geom, d.contact.pos, d.contact.frame, d.contact.efc_address,
            d.efc.force, d.xpos, d.xmat])
        if self.cell.release_vise:
            # Check support on the freely advanced pose, before applying
            # the two-board impulse, just like the native lift control.
            self.stepper.evaluate()
            self.stepper.check_step()
            wp.launch(_support, d.naconmax, device=dev, inputs=[
                s, d.nacon, d.contact.geom, d.contact.frame, d.contact.efc_address, d.efc.force, d.contact.dist])
            wp.launch(_lift_grip, 1, device=dev, inputs=[s])
        if self.wet:
            if self.cell.release_vise:
                self._lift()
            else:
                film = self.film.solver
                wp.launch(_press_input, 1, device=dev, inputs=[p, d.qvel, film.boards])
                film._integrate(True)
                wp.launch(_press_output, 1, device=dev, inputs=[p, d.qvel, film.result, s.readings])
        wp.launch(_advance, self.cell.model.nq, device=dev, inputs=[p, d.qpos, d.qvel])
        self.stepper.check_step()

    def _lift(self):
        from .device_lift import _prepare, _resolve
        pair = self.pair
        film = pair.film
        dev = self.device
        wp.launch(_joint_input, 1, device=dev, inputs=[self.p, self.data.qvel, pair.pairs])
        wp.launch(_prepare, 1, device=dev, inputs=[pair.pairs, film.material.center, film.boards])
        film._integrate(False)
        wp.launch(_resolve, 1, device=dev, inputs=[
            pair.pairs, film.boards, film.profiles, film.total, film.result, pair.result])
        film._flux()
        wp.launch(_joint_output, 1, device=dev, inputs=[self.p, self.data.qvel, pair.result, pair.pairs, self.s.readings])

    def begin_frame(self):
        wp.launch(_frame, 1, device=self.device, inputs=[self.s])

    def append(self):
        i, c = self.used, self.cell
        self.inputs[i, :, 0] = c.target
        self.inputs[i, :, 1] = c.target_velocity
        j = c.arm["left"][0]
        self.ramps[i] = (c.kp[j]/c.base_kp[j], c.data.mocap_pos[self.s.jaw, 0] if c.release_vise else 0.)
        self.used += 1
        if self.used == self.block:
            self.flush()

    def advance_block(self):
        if not self.planned or self.used:
            raise RuntimeError("invalid controller interval")
        self.used = self.block
        self.flush()

    def flush(self):
        if not self.used:
            return
        c = self.cell
        wet = self.coupled or bool(self.film is not None and self.film.wet)
        if self.wet != wet:
            self.stepper.graph = None
            self.stepper.steps = 0
            self.wet = wet
            # A dry step bypasses the film solve, so it cannot undo a previous load.
            if not wet:
                self.p.predicted.zero_()
        # The planned dry lift has no MPM coupling or applied loads.
        # Its device load buffer stays at zero for the entire control.
        if not self.coupled and not (self.planned and c.release_vise):
            self.wrenches[0] = c.ext_wrench
            if c.release_vise:
                self.wrenches[1] = c.data.xfrc_applied[self.s.lower]
            self.loads.assign(self.wrenches)
        if not self.planned:
            self.s.reference.assign(self.inputs)
            self.s.ramp.assign(self.ramps)
            self.s.cursor.zero_()
        for _ in range(self.used):
            self.stepper.step(self._rigid)
        self.time_steps += self.used
        self.used = 0

    def velocity(self, body):
        row = self.measured[self.index[body]]
        return row["linear"].astype(float), row["angular"].astype(float)

    def observe(self, *, frame=False, device_only=False):
        self.flush()
        d, c = self.data, self.cell
        self.stepper.solver.kinematics(com=True, collisions=frame)
        if frame:
            self.stepper.check_step()
            wp.launch(_penetration, d.naconmax, device=self.device, inputs=[
                self.s, d.nacon, d.contact.geom, d.contact.dist])
        wp.launch(_boundary, len(self.ids), device=self.device, inputs=[
            self.rows, d.xpos, d.xipos, d.xmat, d.cvel, d.subtree_com, self.boundaries])
        if device_only:
            return
        values = self.boundaries.numpy()
        self.measured = values
        c.data.xpos[self.ids] = values["pos"]
        c.data.xipos[self.ids] = values["com"]
        c.data.xmat[self.ids] = values["rotation"].reshape(-1, 9)
        if not frame:
            return
        self.stepper.observe(c.data)
        self.stepper.validate()
        c.data.time = self.time_steps*c.dt
        fault = int(self.p.fault.numpy()[0])
        if fault:
            raise RuntimeError(f"invalid device impulse or arm target {fault}")
        readings = self.s.readings.numpy()
        c.integrated_finger_normal_N = float(readings[0])
        c.integrated_hand_force[:] = readings[1:4]
        c.integrated_upper_grip_normal_N = float(readings[4])
        c.peak_arm_speed_ratio = float(readings[5])
        c.film_wrench.fill(0.)
        if self.film is not None:
            self.film.bridge_wrench.fill(0.)
            if self.wet:
                if c.release_vise:
                    v = self.pair.measure()[0]
                else:
                    v = self.film.solver.measure()[0]
                    if v['active']:
                        c.film_wrench[:] = v['wrench']
                self.film.bridge_wrench[:] = v['bridge']
        return readings
