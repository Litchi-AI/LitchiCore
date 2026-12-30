"""Force-limited FR3/Wave controller for the live contact-coupled task."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from litchisim.engine.robot.workcell.fr3_device import Arm, D, Joints, arm_from_carrier, forward, solve
from litchisim.engine.robot.workcell.kinematics import TACTILE_FINGERS

wp.set_module_options({"enable_backward": False})
Hand = wp.types.vector(length=22, dtype=D)
Digits = wp.types.vector(length=5, dtype=D)


@wp.struct
class Geometry:
    reference: Hand
    finger: wp.array(dtype=int)
    anchor: wp.array(dtype=wp.vec3d)
    axis: wp.array(dtype=wp.vec3d)
    ancestors: wp.array2d(dtype=int)
    geoms: wp.array(dtype=wp.transformd)
    pads: wp.array(dtype=int)
    centers: wp.array(dtype=wp.vec3d)
    driven: wp.array(dtype=wp.vec2i)


@wp.struct
class Settings:
    arms: wp.array(dtype=Arm)
    initial: wp.array(dtype=Hand)
    closed: wp.array(dtype=Hand)
    release: Hand
    lower: Hand
    upper: Hand
    target: wp.vec3d
    orientation: wp.quatd
    yaw: wp.quatd
    fruit: wp.vec3d
    active: Digits
    force: D
    thumb: D
    grip: D
    dt: D
    hold: D
    threshold: D
    board: D
    reach: D
    approach: D
    close: D


@wp.struct
class HandState:
    seed: Joints
    arm: Joints
    q: Hand
    frame: wp.transformd
    reference: wp.transformd
    release: Hand
    elapsed: D
    closure: Digits
    seen: Digits
    load: Digits
    duration: D
    loaded: int
    locked: int
    tracking: wp.vec3d
    failed: int


@wp.struct
class Action:
    time: D
    offset: wp.vec3d
    desired: D
    height: D
    center: wp.vec3d
    left: Joints
    open_left: int
    open_right: int
    separated: int


@wp.func
def _local(g: Geometry, q: Hand, geom: int):
    # Apply the hinges in distal-to-proximal order about their calibrated
    # axes. This leaves the physical contact mesh origin unchanged.
    pose = g.geoms[geom]
    x = wp.transform_get_translation(pose)
    r = wp.transform_get_rotation(pose)
    for k in range(g.ancestors.shape[1]):
        j = g.ancestors[geom, k]
        if j < 0:
            break
        a = g.anchor[j]
        dq = wp.quat_from_axis_angle(g.axis[j], q[j]-g.reference[j])
        x = a + wp.quat_rotate(dq, x-a)
        r = dq * r
    return wp.transformd(x, wp.normalize(r))


@wp.func
def _pad(g: Geometry, q: Hand, digit: int):
    return wp.transform_point(_local(g, q, g.pads[digit]), g.centers[digit])


@wp.func
def _tcp():
    return wp.vec3d(D(0.), D(0.), D(.0695))


@wp.func
def _flip():
    return wp.quatd(D(0.), D(0.), D(1.), D(0.))


@wp.func
def _flange(tcp: wp.transformd):
    r = wp.transform_get_rotation(tcp)
    return wp.transformd(wp.transform_get_translation(tcp)-wp.quat_rotate(r, _tcp()), r * _flip())


@wp.func
def _support(p: Settings, c: Action, a: HandState):
    limit = p.force
    if a.locked == 0:
        limit = wp.min(limit, D(1.))
    for i in range(5):
        load = a.load[i]
        value = a.closure[i]
        if c.open_left != 0:
            value -= D(.8)*p.dt
        elif p.active[i] == D(0.):
            value += D(3.)*p.dt
        elif a.seen[i] != D(0.):
            delta = wp.clamp(D(.05)*(limit-load)*p.dt, D(-.02), D(.004))
            value = wp.min(c.desired, value+delta)
        else:
            speed = D(3.) if c.time < p.reach-D(.45) else D(.8)
            value = wp.min(c.desired, value+speed*p.dt)
        a.closure[i] = wp.clamp(value, D(0.), D(1.))
    return a


@wp.func
def _wrap(p: Settings, c: Action, a: HandState):
    if c.open_right != 0:
        if a.elapsed == D(0.):
            a.release = a.q
        a.elapsed = wp.min(D(.60), a.elapsed+p.dt)
        t = a.elapsed / D(.60)
        u = t*t*t*(D(10.)-D(15.)*t+D(6.)*t*t)
        a.q = a.release + u*(p.release-a.release)
    else:
        a.elapsed = D(0.)
        for i in range(5):
            load = a.load[i]
            target = p.thumb if i == 0 else p.grip
            delta = D(2.)*p.dt
            if load > D(.1):
                delta = wp.clamp(D(.04)*(target-load)*p.dt, D(-.01), D(.003))
            a.closure[i] = wp.clamp(a.closure[i]+delta, D(0.), D(1.2))
    return a


@wp.func
def _calibrate(frame: wp.transformd, tool: wp.transformd, grasp: wp.transformd, amount: D):
    tcp = frame * wp.transformd(_tcp(), wp.quat_identity(dtype=D))
    observed = wp.transform_inverse(tcp) * tool
    old = wp.transform_get_translation(grasp)
    start = wp.transform_get_rotation(grasp)
    delta = wp.transform_get_rotation(observed) * wp.quat_inverse(start)
    if delta[3] < D(0.):
        delta = -delta
    axis = wp.vec3d(delta[0], delta[1], delta[2])
    angle = D(2.) * wp.atan2(wp.length(axis), delta[3])
    turn = wp.quat_from_axis_angle(wp.normalize(axis), amount*angle)
    return wp.transformd(old+amount*(wp.transform_get_translation(observed)-old), wp.normalize(turn*start))


@wp.func
def _tool_pose(pose: wp.transform):
    return wp.transformd(wp.vec3d(wp.transform_get_translation(pose)),
                         wp.normalize(wp.quatd(wp.transform_get_rotation(pose))))


@wp.kernel
def _plan(p: Settings, g: Geometry, c: Action, states: wp.array(dtype=HandState),
          poses: wp.array(dtype=wp.transform), fruit: int, tool: int, stride: int,
          minimum: wp.array(dtype=D), centers: wp.array(dtype=wp.vec3d)):
    e, side = wp.tid()
    row = e*2+side
    a = states[row]
    if side == 0:
        a = _support(p, c, a)
    else:
        a = _wrap(p, c, a)
    for j in range(22):
        if side == 0 or c.open_right == 0:
            start = p.initial[side][j]
            a.q[j] = start + a.closure[g.finger[j]] * (p.closed[side][j]-start)
        if side == 1:
            a.q[j] = wp.clamp(a.q[j], p.lower[j], p.upper[j])

    target = wp.transformd()
    use_ik = bool(False)
    if side == 0 and c.time >= p.reach-D(.45) and c.open_left == 0:
        use_ik = True
        if a.locked != 0:
            target = wp.transformd(wp.transform_get_translation(a.reference)+c.offset,
                                   wp.transform_get_rotation(a.reference))
        else:
            mid = D(.5)*(_pad(g, a.q, 0)+_pad(g, a.q, 1))
            center = p.target+c.offset+wp.vec3d(D(0.), D(0.), c.height)
            target = wp.transformd(center-wp.quat_rotate(p.orientation, mid-_tcp()), p.orientation)
    elif side == 1 and c.time >= p.approach:
        use_ik = True
        amount = wp.min(p.dt/D(.1), D(1.))
        if c.time >= p.close and c.separated == 0:
            pos = wp.vec3d(wp.transform_get_translation(poses[e*stride+fruit]))
            offset = wp.vec3d(pos[0]-p.fruit[0], pos[1]-p.fruit[1], D(0.))
            a.tracking += amount*(offset-a.tracking)
        if a.loaded != 0 and c.open_right == 0 and minimum[e] > p.board+D(.001):
            a.reference = _calibrate(a.frame, _tool_pose(poses[e*stride+tool]), a.reference, amount)
        center = c.center
        if centers:
            center = centers[e]
        target = wp.transformd(center + a.tracking, p.yaw) * wp.transform_inverse(a.reference)

    if use_ik:
        q, ok = solve(p.arms[side], _flange(target), a.seed, 900)
        if not ok:
            a.failed = 1
        a.seed = q
    a.arm = a.seed
    if side == 0 and c.time < p.reach-D(.45):
        a.arm = c.left
    flange, _ = forward(p.arms[side], a.arm)
    a.frame = wp.transformd(wp.transform_get_translation(flange),
                            wp.normalize(wp.transform_get_rotation(flange)*_flip()))
    states[row] = a


@wp.kernel
def _boundaries(g: Geometry, states: wp.array(dtype=HandState), target: wp.array(dtype=wp.transformd)):
    e, j = wp.tid()
    side_geom = g.driven[j]
    a = states[2*e+side_geom[0]]
    target[e*g.driven.shape[0]+j] = a.frame * _local(g, a.q, side_geom[1])


@wp.func
def _force(loads: wp.array2d(dtype=D), i: int):
    return wp.vec3d(loads[i, 0], loads[i, 1], loads[i, 2])


@wp.kernel
def _feedback(p: Settings, states: wp.array(dtype=HandState), loads: wp.array2d(dtype=D)):
    e, side = wp.tid()
    a = states[2*e+side]
    row = 12*e+5*side
    palm = _force(loads, 12*e+10)
    thumb = _force(loads, row)
    other = wp.vec3d()
    count = int(0)
    opposed = bool(False)
    for i in range(5):
        f = _force(loads, row+i)
        normal = wp.length(f)
        a.load[i] = normal
        if normal > D(.01):
            a.seen[i] = D(1.)
        if i > 0:
            other += f
            if normal > D(.1):
                count += 1
            if normal >= p.threshold and wp.dot(thumb, f) < D(-.2)*wp.length(thumb)*normal:
                opposed = True
    if side == 0:
        if opposed and wp.length(thumb) >= p.threshold:
            a.duration += p.dt
        else:
            a.duration = D(0.)
        a.loaded = int(a.duration >= p.hold)
        if a.loaded != 0 and a.locked == 0:
            a.reference = a.frame * wp.transformd(_tcp(), wp.quat_identity(dtype=D))
            a.locked = 1
    else:
        a.loaded = int(wp.length(palm) > D(.1) and count >= 3 and wp.length(palm+thumb) > D(.1)
                       and wp.length(other) > D(.1)
                       and wp.dot(palm+thumb, other) < D(-.2)*wp.length(palm+thumb)*wp.length(other))
    states[2*e+side] = a

@wp.kernel
def _lowest(nodes: wp.array(dtype=wp.vec3d), poses: wp.array(dtype=wp.transform),
            tool: int, stride: int, minimum: wp.array(dtype=D)):
    e, i = wp.tid()
    pose = _tool_pose(poses[e*stride+tool])
    value = D(1.e30)
    for j in range(i, nodes.shape[0], 128):
        value = wp.min(value, wp.transform_point(pose, nodes[j])[2])
    wp.atomic_min(minimum, e, value)


def _rigid(matrix):
    return wp.transformd(wp.vec3d(*matrix[:3, 3]), wp.quatd(*Rotation.from_matrix(matrix[:3, :3]).as_quat()))


def _geometry(kin, driven, device):
    m, d = kin.hand, kin.hand_data
    if (m.nq != 22 or np.any(m.jnt_type != mujoco.mjtJoint.mjJNT_HINGE)
            or not np.array_equal(m.jnt_qposadr, np.arange(22))):
        raise ValueError("expected the 22-hinge Sharpa Wave")
    fingers = [next(i for i, finger in enumerate(TACTILE_FINGERS) if finger in m.joint(j).name)
               for j in range(22)]
    paths = []
    for body in m.geom_bodyid:
        ids = []
        while body:
            start = int(m.body_jntadr[body])
            ids.extend(reversed(range(start, start+int(m.body_jntnum[body]))))
            body = m.body_parentid[body]
        paths.append(ids)
    ancestors = np.full((m.ngeom, max(map(len, paths))), -1, dtype=np.int32)
    for i, path in enumerate(paths):
        ancestors[i, :len(path)] = path
    g = Geometry()
    g.reference = Hand(*d.qpos)
    g.finger = wp.array(fingers, dtype=int, device=device)
    g.anchor = wp.array(d.xanchor, dtype=wp.vec3d, device=device)
    g.axis = wp.array(d.xaxis, dtype=wp.vec3d, device=device)
    g.ancestors = wp.array(ancestors, dtype=int, device=device)
    quat = Rotation.from_matrix(d.geom_xmat.reshape(-1, 3, 3)).as_quat()
    g.geoms = wp.array(np.column_stack((d.geom_xpos, quat)), dtype=wp.transformd, device=device)
    g.pads = wp.array([kin.tactile_parts[k].source_id for k in TACTILE_FINGERS], dtype=int, device=device)
    g.centers = wp.array([kin._tactile_centers[k] for k in TACTILE_FINGERS], dtype=wp.vec3d, device=device)
    g.driven = wp.array(driven, dtype=wp.vec2i, device=device)
    return g


class Controller:
    """Preserve the measured grip and the wrist seed across remeshing."""

    def __init__(self, world, motion, *, count=1):
        self.device = d = world.interval.device
        self.count = count
        self.motion = motion
        kin = world.kin
        task, options = world.cfg["task"], world.options
        self.names = tuple(world.driven_names)
        driven = [(0, world.hand_parts[name][0]) if name in world.hand_parts
                  else (1, world.tool_parts[name][0]) for name in self.names]
        self.geometry = _geometry(kin, driven, d)
        self.arms = [arm_from_carrier(kin, s, d) for s in ("left", "right")]
        self.params = p = Settings()
        p.arms = wp.array(self.arms, dtype=Arm, device=d)
        p.initial = wp.array(np.stack((motion.open_hand_q, motion.knife_open_hand_q)), dtype=Hand, device=d)
        p.closed = wp.array(np.stack((motion.support_hand_q, motion.knife_hand_q)), dtype=Hand, device=d)
        release = motion.open_hand_q.copy()
        joints = task.get("knife_release_joint_positions", {})
        for j in range(22):
            if kin.right_hand.joint(j).name in joints:
                release[j] = joints[kin.right_hand.joint(j).name]
        p.release = Hand(*release)
        p.lower = Hand(*kin.right_hand.jnt_range[:, 0])
        p.upper = Hand(*kin.right_hand.jnt_range[:, 1])
        p.target = wp.vec3d(*motion.support_target)
        p.orientation = wp.quatd(*motion.support_pose[3:])
        p.yaw = wp.quatd(*Rotation.from_euler("z", float(task.get("knife_world_yaw_deg", 0.)),
                                              degrees=True).as_quat())
        p.fruit = wp.vec3d(*world.initial_center)
        p.active = Digits(*(float(f in task["support_active_fingers"]) for f in TACTILE_FINGERS))
        p.force = options.get("target_finger_force_N", .6)
        p.thumb = options.get("knife_thumb_target_force_N", 6.)
        p.grip = options.get("knife_target_force_N", 3.)
        p.dt = world.dt
        p.hold = options.get("support_hold_seconds", .05)
        p.threshold = options.get("minimum_finger_force_N", .03)
        sc = world.cfg["scene"]
        p.board = sc["board_center"][2] + sc["board_size"][2]*.5
        p.reach = motion.support_reach
        p.approach = motion.knife_staging-.70
        p.close = motion.support_close
        self.nodes = wp.array(world.knife_mesh.vertices, dtype=wp.vec3d, device=d)
        self.minimum = wp.zeros(count, dtype=D, device=d)
        left, right = HandState(), HandState()
        left.seed = Joints(*motion.support_overhead_q)
        right.seed = Joints(*motion.knife_approach_q)
        right.reference = _rigid(motion.knife_from_tcp)
        left.q = Hand(*kin.hand_data.qpos)
        right.q = Hand(*kin.right_hand_data.qpos)
        left.arm = Joints(*kin.carrier_data.qpos[kin._left_qadr])
        right.arm = Joints(*kin.carrier_data.qpos[kin._right_qadr])
        left.frame = wp.transformd(wp.vec3d(*kin._hand_root_pos), wp.quatd(*kin._hand_root_rotation.as_quat()))
        right.frame = wp.transformd(wp.vec3d(*kin._right_hand_root_pos),
                                    wp.quatd(*kin._right_hand_root_rotation.as_quat()))
        self.states = wp.array([left, right]*count, dtype=HandState, device=d)
        self.loaded = False
        self.latest_loads = getattr(world.interval, 'loads', None)

    def action(self, t, offset, inputs):
        from litchisim.engine.robot.workcell.motion import minimum_jerk

        m = self.motion
        a = Action()
        a.time, a.offset = t, wp.vec3d(*offset)
        a.open_left = int(bool(inputs.get("release_support", False)))
        a.open_right = int(bool(inputs.get("release_knife", False)))
        a.height = .10*(1.-minimum_jerk(m._amount(t, m.support_reach-.45, m.support_reach)))
        a.desired = (.8*minimum_jerk(m._amount(t, .05, .65)) if t < m.support_reach
                     else .8+.2*minimum_jerk(m._amount(t, m.support_reach, m.support_close)))
        a.center = wp.vec3d(*m.scripted_knife_center(t))
        left, _, _, _, phase = m.sample(t)
        a.left = Joints(*left)
        return a, phase

    def boundaries(self, action, poses, fruit, tool, target, *, centers=None):
        d, n = self.device, self.count
        stride = len(poses)//n
        if (stride*n != len(poses) or min(fruit, tool) < 0 or max(fruit, tool) >= stride
                or len(target) != n*len(self.names)):
            raise ValueError("inconsistent contact and control layouts")
        if action.time >= self.params.approach:
            self.minimum.fill_(1.e30)
            wp.launch(_lowest, (n, 128), device=d,
                      inputs=[self.nodes, poses, tool, stride, self.minimum])
        wp.launch(_plan, (n, 2), device=d, inputs=[self.params, self.geometry, action, self.states,
                  poses, fruit, tool, stride, self.minimum, centers])
        wp.launch(_boundaries, (n, len(self.names)), device=d, inputs=[self.geometry, self.states, target])

    def prepare(self, world, t, offset, inputs):
        names = tuple(TACTILE_FINGERS)
        order = names + tuple("knife_"+k for k in names) + ("knife_palm", "right_fruit")
        if world.interval.sensors != order or tuple(world.driven_names) != self.names:
            raise RuntimeError("contact sensors or hand geometry changed order")
        action, phase = self.action(t, offset, inputs)
        action.separated = int(world.separated)
        s = world.solver
        self.boundaries(action, s.state_0.body_q, s._body_indices[world.fruit_indices[0]],
                        s._body_indices[world.knife_index], world.interval.target)
        return phase

    def feedback(self, loads):
        self.latest_loads = loads
        wp.launch(_feedback, (self.count, 2), device=self.device, inputs=[self.params, self.states, loads])

    def snapshot(self, kin):
        # Native FK here only reconstructs the visual arm links for the camera.
        data = self.states.numpy()
        kin.set_dual_arm_q(data["arm"][0], data["arm"][1])
        kin.set_dual_hand_q(data["q"][0], data["q"][1])
