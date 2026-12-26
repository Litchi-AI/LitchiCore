"""Device-resident controls, skinning and reductions for the human demo.

Newton owns integration and contacts. No frontend or scene-project dependency
is needed here. Host reads belong at explicit snapshot/verification boundaries.
"""
from __future__ import annotations

import numpy as np
import warp as wp


@wp.func
def smooth_gpu(x: float):
    u = wp.clamp(x, 0.0, 1.0)
    return u*u*u*(10.0+u*(-15.0+6.0*u))


@wp.func
def clip_value(samples: wp.array2d(dtype=float), metadata: wp.array(dtype=wp.vec3),
               clip: int, time_s: float, component: int):
    info = metadata[clip]
    duration = (info[1]-1.0)/info[2]
    frame = (time_s-wp.floor(time_s/duration)*duration)*info[2]
    lo = wp.min(int(frame), int(info[1])-2)
    u = frame-float(lo)
    start = int(info[0])+lo
    return samples[start, component]*(1.0-u)+samples[start+1, component]*u


@wp.func
def clip_blend(samples: wp.array2d(dtype=float), metadata: wp.array(dtype=wp.vec3),
               t: float, distance: float, component: int):
    amount = smooth_gpu((t-0.6)/0.55)*(1.0-smooth_gpu((t-6.05)/0.55))
    value = (clip_value(samples, metadata, 0, t, component)*(1.0-amount)
             + clip_value(samples, metadata, 1, distance/0.68, component)*amount)
    if t > 7.4:
        wave = smooth_gpu((t-7.4)/0.45)*(1.0-smooth_gpu((t-10.0)/0.4))
        value = value*(1.0-wave)+clip_value(samples, metadata, 2, wp.max(t-7.4, 0.0), component)*wave
    return value


@wp.func
def leg_angles(t: float, side: float, distance: float, l1: float, l2: float, vertical_rest: float):
    walk_time = wp.clamp(t-0.8, 0.0, 4.0)
    progress = walk_time/4.0
    envelope = wp.sin(wp.pi*progress)**2.0
    speed = distance/4.0*(1.0-wp.cos(2.0*wp.pi*progress))
    cycle = walk_time/0.9+side
    phase = cycle-wp.floor(cycle)
    stride = speed*0.9*0.62
    forward = float(0.0)
    forward_unit = float(0.0)
    lift = float(0.0)
    if phase < 0.62:
        forward_unit = 0.5-phase/0.62
        forward = stride*forward_unit
    else:
        s = (phase-0.62)/0.38
        forward_unit = -0.5+smooth_gpu(s)
        forward = stride*forward_unit
        lift = 0.075*wp.sin(wp.pi*s)**2.0*envelope
    vertical = vertical_rest-0.018-lift
    reach = wp.min(wp.sqrt(vertical*vertical+forward*forward), (l1+l2)*0.999)
    bend = wp.acos(wp.clamp((reach*reach-l1*l1-l2*l2)/(2.0*l1*l2), -1.0, 1.0))
    direction = wp.atan2(-forward, vertical)
    # Match Python's atan2(-0, negative) even on devices that fold signed zero.
    if forward == 0.0 and vertical < 0.0:
        direction = -wp.pi
        if forward_unit < 0.0:
            direction = wp.pi
    thigh = direction-wp.atan2(l2*wp.sin(bend), l1+l2*wp.cos(bend))
    return wp.vec3(thigh, bend, -thigh-bend)


@wp.kernel
def write_targets(tick: wp.array(dtype=int), dt: float, distance: float, clipped: int,
                  samples: wp.array2d(dtype=float), metadata: wp.array(dtype=wp.vec3),
                  legs: wp.array(dtype=wp.vec3), order: wp.array(dtype=int),
                  target: wp.array(dtype=float)):
    c = wp.tid()
    t = float(tick[0]+1)*dt
    value = float(0.0)
    if clipped != 0:
        p = wp.clamp((t-0.6)/6.0, 0.0, 1.0)
        travelled = distance*(p-wp.sin(2.0*wp.pi*p)/(2.0*wp.pi))
        value = clip_blend(samples, metadata, t, travelled, c)
        if c == 0:
            value = 0.0
        elif c == 1:
            value = -travelled
        elif c == 2:
            value = clip_blend(samples, metadata, t, travelled, 69)
        elif c == 5:
            value += 0.45*smooth_gpu((t-6.6)/0.8)
    else:
        walk_time = wp.clamp(t-0.8, 0.0, 4.0)
        p = walk_time/4.0
        wave = smooth_gpu((t-5.8)/0.45)*(1.0-smooth_gpu((t-8.0)/0.4))
        swing = 0.22*wp.sin(wp.pi*p)**2.0*wp.sin(2.0*wp.pi*walk_time/0.9)
        if c == 1:
            value = -distance*(p-wp.sin(2.0*wp.pi*p)/(2.0*wp.pi))
        elif c == 5:
            value = 0.55*smooth_gpu(t-4.8)
        elif c == 53:  # left shoulder Z
            value = -1.32
        elif c == 56:  # right shoulder Z
            value = 1.32*(1.0-wave)+0.12*wave
        elif c == 58:
            value = -0.12
        elif c == 61:
            value = 0.12
        elif c == 52 or c == 55:
            value = swing
        elif c == 62:
            value = -1.85*wave
        elif c == 68:
            value = 0.32*wp.sin(4.0*wp.pi*wp.max(t-6.2, 0.0))*wave
        elif c == 49:
            value = -0.12*wave
        for side in range(2):
            params = legs[side]
            angles = leg_angles(t, float(side)*0.5, distance, params[0], params[1], params[2])
            if c == 6+side*3:
                value = angles[0]
            elif c == 15+side*3:
                value = angles[1]
            elif c == 24+side*3:
                value = angles[2]
    target[order[c]] = value


@wp.kernel
def tracking(poses: wp.array(dtype=wp.transform), q: wp.array(dtype=float),
             qd: wp.array(dtype=float), targets: wp.array(dtype=float),
             indices: wp.array(dtype=int), order: wp.array(dtype=int),
             metrics: wp.array(dtype=float), invalid: wp.array(dtype=int)):
    c = wp.tid()
    if c < q.shape[0] and not wp.isfinite(q[c]):
        wp.atomic_add(invalid, 0, 1)
    if c < qd.shape[0] and not wp.isfinite(qd[c]):
        wp.atomic_add(invalid, 0, 1)
    if c >= 6 and c < 69:
        wp.atomic_max(metrics, 1, wp.abs(q[order[c]]-targets[order[c]]))
    if c == 0:
        delta = wp.vec3(q[order[0]]-targets[order[0]], q[order[1]]-targets[order[1]],
                        q[order[2]]-targets[order[2]])
        wp.atomic_max(metrics, 0, wp.length(delta))
        wp.atomic_min(metrics, 2, wp.transform_get_translation(poses[indices[0]])[2])


@wp.kernel
def count_box_contacts(count: wp.array(dtype=int), shape0: wp.array(dtype=int),
                       shape1: wp.array(dtype=int), shape_body: wp.array(dtype=int),
                       is_human: wp.array(dtype=int), box_body: int,
                       total: wp.array(dtype=int)):
    c = wp.tid()
    if c < count[0]:
        a, b = int(-1), int(-1)
        if shape0[c] >= 0:
            a = shape_body[shape0[c]]
        if shape1[c] >= 0:
            b = shape_body[shape1[c]]
        if a == box_body and b >= 0:
            if is_human[b] != 0:
                wp.atomic_add(total, 0, 1)
        elif b == box_body and a >= 0:
            if is_human[a] != 0:
                wp.atomic_add(total, 0, 1)


@wp.kernel
def finish_tick(tick: wp.array(dtype=int), contacts: wp.array(dtype=int),
                box_contacts: wp.array(dtype=int), maxima: wp.array(dtype=int),
                overflow: wp.array(dtype=int), sticky_overflow: wp.array(dtype=int)):
    wp.atomic_max(maxima, 0, contacts[0])
    wp.atomic_max(maxima, 1, box_contacts[0])
    wp.atomic_or(sticky_overflow, 0, overflow[0])
    tick[0] += 1


@wp.kernel
def rigged_skin(poses: wp.array(dtype=wp.transform), indices: wp.array(dtype=int),
                rest: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3),
                weights: wp.array2d(dtype=float), joints: wp.array(dtype=wp.vec3),
                points: wp.array(dtype=wp.vec3), out_normals: wp.array(dtype=wp.vec3)):
    v = wp.tid()
    point, normal = wp.vec3(0.0), wp.vec3(0.0)
    for j in range(22):
        w = weights[v, j]
        if w != 0.0:
            transform = poses[indices[j]]
            point += w*wp.transform_point(transform, rest[v]-joints[j])
            normal += w*wp.transform_vector(transform, normals[v])
    points[v] = point
    out_normals[v] = normal/wp.max(wp.length(normal), 1.0e-8)


@wp.kernel
def smpl_frames(poses: wp.array(dtype=wp.transform), indices: wp.array(dtype=int),
                parents: wp.array(dtype=int), joints: wp.array(dtype=wp.vec3),
                frames: wp.array(dtype=wp.transform), correctives: wp.array(dtype=float)):
    # Only 24/52 joints; parent-before-child propagation in one GPU thread.
    conversion = wp.mat33(1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0)
    for j in range(parents.shape[0]):
        if j < 22:
            frames[j] = poses[indices[j]]
        else:
            p = parents[j]
            frames[j] = wp.transform_multiply(frames[p], wp.transform(joints[j]-joints[p], wp.quat_identity()))
        if j > 0:
            a = wp.quat_to_matrix(wp.transform_get_rotation(frames[parents[j]]))
            b = wp.quat_to_matrix(wp.transform_get_rotation(frames[j]))
            local = wp.transpose(conversion)*wp.transpose(a)*b*conversion-wp.identity(n=3, dtype=float)
            for row in range(3):
                for col in range(3):
                    correctives[(j-1)*9+row*3+col] = local[row, col]


@wp.kernel
def smpl_skin(frames: wp.array(dtype=wp.transform), rest: wp.array(dtype=wp.vec3),
              joints: wp.array(dtype=wp.vec3), weights: wp.array2d(dtype=float),
              basis: wp.array3d(dtype=float), correctives: wp.array(dtype=float),
              points: wp.array(dtype=wp.vec3)):
    v = wp.tid()
    correction = wp.vec3(0.0)
    for k in range(correctives.shape[0]):
        correction += wp.vec3(basis[v, 0, k], basis[v, 1, k], basis[v, 2, k])*correctives[k]
    posed = rest[v]+wp.vec3(correction[0], -correction[2], correction[1])
    point = wp.vec3(0.0)
    for j in range(joints.shape[0]):
        if weights[v, j] != 0.0:
            point += weights[v, j]*wp.transform_point(frames[j], posed-joints[j])
    points[v] = point


class DeviceSkin:
    """Both licensed SMPL(/H) and the default textured runtime pack."""
    def __init__(self, human, indices, device):
        self.textured = hasattr(human, 'rest_normals')
        self.indices = wp.array(indices, dtype=int, device=device)
        self.rest = wp.array(human.rest, dtype=wp.vec3, device=device)
        self.weights = wp.array(human.weights, dtype=float, device=device)
        self.joints = wp.array(human.joints, dtype=wp.vec3, device=device)
        self.points = wp.empty(len(human.rest), dtype=wp.vec3, device=device)
        self.normals = None
        self.device = device
        if self.textured:
            self.rest_normals = wp.array(human.rest_normals, dtype=wp.vec3, device=device)
            self.normals = wp.empty_like(self.points)
        else:
            self.parents = wp.array(human.parents, dtype=int, device=device)
            self.basis = wp.array(human.posedirs, dtype=float, device=device)
            self.correctives = wp.empty((human.count-1)*9, dtype=float, device=device)
            self.frames = wp.empty(human.count, dtype=wp.transform, device=device)

    def update(self, poses):
        if self.textured:
            wp.launch(rigged_skin, len(self.points), inputs=[poses, self.indices, self.rest,
                self.rest_normals, self.weights, self.joints, self.points, self.normals], device=self.device)
        else:
            wp.launch(smpl_frames, 1, inputs=[poses, self.indices, self.parents,
                self.joints, self.frames, self.correctives], device=self.device)
            wp.launch(smpl_skin, len(self.points), inputs=[self.frames, self.rest, self.joints,
                self.weights, self.basis, self.correctives, self.points], device=self.device)
        return self.points, self.normals


class DeviceHuman:
    """Persistent target/clock/check buffers, captured with native integration."""
    def __init__(self, physics):
        self.physics = physics
        human, behavior, device = physics.human, physics.behavior, physics.device
        self.clipped = int(hasattr(human, 'rest_normals'))
        rows, metadata = [], []
        if self.clipped:
            for name in ('idle', 'walk', 'wave'):
                q = human.data[name+'_q']
                metadata.append([len(rows), len(q), float(human.data[name+'_fps'])])
                rows.extend(np.column_stack([q, human.data[name+'_bob']]))
        else:
            rows, metadata = np.zeros((2, 70)), np.array(((0, 2, 30),)*3)
        legs = []
        for hip, knee, ankle in ((1, 4, 7), (2, 5, 8)):
            j = human.joints
            legs.append((np.linalg.norm(j[knee]-j[hip]), np.linalg.norm(j[ankle]-j[knee]),
                         -(j[ankle, 2]-j[hip, 2])))
        self.samples = wp.array(np.asarray(rows, np.float32), dtype=float, device=device)
        self.metadata = wp.array(np.asarray(metadata, np.float32), dtype=wp.vec3, device=device)
        self.legs = wp.array(legs, dtype=wp.vec3, device=device)
        self.order = wp.array(physics.coordinate_order, dtype=int, device=device)
        self.indices = wp.array(physics.indices, dtype=int, device=device)
        self.tick = wp.zeros(1, dtype=int, device=device)
        self.metrics = wp.array([0., 0., np.inf], dtype=float, device=device)
        self.invalid = wp.zeros(1, dtype=int, device=device)
        self.overflow = wp.zeros(1, dtype=int, device=device)
        self.box_contacts = wp.zeros(1, dtype=int, device=device)
        self.maxima = wp.zeros(2, dtype=int, device=device)
        body_mask = np.zeros(physics.model.body_count, np.int32)
        body_mask[physics.indices] = 1
        self.is_human = wp.array(body_mask, dtype=int, device=device)
        self.skin = DeviceSkin(human, physics.indices, device)
        self.graph = None

    def advance(self):
        p = self.physics
        wp.launch(write_targets, 69, inputs=[self.tick, p.dt, p.behavior.distance, self.clipped,
            self.samples, self.metadata, self.legs, self.order, p.control.joint_target_q], device=p.device)
        p._integrate()
        wp.launch(tracking, max(p.model.joint_coord_count, p.model.joint_dof_count, 69),
            inputs=[p.state.body_q, p.state.joint_q, p.state.joint_qd, p.control.joint_target_q,
                self.indices, self.order, self.metrics, self.invalid], device=p.device)
        self.box_contacts.zero_()
        if p.box_body is not None:
            wp.launch(count_box_contacts, p.contacts.rigid_contact_shape0.shape[0],
                inputs=[p.contacts.rigid_contact_count, p.contacts.rigid_contact_shape0,
                    p.contacts.rigid_contact_shape1, p.model.shape_body, self.is_human,
                    p.box_body, self.box_contacts], device=p.device)
        wp.launch(finish_tick, 1, inputs=[self.tick, p.contacts.rigid_contact_count,
            self.box_contacts, self.maxima, p.solver.mjw_data.overflow, self.overflow], device=p.device)

    def prepare(self):
        p = self.physics
        # Restore exact initial state after compilation. Capture itself does not
        # advance time; the first public step launches exactly one dt.
        q, qd = p.state.joint_q.numpy().copy(), p.state.joint_qd.numpy().copy()
        body_q, body_qd = p.state.body_q.numpy().copy(), p.state.body_qd.numpy().copy()

        def restore():
            p.state.joint_q.assign(q); p.state.joint_qd.assign(qd)
            p.state.body_q.assign(body_q); p.state.body_qd.assign(body_qd)
            p.next_state.joint_q.assign(q); p.next_state.joint_qd.assign(qd)
            p.next_state.body_q.assign(body_q); p.next_state.body_qd.assign(body_qd)
            p.solver.reset(p.state)
            # SolverMuJoCo.reset clears warm starts but deliberately keeps time.
            p.solver.mjw_data.time.zero_()
            p.control.joint_target_q.assign(p.control_buffer)
            self.tick.zero_(); self.invalid.zero_(); self.maxima.zero_(); self.overflow.zero_()
            self.metrics.assign(np.array([0., 0., np.inf], np.float32))

        with wp.ScopedDevice(p.device):
            self.advance()
            wp.synchronize_device(p.device)
            restore()
            if p.substeps % 2 == 0:
                with wp.ScopedCapture() as capture:
                    self.advance()
                self.graph = capture.graph
                restore()

    def step(self):
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self.advance()

    def statistics(self):
        values, maxima = self.metrics.numpy(), self.maxima.numpy()
        if self.invalid.numpy()[0] or not np.isfinite(values).all():
            raise RuntimeError('nonfinite human physics state')
        if self.overflow.numpy()[0]:
            raise RuntimeError('MuJoCo Warp contact/constraint capacity overflow')
        return values, maxima
