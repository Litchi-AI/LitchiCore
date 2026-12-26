"""Two-way direct pinching on the original Newton VBD shirt.

Sphere contacts use Sharpa's actual distal pad centres. A finite Coulomb
traction law models the sub-cell wrinkle squeezed between opposing pads.
"""

import mujoco as mj
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation as Rot

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.cuda_mj import CudaMjStep
from litchisim.engine.robot.panda_pair import tick
from litchisim.engine.robot.sharpa_control import commands, effort, limits

from ..cloth import Garment
from .motion import PADS, build, plan


@wp.kernel
def sweep(
    pos: wp.array2d(dtype=wp.vec3),
    rot: wp.array2d(dtype=wp.mat33),
    ids: wp.array(dtype=int),
    prev: wp.array(dtype=wp.transform),
    u: float,
    v: float,
    hz: float,
    x0: wp.array(dtype=wp.transform),
    x1: wp.array(dtype=wp.transform),
    v0: wp.array(dtype=wp.spatial_vector),
    v1: wp.array(dtype=wp.spatial_vector),
):
    k = wp.tid()
    e = k // ids.shape[0]
    gid = ids[k % ids.shape[0]]
    p = wp.transform_get_translation(prev[k])
    q = pos[e, gid]
    r0 = wp.transform_get_rotation(prev[k])
    r1 = wp.quat_from_matrix(rot[e, gid])
    if wp.dot(r1, r0) < 0.0:
        r1 = -r1
    dq = r1 * wp.quat_inverse(r0)
    x0[k] = wp.transform(p + (q - p) * u, wp.quat_slerp(r0, r1, u))
    x1[k] = wp.transform(p + (q - p) * v, wp.quat_slerp(r0, r1, v))
    vel = wp.spatial_vector((q - p) * hz, wp.vec3(dq[0], dq[1], dq[2]) * (2.0 * hz))
    v0[k] = vel
    v1[k] = vel
    if v >= 1.0:
        prev[k] = wp.transform(q, r1)


@wp.kernel
def sense(
    q: wp.array(dtype=wp.vec3),
    tips: wp.array(dtype=wp.transform),
    distances: wp.array(dtype=float),
    stride: int,
    count: int,
    margin: float,
):
    e, j = wp.tid()
    p = q[e * stride + j]
    for a in range(2):
        off = e * count + a * 5
        if wp.length(p - wp.transform_get_translation(tips[off])) < 0.065:
            for digit in range(3):
                t = wp.transform_get_translation(tips[off + digit])
                radius = wp.where(digit == 0, 0.009, 0.008)
                wp.atomic_min(distances, off + digit, wp.length(p - t) - radius - margin)


@wp.kernel
def pinch(
    q: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    f: wp.array(dtype=wp.vec3),
    tips: wp.array(dtype=wp.transform),
    vel: wp.array(dtype=wp.spatial_vector),
    state: wp.array2d(dtype=int),
    rest: wp.array2d(dtype=wp.vec3),
    rod: wp.array(dtype=int),
    com: wp.array2d(dtype=wp.vec3),
    loads: wp.array2d(dtype=wp.spatial_vector),
    diagnostics: wp.array2d(dtype=float),
    log: wp.array2d(dtype=float),
    distances: wp.array(dtype=float),
    shirt: int,
    weight: float,
    mu: float,
    reach: float,
    spring: float,
    damping: float,
):
    e, j = wp.tid()
    i = e * state.shape[1] + j
    p = q[i]
    force = -v[i] * (mass[j] * 1.7)
    if j < shirt:
        for a in range(2):
            l = 2 * e + a
            k = e * rod.shape[0] + a * 5
            thumb = wp.transform_get_translation(tips[k])
            dt = wp.length(p - thumb)
            if dt > reach + 0.006:
                if state[l, j] > 0:
                    wp.atomic_add(log, l, 1, 1.0)
                state[l, j] = 0
                continue
            pa = wp.transform_get_translation(tips[k + 1])
            pb = wp.transform_get_translation(tips[k + 2])
            digit = wp.where(wp.length(p - pa) < wp.length(p - pb), 1, 2)
            if state[l, j] > 0:
                digit = state[l, j]
            finger = wp.transform_get_translation(tips[k + digit])
            dd = wp.length(p - finger)
            gap = wp.length(finger - thumb) - 0.017
            mid = (thumb + finger) * 0.5
            root_v = wp.spatial_top(vel[k])
            tip_v = wp.spatial_top(vel[k + digit])
            close = wp.dot(tip_v - root_v, finger - thumb)
            opposed = wp.max(distances[k], distances[k + digit])
            if gap > 0.0065 or dd > reach + 0.004 or mu <= 0.0 or opposed > 0.0039:
                if state[l, j] > 0:
                    wp.atomic_add(log, l, wp.where(gap > 0.0065, 2, 3), 1.0)
                state[l, j] = 0
            elif (
                state[l, j] == 0
                and gap < 0.0046
                and close < -0.00005
                and opposed < 0.00155
                and dt < reach
                and dd < reach - 0.0006
            ):
                wp.atomic_add(log, l, 0, 1.0)
                wp.atomic_max(log, l, 6, opposed)
                state[l, j] = digit
                rest[l, j] = p - mid
                wp.atomic_add(diagnostics, l, 0, 1.0)
            if state[l, j] > 0:
                delta = mid + rest[l, j] - p
                rel = (root_v + tip_v) * 0.5 - v[i]
                normal = wp.min(0.75, wp.max(0.0, 0.0065 - gap) * 145.0)
                cap = normal * mu
                grip = (delta * spring + rel * damping) * mass[j]
                if wp.length(delta) > 0.0055:
                    wp.atomic_add(log, l, 4, 1.0)
                    state[l, j] = -1
                    wp.atomic_add(diagnostics, l, 1, 1.0)
                else:
                    if wp.length(grip) > cap:
                        wp.atomic_add(log, l, 5, 1.0)
                        grip = wp.normalize(grip) * cap
                    wp.atomic_max(log, l, 7, wp.length(grip))
                    wp.atomic_max(log, l, 8, wp.length(delta))
                    wp.atomic_max(log, l, 9, gap)
                    wp.atomic_max(log, l, 10, opposed)
                    force = force + grip
                    wp.atomic_add(diagnostics, l, 2, wp.length(grip) * weight)
                    for h in range(2):
                        idx = rod[a * 5 + digit * h]
                        react = -0.5 * grip
                        wp.atomic_add(
                            loads,
                            e,
                            idx,
                            wp.spatial_vector(react, wp.cross(p - com[e, idx], react)) * weight,
                        )
    f[i] = f[i] + force


@wp.kernel
def react(
    n: wp.array(dtype=int),
    shape: wp.array(dtype=int),
    body: wp.array(dtype=int),
    w: wp.array(dtype=wp.spatial_vector),
    origin: wp.array(dtype=wp.transform),
    rod: wp.array(dtype=int),
    com: wp.array2d(dtype=wp.vec3),
    load: wp.array2d(dtype=wp.spatial_vector),
    weight: float,
):
    i = wp.tid()
    if i < n[0]:
        k = body[shape[i]]
        if k >= 0:
            e = k // rod.shape[0]
            b = rod[k % rod.shape[0]]
            t = wp.spatial_bottom(w[i]) + wp.cross(
                wp.transform_get_translation(origin[k]) - com[e, b], wp.spatial_top(w[i])
            )
            wp.atomic_add(load, e, b, wp.spatial_vector(wp.spatial_top(w[i]), t) * weight)


class Direct:
    def __init__(self, args, previous=None, sides=None, *, soft_jersey=False):
        self.args = args
        hz = args.hz
        m, _, speed = build(1.0 / hz)
        self.m = m
        if previous is None:
            ref = plan(
                m,
                seconds=args.seconds,
                hz=hz,
                no_close=args.open,
                sides=sides,
                lift=args.lift,
                drop=args.drop,
                preload=args.preload,
                release=args.release,
                hem_offset=args.hem_offset,
                elbow_y=args.elbow_y,
                elbow_x=args.elbow_x,
                elbow_z=args.elbow_z,
                elbow_end=args.elbow_end,
                cuff_x=args.cuff_x,
                carry_x=args.carry_x,
                phase=args.phase,
                offset=args.offset,
                fold_x=args.fold_x,
                finish=args.finish,
                narrow=args.narrow,
                roll=args.roll,
                pullaway=args.pullaway,
                sleeve_release=args.sleeve_release,
                hem_release=args.hem_release,
                hem_height=args.hem_height,
                cuff=args.cuff,
                height=args.height,
                tuck=args.tuck,
                hem=args.hem,
                hy=args.hy,
                end=args.end,
                cy=args.cy,
                carry=args.carry,
            )
        else:
            ref = plan(
                m, seconds=args.seconds, hz=hz, seed=previous["q"], sides=sides, no_close=args.open
            )
            if np.max(np.abs(ref[0, :58] - previous["q"])) >= 0.003:
                raise ValueError("Regrasp target is discontinuous at the handoff")
        self.ref = wp.array(ref, dtype=float)
        host = mj.MjData(m)
        host.qpos[:] = ref[0, :58]
        mjcf.kinematics(m, host)
        self.n = args.worlds
        self.arm = CudaMjStep(m, host, device="cuda:0", num_envs=self.n, contacts=80, rows=260)
        self.spec = wp.array(np.c_[m.jnt_range, speed, m.actuator_ctrlrange[:, 1]], dtype=wp.vec4)
        self.caps = wp.array(m.actuator_ctrlrange[:, 1].copy(), dtype=float)
        self.target = wp.array(np.tile(ref[0], (self.n, 1)), dtype=float)
        self.active = wp.zeros(self.n, dtype=int)
        self.action = wp.zeros((self.n, 58), dtype=float)
        self.peak = wp.zeros((self.n, 14), dtype=float)
        self.i = wp.zeros(1, dtype=int)
        ids = np.array([m.geom(n).id for n in PADS])
        ids = np.r_[ids, [i for i in range(m.ngeom) if m.geom(i).name.endswith("_skin")]]
        self.count = len(ids)
        shapes = []
        for id_ in ids:
            kind = {
                int(mj.mjtGeom.mjGEOM_SPHERE): "sphere",
                int(mj.mjtGeom.mjGEOM_CAPSULE): "capsule",
                int(mj.mjtGeom.mjGEOM_BOX): "box",
            }[m.geom_type[id_]]
            size = m.geom_size[id_].copy()
            if kind == "sphere":
                size[0] += args.pad_margin
            if kind == "capsule":
                size[0] += args.shaft_margin
            shapes.append((kind, size))
        self.geom = wp.array(ids, dtype=int)
        self.rod = wp.array(m.geom_bodyid[ids].copy(), dtype=int)
        poses = np.c_[
            host.geom_xpos[ids], Rot.from_matrix(host.geom_xmat[ids].reshape(-1, 3, 3)).as_quat()
        ]
        self.prev = wp.array(np.tile(poses, (self.n, 1)), dtype=wp.transform)
        material = {"ke": 255.0, "density": 0.19} if soft_jersey else {}
        self.g = g = Garment(
            insert=True,
            long_sleeve=True,
            kb=args.bend,
            num_envs=self.n,
            finger_shapes=shapes,
            iterations=args.iter,
            **material,
        )
        if soft_jersey:
            g.model.soft_contact_mu = 0.75
        self.state = wp.zeros((self.n * 2, g.n), dtype=int)
        self.rest = wp.zeros((self.n * 2, g.n), dtype=wp.vec3)
        self.log = wp.zeros((self.n * 2, 11), dtype=float)
        self.stats = wp.zeros((self.n * 2, 3), dtype=float)
        self.distances = wp.full(self.count * self.n, value=0.1, dtype=float)
        self.ix = ids[:10]
        if previous is not None:
            self.restore(previous, host, ids)

    def restore(self, row, host, ids):
        """Rebuild broad phase only at an unloaded, released pose."""
        if any(np.any(row[name]) for name in ("contact", "load", "state", "e")):
            raise ValueError("Cannot restart with live fingertip contacts")
        d = self.arm.data
        g = self.g
        # Geom poses in a recorded MuJoCo Warp tick precede integration.
        host.qpos[:] = row["q"] - self.arm.dt * row["v"]
        mjcf.kinematics(self.m, host)
        shape = np.c_[
            host.geom_xpos[ids], Rot.from_matrix(host.geom_xmat[ids].reshape(-1, 3, 3)).as_quat()
        ]
        if np.max(np.abs(shape[:10, :3] - row["tips"])) > 2.0e-6:
            raise ValueError("Inconsistent hand geometry in prior frame")
        self.prev.assign(shape.astype(np.float32))
        for array, name in [(d.qpos, "q"), (d.qvel, "v"), (d.ctrl, "u"), (self.peak, "peak")]:
            array.assign(row[name][None, :])
        for stage in (g.s, g.next):
            stage.particle_q.assign(row["x"])
            stage.particle_qd.assign(row["xd"])
        g.solver.reset(g.s, flags=0)
        self.log.assign(row["events"])

    def controls(self):
        wp.launch(
            commands,
            (self.n, 58),
            inputs=[
                self.i,
                self.ref,
                self.spec,
                self.arm.dt,
                self.active,
                self.action,
                self.target,
            ],
        )

    def enqueue(self):
        a = self.arm
        d = a.data
        g = self.g
        args = self.args
        self.controls()
        wp.launch(
            effort,
            (self.n, 58),
            inputs=[d.qpos, d.qvel, d.qfrc_bias, self.target, self.caps, d.ctrl],
        )
        a.integrate()
        wp.launch(tick, 1, inputs=[self.i])
        a.check_step()
        wp.launch(
            limits, (self.n, 58), inputs=[self.spec, d.qpos, d.qvel, d.ctrl, self.peak, d.nefc]
        )
        d.xfrc_applied.zero_()
        self.stats.zero_()
        n = args.substeps
        for j in range(n):
            s, o = g.s, g.next
            wp.launch(
                sweep,
                self.count * self.n,
                inputs=[
                    d.geom_xpos,
                    d.geom_xmat,
                    self.geom,
                    self.prev,
                    j / n,
                    (j + 1) / n,
                    float(args.hz),
                    s.body_q,
                    o.body_q,
                    s.body_qd,
                    o.body_qd,
                ],
            )
            self.distances.fill_(0.1)
            s.particle_f.zero_()
            wp.launch(
                sense,
                (self.n, g.shirt),
                inputs=[s.particle_q, s.body_q, self.distances, g.n, self.count, args.pad_margin],
            )
            wp.launch(
                pinch,
                (self.n, g.n),
                inputs=[
                    s.particle_q,
                    s.particle_qd,
                    g.model.particle_mass,
                    s.particle_f,
                    s.body_q,
                    s.body_qd,
                    self.state,
                    self.rest,
                    self.rod,
                    d.xipos,
                    d.xfrc_applied,
                    self.stats,
                    self.log,
                    self.distances,
                    g.shirt,
                    1.0 / n,
                    args.mu,
                    args.reach,
                    args.spring,
                    args.damping,
                ],
            )
            g.advance(a.dt / n, self.feedback)

    def feedback(self, body, pose):
        g = self.g
        c = g.contacts
        d = self.arm.data
        wp.launch(
            react,
            c.soft_contact_max,
            inputs=[
                c.soft_contact_count,
                c.soft_contact_shape,
                body,
                g.loads.contact_f,
                pose,
                self.rod,
                d.xipos,
                d.xfrc_applied,
                1.0 / self.args.substeps,
            ],
        )

    def record(self):
        d = self.arm.data
        g = self.g
        q, v = d.qpos.numpy()[0], d.qvel.numpy()[0]
        tips = d.geom_xpos.numpy()[0, self.ix]
        x = g.q.numpy().reshape(self.n, -1, 3)[0]
        vel = g.qd.numpy().reshape(self.n, -1, 3)[0]
        state = self.state.numpy()[:2]
        values = dict(
            events=self.log.numpy().copy(),
            max_vbd_contacts=self.g.peak.numpy()[0],
            distances=self.distances.numpy().copy(),
            q=q,
            v=v,
            x=x,
            xd=vel,
            tips=tips,
            e=(state > 0).sum(1),
            state=state,
            contact=self.stats.numpy().copy(),
            u=d.ctrl.numpy()[0],
            load=d.xfrc_applied.numpy()[0, self.m.geom_bodyid[self.ix]],
            peak=self.peak.numpy()[0],
            invalid=[int(self.arm.invalid.numpy()[0]), int(g.invalid.numpy()[0])],
        )
        return {key: np.array(value, copy=True) for key, value in values.items()}
