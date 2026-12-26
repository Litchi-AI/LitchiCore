"""Passive keyed interlock, joint motors and measured contacts on CUDA."""

import numpy as np
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.cuda_mj import CudaMjStep, ImplicitData, reduction_levels
from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_pair import tick

from . import handheld, mortise
from .keyway import profile, tumblers
from .model import BORE, PINKY_DELTA, PITCH, THICK, TOP, WIRE, build, targets
from .motion import HZ, SHORT, plan


def types(m, bench=False):
    table = np.zeros((m.ngeom, m.ngeom), dtype=np.int32)
    for i in range(m.ngeom):
        for j in range(i):
            k = 0
            for u, v in ((i, j), (j, i)):
                n = m.geom(u).name
                body = m.body(m.geom_bodyid[v]).name
                other = m.geom(v).name
                if n.startswith("skin_l_") and body == "key":
                    k = 1 if "thumb" in n else (2 if "index" in n else 0)
                elif (
                    bench
                    and n.startswith("skin_l_")
                    and body == "shackle"
                    and "index" in n
                ):
                    k = 3
                elif bench and n.startswith("skin_r_") and body == "strip":
                    k = 4
                elif bench and n.startswith("rest1_") and body == "strip":
                    k = 5
                elif n == "eccentric" and other == "follower":
                    k = 6
                elif n == "dog" and other == "catch":
                    k = 7
                elif body == "strip" and m.body(m.geom_bodyid[u]).name == "shackle":
                    k = 8
                elif n == "case" and body == "strip":
                    k = 9
                elif n == "desk" and body == "strip":
                    k = 10
                if not bench:
                    if n.startswith("skin_r_") and body == "housing":
                        k = 4 if "thumb" in n else 5
                    elif body == "key" and m.body(m.geom_bodyid[u]).name in (
                        "plug",
                        "housing",
                    ):
                        k = 3
            table[i, j] = table[j, i] = k
    return table


@wp.kernel
def control(
    index: wp.array[int],
    path: wp.array2d[float],
    q: wp.array2d[float],
    speed: wp.array[float],
    limits: wp.array[wp.vec2],
    user: wp.array2d[float],
    mode: wp.array[int],
    stop: wp.array[int],
    dt: float,
    ref: wp.array2d[float],
    grip: wp.array2d[float],
):
    e, i = wp.tid()
    k = index[0]
    if i < 14:
        if stop[e] != 0:
            ref[e, i] = q[e, i // 7 * 27 + i % 7]
            ref[e, i + 14] = 0.0
        elif mode[e] == 0:
            ref[e, i] = path[k, i]
            ref[e, i + 14] = path[k, i + 14]
        else:
            prev = ref[e, i]
            pos = wp.clamp(
                prev + dt * speed[i] * wp.clamp(user[e, i], -1.0, 1.0),
                limits[i][0],
                limits[i][1],
            )
            ref[e, i] = pos
            ref[e, i + 14] = (pos - prev) / dt
    elif stop[e] == 0:
        x = wp.where(mode[e] != 0, user[e, i], path[k, 14 + i])
        grip[e, i - 14] = wp.clamp(x, 0.0, 1.0)


@wp.kernel
def contact(
    n: wp.array[int],
    world: wp.array[int],
    pair: wp.array[wp.vec2i],
    dist: wp.array[float],
    classes: wp.array2d[int],
    force: wp.array[wp.spatial_vector],
    loads: wp.array2d[float],
    peak: wp.array2d[float],
    bad: wp.array[wp.vec2i],
):
    i = wp.tid()
    if i >= n[0] or dist[i] >= 0.0:
        return
    e = world[i]
    k = classes[pair[i][0], pair[i][1]]
    val = wp.length(wp.spatial_top(force[i]))
    wp.atomic_add(loads, e, k, val)
    wp.atomic_max(peak, e, 11, -dist[i])
    if k == 0 and val > 0.15:
        bad[e] = pair[i]


@wp.kernel
def monitor(
    q: wp.array2d[float],
    v: wp.array2d[float],
    u: wp.array2d[float],
    speed: wp.array[float],
    limits: wp.array[wp.vec2],
    load: wp.array2d[float],
    peak: wp.array2d[float],
    stop: wp.array[int],
):
    e, j = wp.tid()
    i = j // 7 * 27 + j % 7
    wp.atomic_max(peak, e, 12, wp.abs(v[e, i]) / speed[j])
    wp.atomic_max(peak, e, 13, wp.max(limits[j][0] - q[e, i], q[e, i] - limits[j][1]))
    wp.atomic_max(peak, e, 14, wp.abs(u[e, i]) / wp.where(j % 7 < 4, 87.0, 12.0))
    if j < 11:
        wp.atomic_max(peak, e, j, load[e, j])
        if load[e, j] > 200.0 or (j == 0 and load[e, 0] > 15.0):
            wp.atomic_max(stop, e, 1)


@wp.kernel
def measure(
    q: wp.array2d[float],
    v: wp.array2d[float],
    loads: wp.array2d[float],
    feedback: wp.array2d[float],
    stop: wp.array[int],
    events: wp.array2d[float],
    through: wp.array2d[float],
    pitch: float,
    top: float,
    radius: float,
    half: float,
    wire: float,
):
    e = wp.tid()
    # Intersect the moving U-leg with both faces of the strip in local space.
    r = wp.quat(q[e, 62], q[e, 63], q[e, 64], q[e, 61])
    p = wp.vec3(q[e, 58], q[e, 59], q[e, 60])
    z = wp.quat_rotate_inv(r, wp.vec3(0.0, 0.0, 1.0))
    normal = wp.max(0.1, z[2])
    a = wp.quat_rotate_inv(r, -p)
    centre = a - z * (a[2] / normal)
    projected = wp.vec2(z[0], z[1]) / normal
    for k in range(3):
        delta = wp.vec2(centre[0] - pitch * float(k), centre[1])
        through[e, k] = wp.length(delta)
    axis_z = -a[2] / normal
    through[e, 3] = axis_z
    through[e, 4] = z[2]
    delta = wp.vec2(centre[0] - pitch, centre[1])
    edge = wp.max(
        wp.length(delta + projected * half), wp.length(delta - projected * half)
    )
    through[e, 5] = radius - edge - wire / normal
    seated = q[e, 55] > -0.0003 and feedback[e, 0] < 0.000126
    turn = q[e, 54]
    lift = q[e, 57]
    thrown = q[e, 56]
    locked = lift < 0.0008 and thrown < 0.0009 and loads[e, 7] > 0.25
    threaded = (
        through[e, 1] < 0.006
        and z[2] > 0.82
        and axis_z > top + 0.004
        and axis_z < top + 0.040
        and through[e, 5] > -0.0016
    )
    supported = loads[e, 4] > 3.0
    if loads[e, 1] > 26.0 or loads[e, 2] > 26.0 or loads[e, 3] > 23.0:
        stop[e] = 2
    if feedback[e, 2] < -0.105:
        stop[e] = 3
    if loads[e, 8] > 30.0 and events[e, 2] < 0.5:
        stop[e] = 4
    if stop[e] != 0:
        return
    if seated and loads[e, 1] > 0.5 and loads[e, 2] > 0.5 and through[e, 0] < 0.005:
        events[e, 0] = 1.0
    if (
        events[e, 0] > 0.0
        and seated
        and turn > 0.22
        and thrown > 0.0025
        and loads[e, 6] > 0.1
    ):
        events[e, 1] = 1.0
    if events[e, 1] > 0.0 and lift > 0.047 and supported:
        events[e, 2] = 1.0
    if events[e, 2] > 0.0 and lift > 0.047 and supported and through[e, 1] < 0.0025:
        events[e, 3] = 1.0
    if events[e, 3] > 0.0 and loads[e, 3] > 1.0 and lift < 0.006 and threaded:
        events[e, 4] = 1.0
    if (
        events[e, 4] > 0.0
        and locked
        and threaded
        and turn < 0.085
        and loads[e, 3] < 0.15
    ):
        events[e, 5] = 1.0
    if (
        events[e, 5] > 0.0
        and locked
        and threaded
        and supported
        and loads[e, 5] > 3.0
        and loads[e, 8] > 2.0
        and through[e, 1] > 0.004
        and loads[e, 9] < 0.1
    ):
        events[e, 12] += 1.0
        events[e, 13] = wp.max(events[e, 13], loads[e, 8])
        if events[e, 12] >= 40.0:
            events[e, 6] = 1.0
    else:
        events[e, 12] = 0.0
    if (
        events[e, 6] > 0.0
        and locked
        and threaded
        and loads[e, 4] + loads[e, 5] < 0.05
        and loads[e, 3] < 0.05
    ):
        events[e, 7] = 1.0
    events[e, 8] = wp.max(events[e, 8], turn)
    events[e, 9] = wp.max(events[e, 9], lift)
    events[e, 10] = wp.max(events[e, 10], thrown)
    events[e, 11] = wp.max(events[e, 11], wp.abs(v[e, 57]))


class Station:
    def __init__(self, num_envs=1, wrong_key=False, bench=False, **params):
        if not wp.get_device().is_cuda:
            raise ValueError("The padlock station requires CUDA")
        self.m, self.visual, speeds = build(bench=bench)
        self.bench = bench
        m = self.m
        x = (
            plan(m, **params)
            if bench
            else plan(m, motion=handheld.command, seconds=handheld.DURATION, **params)
        )
        self.length = len(x)
        self.dt = 1.0 / HZ
        d = ImplicitData(m)
        d.qpos[hand.JOINTS] = x[0, :14]
        if bench:
            hand.set_grip(d.qpos)
            d.qpos[51:53] += PINKY_DELTA
            pose = targets(m)
            d.qpos[7:27] = pose[0, :20]
            d.qpos[55] = -SHORT
        else:
            pose = handheld.hold(m, d)
        mjcf.kinematics(m, d)
        self.worlds = W = num_envs
        self.sim = CudaMjStep(
            m, d, device=str(wp.get_device()), num_envs=W, contacts=128, rows=400
        )
        if not bench:
            self.sim.model.body_tree = reduction_levels(m)
            self.jac = wp.array(handheld.approach_jac(m, x), dtype=wp.vec3)
            self.correction = wp.zeros(W, dtype=wp.vec3)
        self.d = self.sim.data
        self.grip = wp.array(np.tile(x[0, 28:], (W, 1)), dtype=float)
        self.trim = wp.zeros((W, 40), dtype=float)
        self.pose = wp.array(pose, dtype=float)
        self.bounds = wp.array(m.actuator_ctrlrange, dtype=wp.vec2)
        self.joint_range = wp.array(m.jnt_range[hand.DIGITS], dtype=wp.vec2)
        self.speed = wp.array(speeds, dtype=float)
        self.limits = wp.array(m.jnt_range[hand.JOINTS], dtype=wp.vec2)
        self.path = wp.array(x, dtype=float)
        self.ref = wp.array(np.tile(x[0, :28], (W, 1)), dtype=float)
        self.start = wp.clone(self.ref)
        self.initial_grip = wp.clone(self.grip)
        self.index = wp.zeros(1, dtype=int)
        self.user = wp.zeros((W, 16), dtype=float)
        self.mode = wp.zeros(W, dtype=int)
        self.stop = wp.zeros(W, dtype=int)
        self.classes = wp.array(types(m, bench), dtype=int)
        self.bad = wp.zeros(W, dtype=wp.vec2i)
        self.points = wp.array(profile(), dtype=wp.vec3)
        self.pins = wp.zeros((W, 5), dtype=float)
        self.feedback = wp.zeros((W, 3), dtype=float)
        self.events = wp.zeros((W, 14), dtype=float)
        self.through = wp.zeros((W, 6), dtype=float)
        self.loads = wp.zeros((W, 11), dtype=float)
        self.peak = wp.zeros((W, 15), dtype=float)
        self.mismatch = wp.full(W, value=0.001 if wrong_key else 0.0, dtype=float)
        self.ids = wp.array(np.arange(self.d.naconmax, dtype=np.int32), dtype=int)
        self.force = wp.zeros(self.d.naconmax, dtype=wp.spatial_vector)
        self.pin_forces()
        self.measure()

    def measure(self):
        wp.launch(
            measure if self.bench else mortise.check,
            self.worlds,
            [
                self.d.qpos,
                self.d.qvel,
                self.loads,
                self.feedback,
                self.stop,
                self.events,
                self.through,
            ]
            + ([PITCH, TOP, BORE, THICK * 0.5, WIRE] if self.bench else []),
        )

    def pin_forces(self):
        d = self.d
        wp.launch(
            tumblers if self.bench else mortise.cut_forces,
            self.worlds,
            [
                d.qpos,
                d.qvel,
                self.mismatch,
                self.points,
                self.pins,
                d.qfrc_applied,
                self.feedback,
            ],
        )

    def enqueue(self):
        d = self.d
        wp.launch(
            control,
            (self.worlds, 16),
            [
                self.index,
                self.path,
                d.qpos,
                self.speed,
                self.limits,
                self.user,
                self.mode,
                self.stop,
                self.dt,
                self.ref,
                self.grip,
            ],
        )
        if not self.bench:
            wp.launch(
                mortise.servo,
                self.worlds,
                [
                    self.index,
                    self.mode,
                    self.stop,
                    self.jac,
                    self.through,
                    self.loads,
                    self.correction,
                    self.ref,
                ],
            )
        wp.launch(
            hand.actuate,
            (self.worlds, 54),
            [
                d.qpos,
                d.qvel,
                d.qfrc_bias,
                self.ref,
                self.pose,
                self.grip,
                self.bounds,
                self.trim,
                self.joint_range,
                d.ctrl,
            ],
        )
        self.pin_forces()
        self.sim.integrate()
        self.loads.zero_()
        self.sim.contact_forces(self.ids, True, self.force)
        wp.launch(
            contact,
            d.naconmax,
            [
                d.nacon,
                d.contact.worldid,
                d.contact.geom,
                d.contact.dist,
                self.classes,
                self.force,
                self.loads,
                self.peak,
                self.bad,
            ],
        )
        wp.launch(
            monitor,
            (self.worlds, 14),
            [
                d.qpos,
                d.qvel,
                d.ctrl,
                self.speed,
                self.limits,
                self.loads,
                self.peak,
                self.stop,
            ],
        )
        self.measure()
        self.sim.check_step()
        wp.launch(tick, 1, [self.index])

    def step(self):
        if self.sim.steps >= self.length:
            raise RuntimeError("Reset required")
        self.sim.step(self.enqueue)

    def reset(self):
        self.sim.reset()
        if not self.bench:
            self.correction.zero_()
        wp.copy(self.ref, self.start)
        wp.copy(self.grip, self.initial_grip)
        for b in (
            self.index,
            self.mode,
            self.stop,
            self.peak,
            self.loads,
            self.feedback,
            self.events,
            self.through,
            self.bad,
            self.user,
            self.trim,
        ):
            b.zero_()
        self.pin_forces()
        self.measure()
