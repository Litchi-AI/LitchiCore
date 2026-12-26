"""CUDA feedback for staged MuJoCo fixtures with articulated hands."""

import mujoco
import numpy as np
import warp as wp

from ..robot import panda_wrist
from .cuda_mj import CudaMjStep
from ..robot.dexterous_hand import DIGITS


@wp.struct
class Hand:
    wrist: wp.array(dtype=int)
    fingers: wp.array(dtype=int)
    opened: wp.array(dtype=float)
    closed: wp.array(dtype=float)
    anchor: wp.vec3
    offset: wp.vec3
    origin: wp.vec3
    mount: int


def hand_binding(h, device):
    """Share the calibrated static joint poses and actuator mapping."""
    x = Hand()
    x.wrist = wp.array(h.act, dtype=int, device=device)
    x.fingers = wp.array(h.fingers, dtype=int, device=device)
    x.opened = wp.array(h.open, dtype=float, device=device)
    x.closed = wp.array(h.closed, dtype=float, device=device)
    x.anchor = wp.vec3(*h.anchor)
    x.offset = wp.vec3(*(h.basis @ h.anchor))
    x.origin = wp.vec3(*h.origin)
    x.mount = h.world.model.body(h.prefix + "mount").id
    return x


@wp.func
def drive(e: int, ctrl: wp.array2d(dtype=float), hand: Hand, point: wp.vec3,
          closure: float, turn: wp.mat33, angles: wp.vec3):
    shift = point - turn * hand.offset - hand.origin
    for j in range(3):
        ctrl[e, hand.wrist[j]] = shift[j]
        ctrl[e, hand.wrist[3+j]] = angles[j]
    c = wp.clamp(closure, 0.0, 1.0)
    for j in range(20):
        ctrl[e, hand.fingers[j]] = hand.opened[j] + c * (hand.closed[j] - hand.opened[j])


@wp.func
def anchor(e: int, h: Hand, x: wp.array2d(dtype=wp.vec3), r: wp.array2d(dtype=wp.mat33)):
    return x[e, h.mount] + r[e, h.mount] * h.anchor


@wp.func
def scurve(t: float, duration: float):
    u = wp.clamp(t / duration, 0.0, 1.0)
    a = wp.max(u - 0.25, 0.0)
    b = wp.max(u - 0.75, 0.0)
    return (32.0/6.0) * (u*u*u - 2.0*a*a*a + 2.0*b*b*b)


@wp.func
def blend(t: float, duration: float):
    u = wp.clamp(t / duration, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@wp.func
def clamp3(x: wp.vec3, limit: float):
    return wp.vec3(wp.clamp(x[0], -limit, limit), wp.clamp(x[1], -limit, limit), wp.clamp(x[2], -limit, limit))


@wp.func
def rotate(r: wp.vec3):
    angle = wp.length(r)
    if angle < 1.0e-9:
        return wp.identity(n=3, dtype=float)
    return wp.quat_to_matrix(wp.quat_from_axis_angle(r / angle, angle))


@wp.func
def xyz(m: wp.mat33):
    # Intrinsic XYZ controls, on the calibrated wrist's nonsingular range.
    return wp.vec3(wp.atan2(-m[1, 2], m[2, 2]), wp.asin(wp.clamp(m[0, 2], -1.0, 1.0)),
                   wp.atan2(-m[0, 1], m[0, 0]))


@wp.struct
class Stages:
    index: wp.array(dtype=int)
    entered: wp.array2d(dtype=wp.float64)
    clock: wp.array(dtype=wp.float64)
    dt: wp.float64


@wp.func
def age(e: int, stages: Stages):
    return stages.clock[e] - stages.entered[e, stages.index[e]]


@wp.func
def transition(e: int, stages: Stages):
    k = stages.index[e] + 1
    stages.index[e] = k
    stages.entered[e, k] = stages.clock[e]


@wp.kernel
def _forces(
    count: wp.array(dtype=int),
    worlds: wp.array(dtype=int),
    pairs: wp.array(dtype=wp.vec2i),
    addresses: wp.array2d(dtype=int),
    force: wp.array2d(dtype=float),
    channel: wp.array2d(dtype=int),
    result: wp.array2d(dtype=float),
):
    k = wp.tid()
    if k >= count[0]:
        return
    a = addresses[k, 0]
    g = pairs[k]
    if a < 0 or a >= force.shape[1] or g[0] < 0 or g[1] < 0:
        return
    c = channel[g[0], g[1]]
    e = worlds[k]
    if c >= 0 and force[e, a] > 1.0e-5:
        wp.atomic_add(result, e, c, force[e, a])


def hand_contacts(hand, parts):
    """Return thumb, other digits, and any remaining collision pads."""
    groups = [[], [], []]
    for name in hand.world.geom_names:
        if name.startswith(hand.prefix) and name.endswith("_contact"):
            digit = next((j for j, d in enumerate(DIGITS) if name.startswith(hand.prefix+d)), None)
            groups[2 if digit is None else int(digit != 0)].extend((name, p) for p in parts)
    return groups


class HandSequence:
    """Integrate real controls, loaded pairs and stage transitions inside one graph."""

    def __init__(self, world, cfg, channels, *, stages, contacts, rows, damping=False, changes_constraints=False, ccd_contacts=None):
        if world.model.opt.cone != mujoco.mjtCone.mjCONE_ELLIPTIC:
            raise ValueError("hand fixtures require elliptic contact normals")
        self.world = world
        sim = cfg["sim"]
        n = sim.get("num_envs", 1)
        self.rigid = CudaMjStep(
            world.model, world.data, device=sim.get("device", "cuda:0"), num_envs=n,
            contacts=contacts, rows=rows, ccd_contacts=ccd_contacts,
            batch_sizes={"dof_damping": n} if damping else None,
        )
        self.changes_constraints = changes_constraints
        self.changes_damping = damping
        self.device = self.rigid.device
        self.n = self.rigid.num_envs
        self.arms = [
            (panda_wrist.bind(h, self.device), wp.zeros((self.n, 3), dtype=float, device=self.device))
            for h in getattr(world, "torque_arms", ())
        ]
        self.initial_ctrl = wp.clone(self.rigid.data.ctrl)
        labels = np.full((world.model.ngeom, world.model.ngeom), -1, np.int32)
        for i, group in enumerate(channels):
            for first, second in group:
                a, b = world.model.geom(first).id, world.model.geom(second).id
                if labels[a, b] not in (-1, i):
                    raise ValueError("contact pair assigned to conflicting channels")
                labels[a, b] = labels[b, a] = i
        self.labels = wp.array(labels, dtype=int, device=self.device)
        self.loads = wp.zeros((self.n, len(channels)), dtype=float, device=self.device)
        self.stages = Stages()
        self.stages.dt = world.model.opt.timestep
        self.stages.clock = wp.zeros(self.n, dtype=wp.float64, device=self.device)
        self.stages.index = wp.zeros(self.n, dtype=int, device=self.device)
        self.stages.entered = wp.zeros((self.n, stages), dtype=wp.float64, device=self.device)
        self.iteration_limits = 0
        self.results = []
        self.failures = {}

    # Fixtures using the impulse of the completed step can collect forces
    # before the next control pass rebuilds the contact indices for the next step.
    integrated_loads = False

    def after_solve(self):
        pass

    def _advance(self):
        self.command()
        for servo in self.arms:
            panda_wrist.command(servo, self.rigid.data, self.n, self.device)
        self.rigid.integrate()
        self.rigid.check_step()
        self.after_solve()
        if self.integrated_loads:
            self.collect_loads()
            if self.changes_constraints:
                # Breaking a weld invalidates contact and constraint indices.
                # The next full step will rebuild them. Feedback only needs
                # the new body and geometry transforms here.
                self.rigid.solver.kinematics()
            else:
                self.rigid.solver.prepare_control()
        else:
            # Some fixtures explicitly require a second, post-step solve.
            self.rigid.evaluate()
            self.collect_loads()
        self.rigid.check_step()
        self.feedback()

    def collect_loads(self):
        d = self.rigid.data
        self.loads.zero_()
        wp.launch(_forces, dim=d.naconmax, inputs=[
            d.nacon, d.contact.worldid, d.contact.geom, d.contact.efc_address,
            d.efc.force, self.labels, self.loads,
        ], device=self.device)

    def step(self):
        self.rigid.step(self._advance, distinct_first=True)

    def reset(self):
        self.rigid.reset()
        wp.copy(self.rigid.data.ctrl, self.initial_ctrl)
        self.stages.clock.zero_()
        self.stages.index.zero_()
        self.stages.entered.zero_()
        self.loads.zero_()
        self.rigid.data.overflow.zero_()
        self.iteration_limits = 0
        self.results.clear()
        self.failures.clear()
        for _, stats in self.arms:
            stats.zero_()
        self.reset_task()

    def observe(self):
        """Refresh world zero only at explicit recording/verification boundaries."""
        w = self.world
        d = self.rigid.data
        self.rigid.observe(w.data)
        for name in ("xpos", "xmat", "geom_xpos", "geom_xmat"):
            dest = getattr(w.data, name)
            dest[:] = getattr(d, name)[:1].numpy()[0].reshape(dest.shape)
        w.stage = int(self.stages.index[:1].numpy()[0])
        w.entered = self.stages.entered[:1].numpy()[0, :w.stage + 1].tolist()
        for h, (_, stats) in zip(getattr(w, "torque_arms", ()), self.arms):
            h.peak_error, h.peak_torque, h.peak_speed = map(float, stats[:1].numpy()[0])
        self.read_visible()

    def validate(self):
        self.rigid.validate()
        flags = self.rigid.data.overflow.numpy()
        iterations = self.rigid.iteration_flags
        self.iteration_limits = int(np.count_nonzero(flags & iterations))
        storage_errors = np.flatnonzero(flags & ~iterations)
        if storage_errors.size:
            i = int(storage_errors[0])
            raise RuntimeError(f"MuJoCo Warp capacity flag {int(flags[i])} in world {i}")
        self.results = self.reports()
        if len(self.results) != self.n:
            raise RuntimeError("incomplete fixture batch")
        for i, values in enumerate(self.results):
            if not np.isfinite(list(values.values())).all():
                raise RuntimeError(f"non-finite fixture measurement in world {i}")
        self.failures = {i: values for i, values in enumerate(self.results) if not values["success"]}
