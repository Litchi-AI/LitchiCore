"""One torque-controlled Panda collects two spring-loaded pipettes in succession."""

from typing import Any

import mujoco
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.cuda_hand import (
    Hand,
    HandSequence,
    clamp3,
    drive,
    hand_binding,
    hand_contacts,
    rotate,
    scurve,
    xyz,
)
from litchisim.engine.backend.mujoco_contacts import ContactSequence
from litchisim.engine.robot.panda_hand import PandaHand
from litchisim.engine.backend.custom.capillary_batch import CapillarySpec, CapillaryState

from .geometry import FLASK_PROFILE

F = wp.float64
STROKE = 0.0105


@wp.struct
class Loop:
    trim: wp.vec3
    attitude: wp.vec3
    force: float
    held: float
    gap: float
    entered: int


@wp.kernel(enable_backward=False)
def _hold(
    h: Hand,
    t0: wp.array(dtype=wp.float64),
    state: wp.array2d(dtype=Loop),
    ids: wp.array2d(dtype=int),
    q: wp.array2d(dtype=float),
    x: wp.array2d(dtype=wp.vec3),
    m: wp.array2d(dtype=wp.mat33),
    ctrl: wp.array2d(dtype=float),
    dt: float,
    enabled: float,
    actions: wp.array2d(dtype=float),
    override: wp.array(dtype=bool),
    residual: wp.array2d(dtype=float),
    invalid: wp.array(dtype=int),
):
    e = wp.tid()
    if override[e]:
        for k in range(7):
            if not wp.isfinite(actions[e, k]):
                invalid[e] = 2
                return
        point = wp.vec3(actions[e, 0], actions[e, 1], actions[e, 2])
        basis = rotate(wp.vec3(actions[e, 3], actions[e, 4], actions[e, 5]))
        drive(e, ctrl, h, point, actions[e, 6] * enabled, basis, xyz(basis))
        return
    now = float(t0[e])
    tool = 0
    if now >= 15.0:
        tool = 1
    t = now - 15.0 * float(tool)
    j = ids[tool, 0]
    pad = ids[tool, 1]
    r = state[e, tool]
    station = 0.32 + 0.22 * float(tool)
    rest = wp.vec3(station, 0.042, 0.190)
    high = rest + wp.vec3(0.0, 0.0, 0.077)
    src = wp.vec3(station, -0.12, 0.267)
    dip = wp.vec3(station, -0.12, 0.140)
    rec = wp.vec3(0.43, -0.12, 0.267)
    above = wp.vec3(0.43, -0.12, 0.240)
    goal = wp.lerp(high, rest, scurve(t, 0.64))
    goal += (high - rest) * scurve(t - 1.36, 0.59)
    goal += (src - high) * scurve(t - 2.03, 1.06)
    goal += (dip - src) * scurve(t - 3.4, 0.94)
    goal += (src - dip) * scurve(t - 6.14, 1.03)
    goal += (rec - src) * scurve(t - 7.34, 0.95)
    goal += (above - rec) * scurve(t - 8.39, 0.43)
    goal += (rec - above) * scurve(t - 10.49, 0.39)
    goal += wp.vec3(station - 0.43, 0.0, 0.0) * scurve(t - 10.75, 0.72)
    goal += wp.vec3(0.0, 0.162, 0.0) * scurve(t - 11.42, 0.90)
    # Seat the collar and let the tool settle before opening the fingers.
    goal += (rest - high) * scurve(t - 12.35, 0.48)
    goal += (high - rest) * scurve(t - 13.20, 0.50)
    if tool == 0:
        goal += wp.vec3(0.22 * scurve(t - 13.72, 1.28), 0.0, 0.0)
    opening = wp.clamp((q[e, pad] + q[e, pad + 1]) / STROKE, 0.0, 1.0)
    # Elastic finger pads compress the bulb. Their measured displacement
    # closes the loop while the tool is immersed or dispensing.
    target = 0.55 - 0.38 * scurve(t - 4.51, 1.49)
    target += 0.46 * scurve(t - 8.93, 1.35) - 0.24 * scurve(t - 10.33, 0.6)
    closure = 0.73 * scurve(t - 0.66, 0.54)
    turn = wp.identity(n=3, dtype=float)
    release = 12.90
    if t > 1.17 and t < release:
        axis = m[e, j] * wp.vec3(0.0, 0.0, 1.0)
        err = wp.cross(axis, wp.vec3(0.0, 0.0, 1.0))
        r.attitude = clamp3(r.attitude + err * dt * 9.0, 0.44)
        turn = rotate(r.attitude + 0.58 * err)
        comp = target - opening
        r.force = wp.clamp(r.force + dt * comp * 5.0, -0.48, 0.235)
        closure = wp.clamp(closure + r.force + 0.08 * comp, 0.22, 0.99)
        correction = goal - x[e, j]
        if t > 2.70 and t < 10.75:
            # Centre the tube at the neck (65 to 95 mm above
            # the bench). The projected lever arm is limited
            # by the tube length. Only steer laterally.
            lever = wp.clamp((x[e, j][2] - 0.080) / wp.max(axis[2], 0.5), 0.055, 0.127)
            correction += lever * wp.vec3(axis[0], axis[1], 0.0)
        r.trim = clamp3(r.trim + clamp3(correction, 0.002) * dt * 16.0, 0.019)
        goal += r.trim
    if t >= release:
        goal += r.trim * (1.0 - scurve(t - 13.20, 0.40))
        turn = rotate(r.attitude * (1.0 - scurve(t - 13.20, 0.40)))
        closure = (0.73 + r.force) * (1.0 - scurve(t - release, 0.28))
    # The articulated thumb and index finger close asymmetrically.
    # Offset the wrist during the pinch and fade the bias on lift.
    pinch = scurve(t, 0.60) * (1.0 - scurve(t - 1.50, 0.85))
    goal += wp.vec3(0.001173, 0.002772, 0.0) * pinch
    state[e, tool] = r
    # Residual control changes only the drive targets. The pressure and
    # delivered volume are still read from the articulated tools.
    goal += 0.012 * wp.vec3(residual[e, 0], residual[e, 1], residual[e, 2])
    turn = rotate(0.09 * wp.vec3(residual[e, 3], residual[e, 4], residual[e, 5])) * turn
    if residual[e, 6] != 0.0:
        closure = wp.clamp(closure + residual[e, 6], 0.0, 1.0)
    drive(e, ctrl, h, goal, closure * enabled, turn, xyz(turn))


@wp.kernel(enable_backward=False)
def _load(
    model: CapillarySpec,
    left: wp.array(dtype=CapillaryState),
    right: wp.array(dtype=CapillaryState),
    first_moment: wp.array(dtype=F),
    ids: wp.array2d(dtype=int),
    q: wp.array2d(dtype=float),
    x: wp.array2d(dtype=wp.vec3),
    com: wp.array2d(dtype=wp.vec3),
    rotation: wp.array2d(dtype=wp.mat33),
    applied: wp.array2d(dtype=float),
    wrench: wp.array2d(dtype=wp.spatial_vector),
    feedback: wp.array2d(dtype=wp.vec3),
):
    e, i = wp.tid()
    j, pad, dof = ids[i, 0], ids[i, 1], ids[i, 2]
    s = left[e]
    if i == 1:
        s = right[e]
    # The gas amount and liquid column advance every 4 ms. Re-evaluate
    # p(V) at each 1 ms contact step, using the two measured slides.
    stroke = q[e, pad] + q[e, pad + 1]
    amount = F(wp.clamp(stroke / STROKE, 0.0, 1.0))
    swept = model.bulb * model.compression_max
    volume = model.capacity + model.bulb - amount * swept - s.liquid
    gauge = s.mol * model.gas_rt / volume - model.ambient
    # Virtual work at each inward-positive cheek is (p - p_atm) dV/dx.
    load = float(0.0)
    if stroke >= 0.0 and stroke <= STROKE:
        load = -float(gauge * swept / F(STROKE))
    applied[e, dof] = load
    applied[e, dof + 1] = load

    # The column's first volume moment about the tip gives its gravity
    # torque even when the glass is tilted. Pendant mass acts at the tip.
    axis = rotation[e, j] * wp.vec3(0.0, 0.0, 1.0)
    tip = x[e, j] - 0.127 * axis
    k = wp.clamp(wp.lower_bound(model.volumes, s.liquid), 1, model.volumes.shape[0] - 1)
    v0, v1 = model.volumes[k - 1], model.volumes[k]
    moment = wp.lerp(first_moment[k - 1], first_moment[k], (s.liquid - v0) / (v1 - v0))
    weight = float(model.gravity_density * (s.liquid + s.pendant))
    force = wp.vec3(0.0, 0.0, -weight)
    torque = wp.cross(tip - com[e, j], force)
    torque += wp.cross(axis, wp.vec3(0.0, 0.0, -float(model.gravity_density * moment)))
    wrench[e, j] = wp.spatial_vector(force, torque)
    feedback[e, i] = wp.vec3(float(gauge), load, weight)


@wp.kernel(enable_backward=False)
def _sense(
    dt: F,
    clock: wp.array(dtype=F),
    ids: wp.array2d(dtype=int),
    q: wp.array2d(dtype=float),
    x: wp.array2d(dtype=wp.vec3),
    m: wp.array2d(dtype=wp.mat33),
    loads: wp.array2d(dtype=float),
    track: wp.array2d(dtype=Loop),
    profile: wp.array(dtype=wp.vec2),
    data: wp.array3d(dtype=float),
):
    e = wp.tid()
    clock[e] += dt
    for i in range(2):
        j = ids[i, 0]
        pad = ids[i, 1]
        axis = m[e, j] * wp.vec3(0.0, 0.0, 1.0)
        tip = x[e, j] - 0.127 * axis
        for u in range(3):
            data[e, i, u] = tip[u]
            data[e, i, 3 + u] = axis[u]
        data[e, i, 6] = wp.clamp((q[e, pad] + q[e, pad + 1]) / STROKE, 0.0, 1.0)
        r = track[e, i]
        if loads[e, 3 * i] > 0.0 and loads[e, 3 * i + 1] > 0.0:
            r.held += float(dt)
        # Stream the original clearance test at the tip and every profile
        # breakpoint. No trajectory-sized per-world allocation is needed.
        if tip[2] < 0.097 and tip[1] < -0.05:
            if r.entered == 0:
                r.gap = 1.0
                r.entered = 1
            if axis[2] <= 1.0e-6:
                r.gap = -1.0
            else:
                last = profile[0]
                radius = last[1]
                for k in range(profile.shape[0] + 1):
                    h = tip[2]
                    rad = radius
                    if k < profile.shape[0]:
                        point = profile[k]
                        h = point[0] + 0.002
                        rad = point[1]
                        if k > 0 and tip[2] >= last[0] + 0.002 and tip[2] <= h:
                            frac = (tip[2] - 0.002 - last[0]) / (point[0] - last[0])
                            radius = wp.lerp(last[1], point[1], frac)
                        last = point
                    offset = (h - tip[2]) / axis[2]
                    if offset >= 0.0 and offset <= 0.115:
                        p = tip + axis * offset
                        dist = wp.length(wp.vec2(p[0] - (0.32 + 0.22 * float(i)), p[1] + 0.12))
                        r.gap = wp.min(r.gap, rad - 0.0028 - dist)
        track[e, i] = r


@wp.kernel(enable_backward=False)
def _restore(mask: wp.array(dtype=bool), initial: wp.array2d(dtype=Any), out: wp.array2d(dtype=Any)):
    e, i = wp.tid()
    if mask[e]:
        out[e, i] = initial[0, i]


@wp.kernel(enable_backward=False)
def _reset_control(
    mask: wp.array(dtype=bool), clock: wp.array(dtype=F), invalid: wp.array(dtype=int),
    track: wp.array2d(dtype=Loop), sample: wp.array3d(dtype=float),
    feedback: wp.array2d(dtype=wp.vec3), loads: wp.array2d(dtype=float),
    stats: wp.array2d(dtype=float), actions: wp.array2d(dtype=float),
    override: wp.array(dtype=bool), parked: wp.array3d(dtype=float),
):
    e = wp.tid()
    if mask[e]:
        clock[e] = F(0.0)
        invalid[e] = 0
        override[e] = False
        for i in range(2):
            track[e, i] = Loop()
            feedback[e, i] = wp.vec3()
            for j in range(7):
                sample[e, i, j] = parked[0, i, j]
        for j in range(7):
            actions[e, j] = 0.0
        for j in range(6):
            loads[e, j] = 0.0
        for j in range(3):
            stats[e, j] = 0.0


@wp.kernel(enable_backward=False)
def _clear_residual(mask: wp.array(dtype=bool), residual: wp.array2d(dtype=float)):
    e = wp.tid()
    if mask[e]:
        for j in range(7):
            residual[e, j] = 0.0


class Transfer(HandSequence):
    integrated_loads = True

    def __init__(self, world, cfg, flows, fluid):
        labels = []
        ids = []
        for i in range(2):
            labels += hand_contacts(world.hand, {f"grip_{i}_{k}" for k in range(2)})
            ids.append(
                [
                    world.model.body(f"dropper_{i}").id,
                    world.model.joint(f"bulb_{i}_0").qposadr[0],
                    world.model.joint(f"bulb_{i}_0").dofadr[0],
                ]
            )
        super().__init__(world, cfg, labels, stages=1, contacts=128, rows=512)
        self.p = hand_binding(world.hand, self.device)
        self.ids = wp.array(ids, dtype=int, device=self.device)
        self.enabled = float(cfg.get("tool_enable", 1.0))
        if not 0.0 <= self.enabled <= 1.0:
            raise ValueError("tool_enable must be in [0, 1]")
        self.flows = flows
        with wp.ScopedDevice(self.device):
            self.track = wp.zeros((self.n, 2), dtype=Loop)
            self.sample = wp.zeros((self.n, 2, 7), dtype=float)
            self.reactions = wp.zeros((self.n, 2), dtype=wp.vec3)
            self.actions = wp.zeros((self.n, 7), dtype=float)
            self.override = wp.zeros(self.n, dtype=bool)
            self.residual = wp.zeros((self.n, 7), dtype=float)
            self.profile = wp.array(FLASK_PROFILE, dtype=wp.vec2)
            h, v = fluid.column_heights, fluid.column_volumes
            self.moment = wp.array(
                np.r_[0.0, np.cumsum(0.5 * (h[1:] + h[:-1]) * np.diff(v))], dtype=F
            )
            # Preserve just one row of each initial control input. Resetting
            # another bench must never forward-solve contacts on its peers.
            d = self.rigid.data
            self.feedback(dt=0.0)
            self.parked = wp.clone(self.sample[:1])
            self._initial = [
                (wp.clone(buf[:1]), buf)
                for buf in (
                    d.qpos, d.qvel, d.ctrl, d.xpos, d.xmat, d.xipos,
                    d.xaxis, d.xanchor, d.qfrc_bias, d.geom_xpos, d.geom_xmat,
                )
            ]

    def command(self):
        d = self.rigid.data
        a, b = self.flows
        wp.launch(
            _load, (self.n, 2),
            inputs=[a.spec, a.states, b.states, self.moment, self.ids, d.qpos,
                    d.xpos, d.xipos, d.xmat, d.qfrc_applied, d.xfrc_applied, self.reactions],
            device=self.device,
        )
        wp.launch(
            _hold, self.n,
            inputs=[self.p, self.stages.clock, self.track, self.ids, d.qpos,
                    d.xpos, d.xmat, d.ctrl, self.rigid.dt, self.enabled,
                    self.actions, self.override, self.residual, self.rigid.invalid],
            device=self.device,
        )

    def feedback(self, dt=None):
        d = self.rigid.data
        wp.launch(
            _sense, self.n,
            inputs=[self.stages.dt if dt is None else dt, self.stages.clock, self.ids,
                    d.qpos, d.xpos, d.xmat,
                    self.loads, self.track, self.profile, self.sample],
            device=self.device,
        )

    def reset(self):
        self.rigid.steps = 0
        self.reset_selected(wp.ones(self.n, dtype=bool, device=self.device))

    def reset_selected(self, mask):
        r = self.rigid
        backend = r.solver.import_mujoco()[1]
        backend.reset_data(r.model, r.data, reset=mask)
        for initial, current in self._initial:
            wp.launch(_restore, current.shape, inputs=[mask, initial, current], device=self.device)
        wp.launch(
            _reset_control, self.n,
            inputs=[mask, self.stages.clock, r.invalid, self.track, self.sample,
                    self.reactions, self.loads, self.arms[0][1], self.actions, self.override, self.parked],
            device=self.device,
        )
        wp.launch(_clear_residual, self.n, inputs=[mask, self.residual], device=self.device)
        self.results.clear()
        self.failures.clear()

    def read_visible(self):
        self.world.data.time = float(self.stages.clock[:1].numpy()[0])

    def validate(self):
        # The complete pass/fail mask also depends on both hydraulic states.
        # Pair.verify evaluates it for the whole batch at the end of a rollout.
        self.rigid.validate()
        flags = self.rigid.data.overflow.numpy()
        self.iteration_limits = int(np.count_nonzero(flags & self.rigid.iteration_flags))
        if not np.isfinite(self.track.numpy()["held"]).all():
            raise RuntimeError("non-finite grip time")


class Hardware(ContactSequence):
    def __init__(self, cfg, flows, fluid):
        sp = mujoco.MjSpec.from_string("""<mujoco>
        <compiler angle="radian" fusestatic="false"/>
        <option timestep=".001" cone="elliptic" integrator="implicitfast" iterations="55"/>
        <default><geom friction=".75 .002 .00007" solref=".003 1" solimp=".97 .995 .0002"/></default>
        <worldbody><geom name="bench" type="box" pos=".35 .07 -.023" size=".475 .43 .0225" rgba="0 0 0 0"/></worldbody>
        </mujoco>""")
        w = sp.worldbody
        ink = (0.068, 0.137, 0.16)
        gray = (0.51, 0.66, 0.7)
        for i, px in enumerate([0.32, 0.54]):
            col = [(0.061, 0.31, 0.322), (0.78, 0.31, 0.075)][i]

            def block(obj, key, xyz, size, color, mass=0.0, i=i, **kw):
                obj.add_geom(
                    name=f"{key}_{i}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=xyz,
                    size=size,
                    rgba=(*color, 1.0),
                    mass=mass,
                    **kw,
                )

            block(w, "plate", [px, 0.055, 0.004], [0.043, 0.051, 0.004], ink)
            block(w, "stem", [px, 0.080, 0.081], [0.011, 0.008, 0.074], gray)
            block(w, "support", [px, 0.071, 0.16], [0.036, 0.010, 0.005], ink)
            for side in (-1, 1):
                block(
                    w,
                    "rack" + str(side),
                    [px + 0.018 * side, 0.040, 0.16],
                    [0.011, 0.023, 0.005],
                    gray,
                )
            b = w.add_body(name=f"dropper_{i}", pos=[px, 0.042, 0.190])
            b.add_freejoint(name=f"free_{i}")
            b.add_geom(
                name=f"tube_{i}",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=[0, 0, -0.1242, 0, 0, -0.016],
                size=[0.0028, 0.0, 0.0],
                mass=0.0075,
                rgba=[0, 0, 0, 0],
            )
            b.add_geom(
                name=f"collar_{i}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.015, 0.002, 0.0],
                pos=[0, 0, -0.02298],
                mass=0.003,
                rgba=(*ink, 1.0),
            )
            block(b, "valve", [0, 0, -0.017], [0.006, 0.005, 0.005], col, 0.002)
            block(b, "core", [0, 0, 0], [0.008, 0.003, 0.016], col, 0.003)
            for k in range(2):
                sign = (-1) ** k
                pad = b.add_body(name=f"pad_{i}_{k}", pos=[0, sign * 0.009, 0])
                pad.add_joint(
                    name=f"bulb_{i}_{k}",
                    type=mujoco.mjtJoint.mjJNT_SLIDE,
                    axis=[0, -sign, 0],
                    stiffness=510.0,
                    damping=2.8,
                    limited=True,
                    range=[0.0, 0.0052],
                    armature=0.0025,
                    solref_limit=[0.003, 1.0],
                )
                pad.add_geom(
                    name=f"grip_{i}_{k}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.009, 0.0023, 0.013],
                    mass=0.002,
                    rgba=(*col, 1.0),
                    friction=[1.3, 0.005, 0.0002],
                    condim=4,
                    priority=1,
                )
        self.hand = PandaHand(
            sp,
            "right",
            [0.32, 0.042, 0.267],
            base=[-0.04, 0.41, 0.0],
            yaw=-31,
            adapter=-50,
            basis=Rotation.from_euler("x", 0, degrees=True).as_matrix(),
            opening=0.047,
            closing=-0.007,
        )
        self.torque_arms = (self.hand,)
        super().__init__(sp)
        self.hand.bind(self)
        self.gpu = Transfer(self, cfg, flows, fluid)
        self.step = self.gpu.step

    def measurements(self):
        return self.hand.arm_metrics()
