"""One torque-controlled Panda collects two spring-loaded pipettes in succession."""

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


@wp.struct
class Loop:
    trim: wp.vec3
    attitude: wp.vec3
    force: float
    held: float


@wp.kernel(enable_backward=False)
def _hold(
    h: Hand,
    t0: wp.array(dtype=wp.float64),
    state: wp.array2d(dtype=Loop),
    ids: wp.array2d(dtype=int),
    q: wp.array2d(dtype=float),
    x: wp.array2d(dtype=wp.vec3),
    m: wp.array2d(dtype=wp.mat33),
    loads: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
    dt: float,
    enabled: float,
):
    e = wp.tid()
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
    goal += (rest - high) * scurve(t - 12.35, 0.48)
    goal += (high - rest) * scurve(t - 13.15, 0.50)
    if tool == 0:
        goal += wp.vec3(0.22 * scurve(t - 13.70, 1.30), 0.0, 0.0)
    opening = wp.clamp((q[e, pad] + q[e, pad + 1]) / 0.0105, 0.0, 1.0)
    # Elastic finger pads compress the bulb. Their measured displacement
    # closes the loop while the tool is immersed or dispensing.
    target = 0.55 - 0.38 * scurve(t - 4.51, 1.49)
    target += 0.46 * scurve(t - 8.93, 1.35) - 0.24 * scurve(t - 10.33, 0.6)
    closure = 0.73 * scurve(t - 0.66, 0.54)
    turn = wp.identity(n=3, dtype=float)
    if t > 1.17 and t < 12.85:
        axis = m[e, j] * wp.vec3(0.0, 0.0, 1.0)
        err = wp.cross(axis, wp.vec3(0.0, 0.0, 1.0))
        r.attitude = clamp3(r.attitude + err * dt * 9.0, 0.44)
        turn = rotate(r.attitude + 0.58 * err)
        comp = target - opening
        r.force = wp.clamp(r.force + dt * comp * 5.0, -0.48, 0.235)
        closure = wp.clamp(closure + r.force + 0.08 * comp, 0.22, 0.99)
        correction = goal - x[e, j]
        if t > 2.70 and t < 10.75:
            correction -= 0.084 * (wp.vec3(0.0, 0.0, 1.0) - axis)
        r.trim = clamp3(r.trim + clamp3(correction, 0.002) * dt * 16.0, 0.019)
        goal += r.trim
    if t >= 12.85:
        goal += r.trim * (1.0 - scurve(t - 13.15, 0.40))
        turn = rotate(r.attitude * (1.0 - scurve(t - 13.15, 0.40)))
        closure = (0.73 + r.force) * (1.0 - scurve(t - 12.85, 0.28))
    if loads[e, 3 * tool] > 0.0 and loads[e, 3 * tool + 1] > 0.0:
        r.held += dt
    state[e, tool] = r
    drive(e, ctrl, h, goal, closure * enabled, turn, xyz(turn))


@wp.kernel
def _sense(
    dt: wp.float64,
    clock: wp.array(dtype=wp.float64),
    ids: wp.array2d(dtype=int),
    q: wp.array2d(dtype=float),
    x: wp.array2d(dtype=wp.vec3),
    m: wp.array2d(dtype=wp.mat33),
    data: wp.array3d(dtype=float),
):
    e = wp.tid()
    clock[e] += dt
    k = int(clock[e] / dt + wp.float64(0.5))
    for i in range(2):
        j = ids[i, 0]
        pad = ids[i, 1]
        axis = m[e, j] * wp.vec3(0.0, 0.0, 1.0)
        tip = x[e, j] - 0.127 * axis
        for u in range(3):
            data[k, i, u] = tip[u]
            data[k, i, 3 + u] = axis[u]
        data[k, i, 6] = wp.clamp((q[e, pad] + q[e, pad + 1]) / 0.0105, 0.0, 1.0)


class Transfer(HandSequence):
    integrated_loads = True

    def __init__(self, world, cfg):
        labels = []
        ids = []
        for i in range(2):
            labels += hand_contacts(world.hand, {f"grip_{i}_{k}" for k in range(2)})
            ids.append(
                [
                    world.model.body(f"dropper_{i}").id,
                    world.model.joint(f"bulb_{i}_0").qposadr[0],
                ]
            )
        super().__init__(world, cfg, labels, stages=1, contacts=128, rows=512)
        self.p = hand_binding(world.hand, self.device)
        self.ids = wp.array(ids, dtype=int, device=self.device)
        self.track = wp.zeros((1, 2), dtype=Loop, device=self.device)
        self.enabled = float(cfg.get("tool_enable", 1.0))
        self.record = wp.zeros(
            (int(np.ceil(30.0 / self.rigid.dt)) + 1, 2, 7),
            dtype=float,
            device=self.device,
        )

    def command(self):
        d = self.rigid.data
        wp.launch(
            _hold,
            1,
            inputs=[
                self.p,
                self.stages.clock,
                self.track,
                self.ids,
                d.qpos,
                d.xpos,
                d.xmat,
                self.loads,
                d.ctrl,
                self.rigid.dt,
                self.enabled,
            ],
            device=self.device,
        )

    def feedback(self):
        d = self.rigid.data
        wp.launch(
            _sense,
            1,
            inputs=[
                self.stages.dt,
                self.stages.clock,
                self.ids,
                d.qpos,
                d.xpos,
                d.xmat,
                self.record,
            ],
            device=self.device,
        )

    def reset_task(self):
        self.track.zero_()
        self.record.zero_()

    def read_visible(self):
        pass

    def reports(self):
        return [{"success": bool(np.min(self.track.numpy()["held"]) > 8.0)}]


class Hardware(ContactSequence):
    def __init__(self, cfg):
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
        self.gpu = Transfer(self, cfg)
        self.step = self.gpu.step

    def measurements(self):
        return self.hand.arm_metrics()
