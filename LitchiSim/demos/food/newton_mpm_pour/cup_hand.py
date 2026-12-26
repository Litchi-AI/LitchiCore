"""Torque-driven Panda and Wuji2 contact grasp of a free glass."""

from __future__ import annotations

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
    xyz,
)
from litchisim.engine.backend.mujoco_contacts import ContactSequence
from litchisim.engine.robot.panda_hand import PandaHand

RATE = 960


class Glass(ContactSequence):
    def __init__(self, cfg):
        o = cfg["motion"]["hand"]
        origin = np.array(cfg["motion"]["offset_zup"])
        sp = mujoco.MjSpec.from_string("""<mujoco>
        <compiler angle="radian" fusestatic="false"/>
        <option timestep=".001" cone="elliptic" integrator="implicitfast" iterations="55"/>
        <default><geom friction=".75 .002 .00007" solref=".003 1" solimp=".97 .995 .0002"/></default>
        <worldbody><geom name="bench" type="box" pos=".25 .07 -.023" size=".6 .59 .023" rgba="0 0 0 0"/></worldbody>
        </mujoco>""")
        sp.option.timestep = 1.0 / RATE
        w = sp.worldbody
        b = w.add_body(name="pour_glass", pos=origin)
        b.add_freejoint(name="glass_free")

        def jug(body, name, pos, mass):
            dims = cfg["cups"]["collision"]
            phi = np.arange(32) * np.pi / 16.0
            rings = []
            for z, r in (
                (0.0, dims["radius_bottom"]),
                (dims["height"], dims["radius_top"]),
            ):
                rings.append(
                    np.column_stack(
                        (np.cos(phi) * r, np.sin(phi) * r, np.full_like(phi, z))
                    )
                )
            sp.add_mesh(name=name, uservert=np.vstack(rings).ravel())
            body.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=name,
                pos=pos,
                mass=mass,
                rgba=[0, 0, 0, 0],
            )

        jug(b, "glass", [0, 0, 0], o.get("mass", 0.26))
        jug(w, "receiver", cfg["cups"]["dest"]["pos_zup"], 0.0)
        if "second" in cfg["cups"]:
            jug(w, "left", cfg["cups"]["second"], 0.0)
        if o.get("grasp", "handle") not in {"body", "handle"}:
            raise ValueError("motion.hand.grasp must be body or handle")
        self.bare = o.get("grasp") == "body"
        if self.bare:
            # The only source contact surface is the unmodified tapered glass.
            self.grip_parts = {"glass"}
            self.handle = np.array(o["center"])
            basis = Rotation.from_euler(
                "ZY", [o["azimuth"], o["roll"]], degrees=True
            ).as_matrix() @ np.array(
                [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
            )
            approach = Rotation.from_euler("Z", o["azimuth"], degrees=True).apply(
                [0.0, o["approach"], o["raise"]]
            )
            self.hand = PandaHand(
                sp,
                "left",
                origin + self.handle + approach,
                base=o["base"],
                yaw=o["yaw"],
                adapter=o["adapter"],
                basis=basis,
                opening=o["opening"],
                closing=o["closing"],
                wrap=True,
            )
            # Clearance for the shorter little finger at the narrow end of the glass.
            self.hand.open[16:] = o.get("little_open", [-0.29, -0.33, 0.05, 1.05])
            self.hand.closed[16:] = o.get("little_closed", [-0.135, -0.36, 0.22, 1.23])
        else:
            self._add_grip(sp, b, o, origin)
        self.torque_arms = (self.hand,)
        super().__init__(sp)
        self.hand.bind(self)
        self.id = self.model.body("pour_glass").id
        self.cfg = cfg

    def _add_grip(self, sp, b, o, origin):
        self.handle = np.array([0.0, o.get("reach", 0.09), o.get("height", 0.087)])
        y, z = self.handle[1:]
        g = 0.5 * o.get("width", 0.023)
        color = [0.075, 0.29, 0.33, 1.0]
        tilt = Rotation.from_euler("x", o.get("pitch", 0.0), degrees=True)

        def box(name, pos, sz, mass, shade):
            angle = tilt if name in ("grip", "heel") else Rotation.identity()
            if name == "heel":
                pos = self.handle + angle.apply(np.array(pos) - self.handle)
            b.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                quat=angle.as_quat(scalar_first=True),
                size=sz,
                rgba=shade,
                mass=mass,
                friction=[o.get("mu", 1.28), o.get("torsion", 0.012), 0.0004],
                condim=4,
                priority=1,
            )

        box("grip", self.handle, [0.049, g, 0.016], 0.018, color)
        box(
            "stem",
            [0.0, (y + 0.028) * 0.5, z - 0.039],
            [0.012, (y - 0.028) * 0.5, 0.005],
            0.007,
            [0.48, 0.54, 0.58, 1.0],
        )
        box(
            "root",
            [0.0, y, z - 0.026],
            [0.012, g * 0.60, 0.013],
            0.005,
            [0.42, 0.5, 0.52, 1.0],
        )
        box(
            "heel",
            [0.0, y, z + 0.0175],
            [0.05, g + 0.002, 0.002],
            0.004,
            [0.22, 0.48, 0.54, 1.0],
        )
        self.grip_parts = {"grip", "root", "stem", "heel"}
        point = origin + self.handle + [0.0, 0.0, 0.062]
        self.hand = PandaHand(
            sp,
            "right",
            point,
            base=o.get("base", [0.25, 0.46, 0.0]),
            yaw=o.get("yaw", -90.0),
            adapter=o.get("adapter", -90.0),
            basis=Rotation.from_euler(
                "x", o.get("pitch", 0.0), degrees=True
            ).as_matrix(),
            opening=o.get("opening", 0.063),
            closing=o.get("closing", -0.012),
            wrap=True,
        )

    def measurements(self):
        return self.hand.arm_metrics()


def schedule(cfg, nsteps):
    o = cfg["motion"]["hand"]
    cr = cfg["motion"]["cradle"]
    start, advance, hold, back, _ = cr["strokes"][-1]
    landing = start + advance + hold + back + 0.22
    regrip = landing
    if len(cr["strokes"]) > 1 and "shift" in o:
        landing += 1.65
    origin = np.array(cfg["motion"]["offset_zup"])
    t = np.arange(nsteps + 1) / RATE

    def ease(start, dt):
        u = np.clip((t - start) / dt, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    angle = np.zeros_like(t)
    for t0, a, b, c, deg in cr["strokes"]:
        angle += np.deg2rad(deg) * (ease(t0, a) - ease(t0 + a + b, c))
    lift = ease(1.06, 0.92) - ease(landing, 0.98)
    z = cr["grip_height"] + (cr["shaft_height"] - cr["grip_height"]) * lift
    approach = 1.0 - ease(0.03, 0.47) + ease(landing + 1.58, 0.56)
    bare = o.get("grasp") == "body"
    z += (o["raise"] if bare else 0.062) * approach
    grip = o.get("power", 0.87) * (ease(0.52, 0.43) - ease(landing + 1.07, 0.48))
    trim = ease(0.86, 0.17) - ease(landing + 1.59, 0.56)
    freeze = 1.0 - ease(landing + 0.87, 0.12)
    x = np.full_like(t, origin[0])
    y = np.full_like(t, origin[1])
    if bare:
        theta = np.deg2rad(o["azimuth"])
        x -= np.sin(theta) * o["approach"] * approach
        y += np.cos(theta) * o["approach"] * approach
        transit = ease(1.44, 0.75) - ease(landing - 0.92, 0.85)
        x += o["transfer"][0] * transit
        y += o["transfer"][1] * transit
    if len(cr["strokes"]) > 1 and "shift" in o:
        change = ease(5.7, 1.27) - ease(regrip, 1.30)
        x += o["shift"][0] * change
        y += o["shift"][1] * change
        z += o.get("extra", 0.018) * (
            ease(5.43, 0.48)
            - ease(6.73, 0.48)
            + ease(regrip - 0.30, 0.5)
            - ease(regrip + 1.12, 0.48)
        )
    return np.column_stack([x, y, z, angle, grip, trim, freeze]).astype("f")


@wp.kernel(enable_backward=False)
def _command(
    h: Hand,
    t: wp.array(dtype=wp.float64),
    p: wp.array2d(dtype=float),
    x: wp.array2d(dtype=wp.vec3),
    m: wp.array2d(dtype=wp.mat33),
    control: wp.array2d(dtype=float),
    err: wp.array(dtype=wp.vec3),
    b: int,
    handle: wp.vec3,
    axis: wp.vec3,
    dt: float,
    enable: float,
    speed: float,
):
    i = wp.tid()
    k = int(t[i] * wp.float64(RATE) + wp.float64(0.5))
    a = p[k, 3]
    goal = wp.vec3(p[k, 0], p[k, 1], p[k, 2])
    turn = wp.quat_to_matrix(wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), a))
    blend = p[k, 5] * enable
    gain = blend * p[k, 6]
    # Track the real cup pose through finite finger and arm efforts only.
    d = goal - (x[i, b] + m[i, b] * axis)
    u = wp.quat_from_matrix(turn * wp.transpose(m[i, b]))
    if u[3] < 0.0:
        u = -u
    e = wp.vec3(u[0], u[1], u[2]) * 2.0
    err[0] = clamp3(err[0] + clamp3(d, 0.012) * (gain * dt * speed), 0.030)
    err[1] = clamp3(err[1] + clamp3(e, 0.14) * (gain * dt * speed), 0.55)
    center = goal + blend * (err[0] + 0.25 * p[k, 6] * clamp3(d, 0.012))
    rot = rotate(blend * (err[1] + 0.3 * p[k, 6] * clamp3(e, 0.20))) * turn
    drive(i, control, h, center + rot * (handle - axis), p[k, 4], rot, xyz(rot))


@wp.kernel(enable_backward=False)
def _record(
    t: wp.array(dtype=wp.float64),
    dt: wp.float64,
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    loads: wp.array2d(dtype=float),
    data: wp.array2d(dtype=float),
):
    i = wp.tid()
    t[i] += dt
    k = int(t[i] * wp.float64(RATE) + wp.float64(0.5))
    for j in range(q.shape[1]):
        data[k, j] = q[i, j]
    for j in range(loads.shape[1]):
        data[k, q.shape[1] + j] = loads[i, j]
    for j in range(7):
        data[k, q.shape[1] + loads.shape[1] + j] = v[i, 6 + j]


class Carry(HandSequence):
    integrated_loads = True

    def __init__(self, w, nsteps):
        cfg = w.cfg
        o = cfg["motion"]["hand"]
        labels = hand_contacts(w.hand, w.grip_parts)
        labels += [
            [("glass", "bench")],
            [("glass", "receiver")]
            + ([("glass", "left")] if "second" in cfg["cups"] else []),
        ]
        labels += hand_contacts(
            w.hand,
            ({"receiver"} if w.bare else {"glass", "receiver"})
            | ({"left"} if "second" in cfg["cups"] else set()),
        )
        super().__init__(w, cfg, labels, stages=1, contacts=128, rows=640)
        self.h = hand_binding(w.hand, self.device)
        self.b = w.id
        self.axis = wp.vec3(0.0, 0.0, cfg["motion"]["cradle"]["grip_height"])
        self.handle = wp.vec3(*w.handle)
        self.goals = wp.array(schedule(cfg, nsteps), dtype=float, device=self.device)
        self.history = wp.zeros(
            (nsteps + 1, w.model.nq + len(labels) + 7), dtype=float, device=self.device
        )
        self.err = wp.zeros(2, dtype=wp.vec3, device=self.device)
        self.enable = o.get("feedback", 1.0)
        self.speed = o.get("speed", 8.0)

    def command(self):
        d = self.rigid.data
        wp.launch(
            _command,
            1,
            inputs=[
                self.h,
                self.stages.clock,
                self.goals,
                d.xpos,
                d.xmat,
                d.ctrl,
                self.err,
                self.b,
                self.handle,
                self.axis,
                self.rigid.dt,
                self.enable,
                self.speed,
            ],
            device=self.device,
        )

    def feedback(self):
        d = self.rigid.data
        wp.launch(
            _record,
            1,
            inputs=[
                self.stages.clock,
                self.stages.dt,
                d.qpos,
                d.qvel,
                self.loads,
                self.history,
            ],
            device=self.device,
        )

    def reset_task(self):
        self.history.zero_()
        self.err.zero_()

    def read_visible(self):
        pass

    def reports(self):
        return [{"success": bool(self.history.numpy()[:, 2].max() > 0.105)}]


def simulate(cfg, duration):
    w = Glass(cfg)
    n = round(RATE * duration)
    control = Carry(w, n)
    initial = w.data.qpos.copy()
    for _ in range(n):
        control.step()
    control.validate()
    control.observe()
    trace = control.history.numpy()
    trace[0, : w.model.nq] = initial
    return w, trace


class HandMotion:
    """Record a complete CUDA contact solve, then expose its measured cup poses to MPM."""

    def __init__(self, cfg):
        self.origin = np.array(cfg["motion"]["offset_zup"])
        self.rate = RATE
        self.duration = cfg["sim"]["duration"]
        from litchisim.engine.mujoco_fixture import fixture_setup

        self.world, self.trace = simulate(cfg, self.duration)
        self.fixture = fixture_setup(cfg, self.world)
        self.nq = self.world.model.nq
        self.loads = self.trace[:, self.nq : self.nq + 8]
        self.pose = self.trace[:, [0, 1, 2, 4, 5, 6, 3]].astype(float)
        self.report = self._report()
        print("Grasp", self.report, flush=True)
        if not self.report["success"]:
            raise RuntimeError("no stable opposing grasp during the free cup stroke")

    def _report(self):
        tr = self.trace
        force = self.loads
        hand = self.world.hand
        airborne = tr[:, 2] > 0.01
        held = (force[:, 0] > 0.001) & (force[:, 1] > 0.001)
        fraction = float(held[airborne].mean()) if airborne.any() else 0.0
        end = tr[-1]
        tilt = Rotation.from_quat(self.pose[:, 3:]).apply([0.0, 0.0, 1.0])
        angle = np.rad2deg(np.arctan2(tilt[:, 0], tilt[:, 2]))
        complete = self.duration >= (
            12.0 if "second" in self.world.cfg["cups"] else 8.0
        )
        supported = float(np.mean(force[-RATE // 4 :, 3]))
        free = bool(np.max(force[-RATE // 4 :, :3]) < 0.01)
        placed = bool(
            free
            and supported > 1.0
            and abs(end[2]) < 0.002
            and tilt[-1, 2] > 0.999
            and np.linalg.norm(end[:2] - self.origin[:2]) < 0.025
        )
        return {
            "rate_hz": RATE,
            "free_joint": True,
            "mass_kg": float(self.world.model.body_mass[self.world.id]),
            "airborne_s": float(airborne.sum() / RATE),
            "opposed_airborne_fraction": fraction,
            "peak_loads_n": force.max(axis=0).tolist(),
            "final_support_n": supported,
            "released": free,
            "placed_upright": placed,
            "terminates_after_return": complete,
            "max_tilt_deg": float(angle.max()),
            "peak_joint_torque_nm": hand.peak_torque,
            "peak_joint_velocity_rad_s": hand.peak_speed,
            "peak_wrist_error_m": hand.peak_error,
            "terminal_position_m": end[:3].tolist(),
            "success": bool(
                (not airborne.any() or fraction > 0.95)
                and force[:, 4].max() < 0.01
                and (not self.world.bare or force[:, 5:8].max() < 0.01)
                and (
                    not complete
                    or (placed and angle.max() > 65.0 and airborne.sum() > 4 * RATE)
                )
            ),
        }

    def register(self, frontend):
        from litchisim.engine.frontend import HeadlessFrontend

        if not isinstance(frontend, HeadlessFrontend):
            self.fixture.register(frontend)

    def snapshot(self, frontend, t):
        from litchisim.engine.frontend import HeadlessFrontend

        if not isinstance(frontend, HeadlessFrontend):
            k = min(max(round(t * self.rate), 0), len(self.trace) - 1)
            # This data object is the visualization mirror. The integrated
            # contact trajectory is complete and stays unchanged.
            self.world.data.qpos[:] = self.trace[k, : self.nq]
            self.fixture.snapshot(frontend, t)

    def pose_at(self, t):
        step = min(max(t * RATE, 0.0), len(self.pose) - 1)
        i = int(step)
        a = self.pose[i]
        b = self.pose[min(i + 1, len(self.pose) - 1)]
        u = step - i
        sign = -1 if np.dot(a[3:], b[3:]) < 0.0 else 1
        q = (1 - u) * a[3:] + u * sign * b[3:]
        return (1 - u) * a[:3] + u * b[:3], q / np.linalg.norm(q)

    def sample(self, t):
        pos, q = self.pose_at(t)
        x, y, z = pos - self.origin
        return [x, z, -y], [q[0], q[2], -q[1], q[3]]

    prescribed_sample = sample
