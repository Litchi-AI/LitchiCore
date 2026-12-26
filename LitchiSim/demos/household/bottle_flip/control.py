"""Arm and hand motor targets for a cap pinch and an underhand swing."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R

from litchisim.engine.robot import sharpa_wave

RINGS = [(0.006, 0.028, 0.006, 10), (0.155, 0.020, 0.011, 10), (0.167, 0.014, 0.009, 8)]


def vec(x):
    return " ".join(f"{float(y):.10g}" for y in x)


def create(*, hz, grip, base, mass=0.096, com=0.081, inertia=0.000389):
    xml = ET.fromstring(
        '<mujoco><compiler angle="radian"/><asset/><worldbody/><contact/><actuator/></mujoco>'
    )
    world, _, _, speeds = sharpa_wave.workcell(xml, [(0.0, 0.53, -np.pi / 2)])
    ET.SubElement(
        xml,
        "option",
        timestep=str(1 / hz),
        integrator="implicitfast",
        cone="elliptic",
        impratio="20",
        iterations="45",
        tolerance="1e-10",
    )
    reach, offset = base
    world[0].set("pos", vec([-reach, offset, 0.0]))
    world[0].set("quat", "1 0 0 0")

    def box(n, at, dims, rough):
        ET.SubElement(
            world,
            "geom",
            name=n,
            type="box",
            pos=vec(at),
            size=vec(dims),
            contype="4",
            conaffinity="3",
            friction=vec([rough, 0.003, 0.0001]),
            priority="1",
            solref=".0035 1",
            solimp=".92 .99 .001",
        )

    box("desk", [0.0, 0, -0.027], [1.22, 0.86, 0.027], grip)
    desk = world.find("geom[@name='desk']")
    desk.set("solref", ".003 1.35")
    desk.set("condim", "6")
    desk.set("friction", vec([grip, 0.003, 0.0011]))
    obj = ET.SubElement(world, "body", name="bottle", pos=vec([0, 0, 0.00005]))
    ET.SubElement(obj, "freejoint", name="free")
    ET.SubElement(
        obj,
        "inertial",
        pos=vec([0, 0, com]),
        mass=str(mass),
        diaginertia=vec([inertia, inertia, mass * 0.00086]),
    )
    for i, (z, rad, r, num) in enumerate(RINGS):
        for j in range(num):
            a = j * 2.0 * np.pi / num
            ET.SubElement(
                obj,
                "geom",
                name=f"wall{i}_{j}",
                type="sphere",
                size=str(r),
                pos=vec([rad * np.cos(a), rad * np.sin(a), z]),
                contype="2",
                conaffinity="5",
                friction=".65 .002 .0001",
                solref=".0035 1",
                solimp=".92 .99 .001",
            )
    ET.SubElement(
        obj,
        "geom",
        name="core",
        type="cylinder",
        size=".034 .072",
        pos="0 0 .077",
        contype="2",
        conaffinity="5",
        friction=".65 .002 .0001",
        solref=".0035 1",
    )
    ET.SubElement(
        obj,
        "geom",
        name="neck",
        type="cylinder",
        size=".01365 .009",
        pos="0 0 .177",
        contype="2",
        conaffinity="5",
        friction=".65 .002 .0001",
        solref=".0035 1",
    )
    ET.SubElement(
        obj,
        "geom",
        name="cap",
        type="cylinder",
        size=".0153 .010",
        pos="0 0 .196",
        contype="2",
        conaffinity="5",
        friction=".65 .002 .0001",
        solref=".0035 1",
    )
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode")), np.asarray(speeds)


def ry(a):
    return R.from_rotvec([0.0, a, 0.0]).as_matrix()


def rz(a):
    return R.from_rotvec([0.0, 0.0, a]).as_matrix()


PALM = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def ik(m, d, x, mat, q, steps=60):
    wrist = m.body("a0_panda_link8").id
    jac = np.empty((6, m.nv))
    for i in range(steps):
        d.qpos[:7] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        err = np.r_[x - d.xpos[wrist], R.from_matrix(mat @ d.xmat[wrist].reshape(3, 3).T).as_rotvec()]
        if abs(err).max() < 1.0e-7:
            break
        mj.mj_jacBody(m, d, jac[:3], jac[3:], wrist)
        j = jac[:, :7]
        dq = j.T @ np.linalg.solve(j @ j.T + np.eye(6) * 0.00016, err)
        q = q + dq / max(1, np.abs(dq).max() / 0.23)
        q = np.clip(q, m.jnt_range[:7, 0] + 0.008, m.jnt_range[:7, 1] - 0.008)
    return q, float(np.abs(err).max())


# Geometric fingertip pose at the opposite sides of the 30.6 mm cap.
WRIST = np.array([0.0593781, -0.02923745, -0.16067937])
SHAPE = ry(-0.82225)
PINCH = np.array([1.38203, -0.20657, 0.38789, 0.15873, 0.42778, 0.22769, 0.01856, 1.18171, 0.48627])
READY = np.array([1.39132, -0.31606, 0.37668, 0.13678, 0.43532, 0.03905, 0.01873, 1.17813, 0.50939])
# The remaining fingers stay out of the swing plane.
CURL = np.array([1.09, 0.04, 1.595, 1.15, 1.05, 0.02, 1.58, 1.08, 0.08, 1.04, 0.0, 1.58, 1.04])
# Jacobian-transpose map of nominal normal force to the pinch motor torques.
LOAD = np.array([-0.0022, 0.11705, 0.04443, 0.03358, 0.01352, 0.07460, 0.00059, 0.03567, 0.00945])


def ease(a):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(a, 0.0, 1.0))


def plan(
    m,
    speeds,
    *,
    speed3,
    yaw,
    lift,
    back,
    up,
    wind,
    dx,
    dy,
    push,
    cruise,
    brake,
    speed,
    side,
    jump,
    kick,
    lag,
    release,
    spread,
    pressure,
    roll,
    shake,
    extra,
    level=0.196,
    idle=False,
    no_grasp=False,
):
    dt = m.opt.timestep
    T = np.arange(0.0, 5.0, dt)
    yawmat = rz(yaw)
    seed = np.array([0.0, 0.1, 0.0, -1.92, 0.0, 2.0, np.pi / 2 - yaw])
    d = mj.MjData(m)
    start = 1.11 + wind

    def reach(q, pt, mat):
        result, error = ik(m, d, pt - mat @ WRIST, mat @ SHAPE @ PALM, q)
        if error > 0.0005:
            raise ValueError(("IK", error, pt))
        return result

    at = np.array([0.0, 0.0, level])
    g = reach(seed, at, yawmat)
    grid = np.linspace(0.0, 1.0, 25)
    hover = [g]
    for f in grid[1:]:
        hover.append(reach(hover[-1], at + [0.0, 0.0, 0.119 * f], yawmat))
    q = CubicSpline(grid, hover)(1.0 - ease((T - 0.04) / 0.345))
    pivot = 1.11
    # Serve all movements as motor setpoints. The free payload is never targeted.
    lift0 = 0.655
    tt = np.linspace(lift0, start, 54)
    p = ease((tt - lift0) / 0.44)
    u = ease((tt - pivot) / wind)
    pose = np.c_[dx * p - back * u, dy * p, level + (lift - level) * p + up * u]
    grip = [g]
    for pos in pose[1:]:
        grip.append(reach(grip[-1], pos, yawmat))
    q += CubicSpline(tt, grip, bc_type="clamped")(np.clip(T, lift0, start)) - g

    def ramp(t, scale):
        a = np.clip(t, 0.0, scale)
        return 0.5 / scale * a * a + np.maximum(0, t - scale)

    tm = T - start
    vmax = speeds[:7]
    v1 = vmax * np.r_[speed, 0.0, speed3, 0.0, side, extra, roll]
    v2 = vmax * np.r_[0.0, -jump, 0.0, shake, 0.0, 0.0, 0.0]
    q += (ramp(tm, push) - ramp(tm - push - cruise, brake))[:, None] * v1
    q += (ramp(tm - lag, kick) - ramp(tm - lag - kick - 0.012, 0.107))[:, None] * v2
    stage = ease((T - 0.398) / 0.176)
    off = ease((tm - release) / spread)
    act = stage * (1.0 - off)
    squeeze = pressure * ease((T - 0.534) / 0.078) * (1.0 - ease((tm - release) / 0.036))
    if idle or no_grasp:
        act[:] = 0.0
        squeeze[:] = 0.0
    if idle:
        q[:] = q[0]
    fingers = np.column_stack([READY + act[:, None] * (PINCH - READY), np.tile(CURL, (len(T), 1))])
    goal = np.column_stack([q, fingers])
    vel = np.gradient(goal, dt, axis=0)
    kp = np.r_[[5400, 5200, 4900, 4000, 1700, 1450, 820], np.full(22, 43.0)]
    kd = np.r_[[130, 155, 104, 95, 24, 24, 12], 1.96 * np.sqrt(kp[7:] * m.dof_armature[7:29])]
    return goal, vel, kp, kd, squeeze


class Servo:
    """Torque tracking with acceleration feedforward and physical motor saturation."""

    def __init__(self, m, speeds, settings):
        self.speeds = speeds
        self.goal, self.vel, self.kp, self.kd, self.squeeze = plan(m, speeds, **settings)
        self.acc = np.gradient(self.vel[:, :7], m.opt.timestep, axis=0)
        self.u = np.zeros(m.nv)
        self.tau = np.zeros(m.nv)
        self.bound = m.actuator_ctrlrange[:, 1]

    def apply(self, m, d, i):
        e = self.goal[i] - d.qpos[:29]
        w = self.vel[i] - d.qvel[:29]
        self.u[:7] = self.acc[i] + 1800.0 * e[:7] + 84.0 * w[:7]
        mj.mj_mulM(m, d, self.tau, self.u)
        val = d.qfrc_bias[:29] + self.kp * e + self.kd * w
        val[:7] = (
            d.qfrc_bias[:7]
            + self.tau[:7]
            + 0.24 * self.kp[:7] * e[:7]
            + 0.35 * self.kd[:7] * w[:7]
            + 2.0 * self.vel[i, :7]
        )
        val[7:16] += self.squeeze[i] * LOAD
        speed = self.speeds
        # Motor speed regulation operates through the same limited torques.
        u = d.qvel[:29] / speed
        ceiling = self.bound * np.clip((0.975 - u) * 9.0, -1.0, 1.0)
        floor = -self.bound * np.clip((0.975 + u) * 9.0, -1.0, 1.0)
        val = np.maximum(floor, np.minimum(ceiling, val))
        d.ctrl[:] = np.maximum(-self.bound, np.minimum(self.bound, val))
