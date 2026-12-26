"""Offline elastic band removal with two FR3 / Sharpa hands."""

import xml.etree.ElementTree as et

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import ConvexHull

from litchisim.engine.backend import host_mjcf as mjcf
from demos.industrial.insole_trimming import geometry as g
from litchisim.engine.backend.custom.fibers import (
    FiberNetwork,
    FiberParameters,
    fiber_forces,
    validate_explicit_fiber_stability,
)

N = 28
R = 0.014
H = 0.013
BAND = 0.002
TIP = 0.138
TAIL = -0.053
STATION = 0.117
P = np.array([-0.097, 0.015, 0])
REST = 0.120
EA = 1.1
BEND = 5
MASS = 0.0014
END = 5.5


def section():
    t = 2 * np.pi * (np.arange(24) + 0.5) / 24
    v = np.c_[R * np.cos(t), H * np.sin(t)]
    v[:, 0] = np.clip(v[:, 0] * 1.085, -R, R)
    v[:, 1] = np.clip(v[:, 1] * 1.07, -H, H)
    hull = ConvexHull(v)
    return v[hull.vertices]


def ring():
    z = section()
    v = np.vstack([z + [s * R, 0] for s in [-1, 1]])
    q = ConvexHull(v)
    v = v[q.vertices]

    # Offset the band centreline from each outward face.
    def unit(x):
        return x / np.linalg.norm(x, axis=1)[:, None]

    n = unit(np.roll(v, -1, axis=0) - v)[:, [1, 0]] * [1, -1]
    v += unit(n + np.roll(n, 1, axis=0)) * (BAND + 0.00036)
    v = np.vstack([v, v[:1]])
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
    s = np.arange(N) * u[-1] / N
    return np.column_stack([np.interp(s, u, v[:, i]) for i in range(2)])


class Band:
    def __init__(self, origin, dt):
        self.origin = origin
        a = np.arange(N)
        length = REST / N
        self.net = FiberNetwork(
            np.c_[a, np.roll(a, -1)], np.full(N, length), np.full(N, EA / length)
        )
        self.mat = FiberParameters(fiber_damping_N_s_m=0.014)
        validate_explicit_fiber_stability(
            self.net, np.full(N, MASS / N / self.mat.area_density_kg_m2), dt, self.mat
        )

    def points(self, d):
        return self.origin + d.qpos[-3 * N :].reshape(N, 3)

    def forces(self, d):
        x = self.points(d)
        v = d.qvel[-3 * N :].reshape(N, 3)
        f = fiber_forces(x, v, self.net, self.mat)
        lap = np.roll(x, -1, axis=0) + np.roll(x, 1, axis=0) - 2 * x
        f -= BEND * (np.roll(lap, -1, axis=0) + np.roll(lap, 1, axis=0) - 2 * lap)
        d.qfrc_applied[-3 * N :] = f.ravel()


def create(dt, shift):
    root = g.pair(dt)
    root.find("option").set("jacobian", "sparse")
    world = root.find("worldbody")
    g.element(
        world,
        "geom",
        name="table",
        type="box",
        size=[0.87, 0.74, 0.03],
        pos=[0, 0, -0.03],
        priority=1,
        friction=[0.51, 0.001, 0.0001],
        solref=[0.0013, 1],
        solimp=[0.97, 0.998, 0.0005],
    )
    contour = section()
    for side, sign in [("yellow", -1), ("violet", 1)]:
        body = g.element(
            world, "body", name=side, pos=P + [0, sign * R, H + 2 * BAND + 0.0006]
        )
        g.element(body, "freejoint", name=side + "_free")
        parts = []
        for x, k in [(TAIL, 0.86), (TAIL + 0.003, 1), (TIP - 0.003, 1), (TIP, 0.86)]:
            parts.extend([[x, y * k, z * k] for y, z in contour])
        g.element(root.find("asset"), "mesh", name=side, vertex=parts)
        g.element(
            body,
            "geom",
            name=side,
            type="mesh",
            mesh=side,
            mass=0.032,
            friction=[0.44, 0.001, 0.0001],
            solref=[0.0016, 1],
            solimp=[0.96, 0.998, 0.0005],
        )
    # The two elastomer fingertips and the band form a contact pair with
    # a much shorter time scale than the links that move them.
    for geom in root.iter("geom"):
        if geom.get("name") in ("right_thumb_elastomer", "right_middle_elastomer"):
            geom.set("priority", "2")
            geom.set("solref", g.text([0.00045, 1]))
            geom.set("solimp", ".975 .999 .0003")
            geom.set("friction", g.text([1.0, 0.0006, 0.00005]))
    spec = mj.MjSpec.from_string(et.tostring(root, encoding="unicode"))
    initial = (
        P + np.c_[np.full(N, STATION + shift), ring()] + [0, 0, H + 2 * BAND + 0.0006]
    )
    for i, x in enumerate(initial):
        b = spec.worldbody.add_body(
            name="strand" + str(i),
            pos=x,
            mass=MASS / N,
            inertia=np.full(3, 0.4 * MASS / N * BAND**2),
            explicitinertial=True,
        )
        for axis in np.eye(3):
            b.add_joint(
                type=mj.mjtJoint.mjJNT_SLIDE, axis=axis, damping=0.0, armature=0.0
            )
    band = Band(initial, dt)
    spec.add_flex(
        name="elastic",
        dim=1,
        vertbody=["strand" + str(i) for i in range(N)],
        elem=band.net.edges.ravel(),
        selfcollide=1,
        contype=2,
        conaffinity=3,
        priority=1,
        radius=BAND,
        friction=[0.55, 0.0005, 0.00001],
        solref=[0.00045, 1],
        solimp=[0.975, 0.999, 0.0003, 0.5, 2],
    )
    m = spec.compile()
    if m.neq or m.nu or m.dof_armature[58:].any():
        raise RuntimeError(
            "Free markers and band require their own inertia and no drives"
        )
    return m, band


def right(a):
    pose = g.GRIP + a * (g.SHUT - g.GRIP)
    for i in [5, 13, 18]:
        pose[i : i + 4] = [0.685, 0, 1.16, 0.85]
    pose[6] = -0.16
    pose[14] = 0.12
    pose[19] = 0.135
    return pose


def path(side, control):
    lift = 0.133
    # x,y,z supplied at the centreline of the tool grasp, plus finger closure
    if not side:
        data = [
            [0, 0, 0, 0.084, 0],
            [0.46, 0, 0, 0.0143, 0],
            [0.55, 0, 0, 0.0143, 0],
            [0.83, 0, 0, 0.0143, 1],
            [0.95, 0, 0, 0.0143, 1],
            [1.6, 0, 0, lift, 1],
            [3.65, 0, 0, lift, 1],
            [4.42, 0, 0, 0.0155, 1],
            [4.53, 0, 0, 0.0155, 1],
            [4.84, 0, 0, 0.0155, 0],
            [5.36, 0, 0, 0.104, 0],
            [END, 0, 0, 0.104, 0],
        ]
    else:
        h = lift + 0.019
        y = 0.006
        x = STATION
        a = 1.91
        b = 2.76
        if control == "no-pinch":
            b = a
        data = [
            [0, x + 0.07, y, h + 0.052, a],
            [1.28, x + 0.04, y, h + 0.052, a],
            [1.66, x, y, h + 0.025, a],
            [1.92, x, y, h, a],
            [2.02, x, y, h, a],
            [2.27, x, y, h, b],
            [2.34, x, y, h, b],
            [2.62, x + 0.012, y, h + 0.024, b],
            [2.94, x + 0.05, y, h + 0.037, b],
            [3.34, x + 0.112, y, h + 0.033, b],
            [3.75, x + 0.152, y - 0.048, h - 0.024, b],
            [4.08, x + 0.16, y - 0.06, 0.064, b],
            [4.25, x + 0.16, y - 0.06, 0.064, a],
            [4.90, x + 0.175, y - 0.06, h + 0.03, a],
            [END, x + 0.175, y - 0.06, h + 0.03, a],
        ]
    a = np.array(data)
    return PchipInterpolator(a[:, 0], a[:, 1:])


def plan(m, side, control, dx=0.0):
    profile = path(side, control)
    ik = g.IK(m, side)
    x = None
    t = np.arange(0, END + 0.001, 0.05)
    q = []
    for j, (u, v, z, k) in zip(t, profile(t)):
        if side == 0 and control == "open-left":
            k = 0.0
        hand = (
            right(k)
            if side
            else (1 - k) * g.OPEN + k * (g.GRIP + (g.SHUT - g.GRIP) * 0.03)
        )
        if side and dx:
            u += dx * np.interp(j, [2.6, 3.35], [1.0, 0.0])
        try:
            x = ik.solve(P + [u, v, z], np.eye(3), x)
        except RuntimeError as e:
            raise ValueError(str(j) + " " + str(e))
        q.append(np.r_[x, hand])
    return CubicSpline(t, q, axis=0)


def measure(m, d, band):
    """Time, mean marker position, separation, loop mean x, relative top and length
    in millimetres. Then ten contact loads in N for the band, pens and hands.
    """
    centers = d.qpos[58:72].reshape(2, 7)[:, :3]
    mid = centers.mean(0)
    v = band.points(d)
    edge = np.linalg.norm(v - np.roll(v, 1, axis=0), axis=1)
    loads = np.zeros(10)
    for pair, ef in zip(d.contact.geom, d.contact.efc_address):
        if ef < 0:
            continue
        names = [m.geom(i).name if i >= 0 else "rubber" for i in pair]
        for j, first in enumerate(names):
            second = names[1 - j]
            if first == "rubber" and second != "rubber":
                k = (
                    0
                    if second.startswith("right_thumb")
                    else 1
                    if second.startswith("right_")
                    else 2
                    if second in ("violet", "yellow")
                    else 3
                    if second == "table"
                    else None
                )
                if k is not None:
                    loads[k] += d.efc_force[ef]
                else:
                    raise RuntimeError(f"Unexpected band contact with {second}")
            if first in ("yellow", "violet"):
                k = (
                    4
                    if second.startswith("left_thumb")
                    else 5
                    if second.startswith("left_")
                    else 6
                    if second == "table"
                    else 7
                    if second.startswith("right_")
                    else None
                )
                if k:
                    loads[k] += d.efc_force[ef]
            if first.startswith("left_") and second.startswith("right_"):
                loads[8] += d.efc_force[ef]
            if first.startswith("right_thumb") and second.startswith("right_"):
                loads[9] += d.efc_force[ef]
    return np.r_[
        d.time,
        (mid - P) * 1000,
        1000 * np.linalg.norm(centers[0] - centers[1]),
        (v[:, 0].mean() - P[0]) * 1000,
        (v[:, 2].max() - mid[2]) * 1000,
        1000 * edge.sum(),
        loads,
    ]


def aim(m, band, d, time, right, targets, control):
    # Observe the ring relative to the barrels only after pickup.
    # Simulator state feedback along the pen axis, with a 0.25 mm deadband.
    x = band.points(d)[:, 0].mean()
    offset = x - d.qpos[[58, 65]].mean() - STATION
    if abs(offset) < 0.00025:
        return 0.0
    updated = plan(m, 1, control, offset)
    # Blend the two joint-space paths with continuous velocity and acceleration.
    r = np.clip((time - 1.60) / 0.26, 0.0, 1.0)[:, None]
    w = r**3 * (10 - 15 * r + 6 * r * r)
    v = 30 * r * r * (1 - r) ** 2 / 0.26
    a = 60 * r * (1 - r) * (1 - 2 * r) / 0.26**2
    dx, dv, da = [updated(time, i)[:, :7] - right(time, i)[:, :7] for i in range(3)]
    targets[0][:, 29:36] += w * dx
    targets[1][:, 29:36] += w * dv + v * dx
    targets[2][:, 29:36] += w * da + 2 * v * dv + a * dx
    return float(offset)


def simulate(hz=5000, shift=0.0, control="default"):
    dt = 1 / hz
    m, band = create(dt, shift)
    d = mj.MjData(m)
    t = np.arange(0, END, dt)
    left, right = plan(m, 0, control), plan(m, 1, control)
    qs, vs, acc = [np.hstack([left(t, i), right(t, i)]) for i in range(3)]
    d.qpos[:58] = qs[0]
    mjcf.kinematics(m, d)
    arm = np.r_[0:7, 29:36]
    finger = np.r_[7:29, 36:58]
    armmax = np.tile([87] * 4 + [12] * 3, 2)
    fg = np.tile([42, 44, 28, 17, 16] + [20, 14, 10, 8] * 3 + [9, 20, 14, 10, 8], 2)
    kd = 1.5 * np.sqrt(fg * m.dof_armature[finger])
    forces = np.empty(m.nv)
    qdd = np.zeros(m.nv)
    obs = []
    hist = []
    dep = 0.0
    correction = 0.0
    for i, a in enumerate(t):
        if i == round(1.60 * hz) and control != "fixed-aim":
            correction = aim(
                m, band, d, t[i:], right, (qs[i:], vs[i:], acc[i:]), control
            )
        err = qs[i] - d.qpos[:58]
        ed = vs[i] - d.qvel[:58]
        qdd[arm] = acc[i, arm] + 6400 * err[arm] + 145 * ed[arm]
        mj.mj_mulM(m, d, forces, qdd)
        d.qfrc_applied[arm] = np.clip(
            forces[arm] + d.qfrc_bias[arm] + d.qvel[arm], -armmax, armmax
        )
        d.qfrc_applied[finger] = np.clip(
            fg * err[finger] + kd * ed[finger] + d.qfrc_bias[finger], -1.2, 1.2
        )
        band.forces(d)
        mjcf.advance(m, d)
        dep = max(dep, -d.contact.dist.min(initial=0))
        if i % round(0.01 / dt) == 0:
            row = measure(m, d, band)
            obs.append(row)
            hist.append(d.qpos.copy())
        if np.any(d.warning.number):
            raise RuntimeError("solver warning")
    return {
        "contacts": np.array(obs),
        "qpos": np.array(hist),
        "depth": dep,
        "origin": band.origin,
        "hz": hz,
        "shift": shift,
        "control": control,
        "correction": correction,
    }
