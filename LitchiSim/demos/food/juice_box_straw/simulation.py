"""Unfold the straw, rupture the seal and squeeze the carton."""

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from demos._bimanual.rig import A, Run, add, move, pi, point, s, setup
from litchisim.engine.backend.custom.fracture_shell import cohesive_damage
from litchisim.engine.backend.custom.hydraulics import tube_resistance

hz = 2000


class Flow:
    def __init__(self, annulus):
        self.A = pi * 0.00253**2
        self.slit = annulus
        self.res = tube_resistance(0.0032, 0.235, 0.00253)
        self.vol = self.out = self.leak = self.vel = self.pressure = self.residual = 0.0

    def step(self, dt, compress, depth, axis, endh, ruptured):
        # Volume relative to brim. Foil slit vents the small air pocket before wetting.
        wet = max(0.0, depth)
        displaced = pi * 0.003**2 * wet / max(0.45, axis[2])
        extra = compress + displaced - self.vol - self.out - self.leak - 6.8e-6
        deficit = min(0.0, extra)
        # Positive excess expands the side folds. 1.6 mL / kPa.
        self.pressure = max(0.0, extra) / 1.6e-9
        if not ruptured:
            return 0.0, 0.0
        head = deficit / (0.064 * 0.034)
        length = 0.235
        rise = self.vol / self.A
        z = min(rise, 0.177) * axis[2] + min(1.0, max(0.0, (rise - 0.177) / 0.058)) * (
            endh - top + depth - 0.177 * axis[2]
        )
        driving = self.pressure + 1000 * 9.81 * (head + depth - z)
        # Tube friction plus entrance, bend and exit losses, with liquid inertia.
        a = (
            driving
            - self.res * self.A * self.vel * max(0.08, rise / length)
            - 0.5 * 1000 * 2.4 * self.vel * abs(self.vel)
        ) / (1000 * max(0.03, rise))
        self.vel += dt * a
        if rise < 1.0e-8 and self.vel < 0:
            self.vel = 0.0
        now = max(0.0, self.vol + self.vel * dt * self.A)
        flow = max(0.0, now - self.A * length)
        self.out += flow
        self.vol = min(now, self.A * length)
        film = (
            dt * self.slit * 0.61 * np.sqrt(2.0 * max(0, self.pressure - 46.0) / 1000)
        )
        self.leak += film
        return flow, film


top = 0.118
phi = 2.405
H = 315
gr = 233


def scene():
    r, w = setup(hz)
    b = add(w, "body", name="carton", pos=[0, 0, 0])
    add(b, "freejoint")
    add(
        b,
        "inertial",
        pos=[0, 0, 0.055],
        mass=0.26,
        diaginertia=[0.00038, 0.00038, 0.00016],
    )
    for i in [-1, 1]:
        add(
            b,
            "geom",
            type="box",
            pos=[i * 0.020, 0, top - 0.0015],
            size=[0.014, 0.019, 0.0015],
            name="boardX" + str(i),
        )
        add(
            b,
            "geom",
            type="box",
            pos=[0, i * 0.0125, top - 0.0015],
            size=[0.006, 0.0065, 0.0015],
            name="boardY" + str(i),
        )
        add(
            b,
            "geom",
            type="box",
            pos=[i * 0.033, 0, 0.058],
            size=[0.001, 0.019, 0.058],
            name="wallX" + str(i),
        )
        wall = add(b, "body", name="panel" + str(i), pos=[0, i * 0.018, 0.058])
        add(
            wall,
            "joint",
            name="fold" + str(i),
            type="slide",
            axis=[0, -i, 0],
            range=[0.0, 0.009],
            stiffness=460.0,
            damping=2.4,
        )
        add(
            wall,
            "geom",
            type="box",
            size=[0.0315, 0.001, 0.051],
            mass=0.008,
            name="wallY" + str(i),
        )
    add(
        b,
        "geom",
        type="box",
        pos=[0, 0, 0.002],
        size=[0.032, 0.017, 0.002],
        name="base",
    )
    b = add(w, "body", name="shaft", pos=[0, 0, gr * 0.001])
    add(b, "freejoint")
    add(
        b,
        "geom",
        type="capsule",
        fromto=[0, 0, -0.092, 0, 0, 0.082],
        size=[0.003],
        mass=0.0031,
        name="tube",
    )
    b = add(b, "body", name="bend", pos=[0, 0, 0.082])
    add(
        b,
        "joint",
        name="bellows",
        axis=[0, -1, 0],
        type="hinge",
        damping=0.00016,
        armature=0.0000005,
        range=[0, 2.85],
    )
    add(
        b,
        "geom",
        type="capsule",
        fromto=[0, 0, 0, 0, 0, 0.058],
        size=[0.003],
        mass=0.00095,
        name="mouth",
    )
    return r


def path(t, press):
    angle = 1.376 * s(t, 0.32, 1.95)
    release = s(t, 2.0, 2.42)
    out = s(t, 2.45, 3.38)
    p = (
        A([-47 * np.sin(phi - angle), 0, H + 47 * np.cos(phi - angle)])
        + A([-106.0, -12, -93]) * out
    )
    l = move(0, p, 6.0 - 1.35 * s(t, 0, 0.18) + 19 * release, 1.03 + angle, 0, 0)
    rr = move(
        1,
        [
            2.8 * s(t, 2.32, 3.2),
            -3.4 * s(t, 2.32, 3.2),
            gr - 19 * s(t, 2.62, 3.65) - 43 * s(t, 3.67, 5.5),
        ],
        6.0 - 1.84 * s(t, 0, 0.18),
        1.12,
    )
    if t > 3.5:
        a = s(t, 3.5, 5.5)
        b = s(t, 5.54, 6.77)
        c = s(t, 6.78, 7.58)
        squeeze = s(t, 7.54, 8.42) - s(t, 9.17, 10.22)
        p = p + a * (A([-111.0, 0, 60]) - p) + b * A([93.0, 0, 0.0])
        p[1] += (-1.0) * c + (-1.0 if press else 0.0) * squeeze
        orig = l
        l = move(
            0,
            p,
            (6.0 - 1.35 + 19.0) * (1 - a)
            + a * 52.0
            - 13.75 * c
            - (17.0 if press else 0.0) * squeeze,
            (1.03 + angle) * (1 - a) + 1.0 * a,
            0,
            0,
            opens=52,
        )
        l = l[0], l[1], orig[2] * (1 - a) + l[2] * a
    return l, rr


def run(test, folder):
    o = Run(
        scene(),
        lambda t: path(t, test != "nosqueeze"),
        6.4 if test == "tough" else 10.8,
    )
    m = o.m
    d = o.d
    d.qpos[-1] = phi
    mjcf.kinematics(m, d)
    rest = phi
    damage = 0.0
    peak = 0.0
    rupt = None
    touch = None
    stop = None
    ft = []
    idb = m.body("shaft").id
    idc = m.body("carton").id
    flow = Flow((1.15 if test != "widegap" else 11.5) * 1e-6)
    history = []
    Ap = 0.00255
    for k in range(o.n + 1):
        t = k / hz
        d.qfrc_applied[:] = 0.0
        # Rate-independent plastic hinge in the ribbed section; no prescribed hinge motion.
        a = d.qpos[-1]
        rest += np.sign(a - rest) * max(0, abs(a - rest) - 0.128)
        d.qfrc_applied[-1] = -0.0048 * (a - rest)
        tip = point(d, "shaft", [0, 0, -0.095])
        B = d.xmat[idc].reshape(3, 3)
        loc = B.T @ (tip - d.xpos[idc])
        penetration = top - loc[2]
        rad = np.linalg.norm(loc[:2])
        f = 0
        # Relative velocity and shell intersection including shank tilt.
        axis = B.T @ d.xmat[idb].reshape(3, 3)[:, 2]
        through = loc[:2] + axis[:2] * penetration / max(0.1, axis[2])
        contactpoint = tip
        if penetration > 0 and (
            (rad < 0.006 and damage < 1.0)
            or (damage >= 1.0 and np.max(abs(through)) < 0.006)
        ):
            if touch is None:
                touch = t
            if damage < 1.0:
                strength = 3.6 if test == "tough" else 1
                damage = max(
                    damage,
                    float(
                        cohesive_damage(
                            penetration, 0.00135 * strength, 0.00265 * strength
                        )
                    ),
                )
                f = 580 * penetration * (1.0 - damage)
                if damage >= 1:
                    rupt = t
            else:
                # Small sliding drag from broken laminate rubbing on the shank.
                contactpoint = d.xpos[idc] + B @ np.r_[through, top]

                def at(idx, position):
                    twist = np.zeros(6)
                    mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, idx, twist, 0)
                    return twist[3:] + np.cross(twist[:3], position - d.xipos[idx])

                speed = (at(idb, contactpoint) - at(idc, contactpoint)) @ B[:, 2]
                f = -0.022 * np.tanh(speed / 0.009) - 0.057 * speed
                wet = max(0.0, penetration - 0.019)
                if wet > 0:
                    # Integrated broadside fluid drag at the wetted segment midpoint.
                    application = tip + 0.5 * wet * d.xmat[idb].reshape(3, 3)[:, 2]
                    v = at(idb, application) - at(idc, application)
                    shaft = d.xmat[idb].reshape(3, 3)[:, 2]
                    across = v - shaft * (v @ shaft)
                    drag = (
                        -0.5
                        * 1000
                        * 1.2
                        * 0.006
                        * wet
                        * np.linalg.norm(across)
                        * across
                    )
                    for sign, i in [(1, idb), (-1, idc)]:
                        mj.mj_applyFT(
                            m,
                            d,
                            sign * drag,
                            np.zeros(3),
                            application,
                            i,
                            d.qfrc_applied,
                        )
            for sign, i in [(1, idb), (-1, idc)]:
                mj.mj_applyFT(
                    m,
                    d,
                    B[:, 2] * (sign * f),
                    np.zeros(3),
                    contactpoint,
                    i,
                    d.qfrc_applied,
                )
        peak = max(peak, f)
        if f > 1.14 and stop is None:
            stop = t
            o.u[k:] = o.spl(t)
        ft.append([t, penetration, f, damage, rad])
        # Communicate pore pressure to both squeeze panels.
        outlet = point(d, "bend", [0, 0, 0.058])
        direction = d.body("bend").xmat.reshape(3, 3)[:, 2].copy()
        sides = d.qpos[65:67]
        compress = Ap * sides.sum()
        ejected, drip = flow.step(
            1 / hz,
            compress,
            penetration,
            axis,
            (B.T @ (outlet - d.xpos[idc]))[2],
            damage >= 1.0,
        )
        d.qfrc_applied[64:66] = -Ap * flow.pressure
        history.append(
            [
                t,
                flow.pressure,
                flow.vel,
                ejected,
                drip,
                *outlet,
                *direction,
                compress,
                flow.vol,
                flow.out,
                flow.leak,
            ]
        )
        if ejected > 0:
            mj.mj_applyFT(
                m,
                d,
                -flow.vel * direction * (1000 * hz * ejected),
                np.zeros(3),
                outlet,
                m.body("bend").id,
                d.qfrc_applied,
            )
        o.step(k)
        if k % (hz // 25) == 0:
            o.log(
                tip=tip,
                angle=a,
                damage=damage,
                force=f,
                depth=penetration,
                radius=rad,
                spout=outlet,
                jetaxis=direction,
                squeeze=compress * 1.0e6,
                pressure=flow.pressure,
                volume=flow.vol * 1.0e6,
                juice=flow.out * 1.0e6,
                drip=flow.leak * 1.0e6,
            )
    np.save(folder / (test + "-force"), ft)
    np.save(folder / (test + "-flow"), history)
    o.save(
        folder,
        test,
        {
            "juice_ml": flow.out * 1.0e6,
            "spill_ml": flow.leak * 1.0e6,
            "peak_Pa": float(max(v[1] for v in history)),
            "area_mm2": flow.slit * 1.0e6,
            "stop_s": stop,
            "angle_deg": np.degrees(a),
            "touch_s": touch,
            "tear_s": rupt,
            "peak_N": peak,
            "depth_mm": penetration * 1e3,
            "tip_miss_mm": rad * 1e3,
        },
    )

    from .jet import integrate

    integrate(test, folder)
