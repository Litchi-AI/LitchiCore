"""Rotate the held apple against the swivelling blade and resolve the strip."""

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from demos._bimanual.rig import (
    A,
    Run,
    X,
    Y,
    Z,
    add,
    cf,
    move,
    pi,
    quat,
    rx,
    ry,
    rz,
    s,
    setup,
)

hz = 1500
params = {"OFF": 0.58, "F0": 0.50, "DEP": 36.6, "DY": 0.0, "SPAN": 1.29}


def V(k, d=0.0):
    return float(params.get(k, d))


center = A([0.063, -0.016, 0.128])
rad = 0.04285
level = V("LEVEL", 205.0)


def origin():
    return A([V("OX", 0), V("OY", 0), level]) * 0.001


q0 = A(
    [
        1.2436,
        -0.3481,
        -0.0053,
        -0.3481,
        1.7443,
        0.5245,
        -0.0734,
        0.7388,
        0.4846,
        0.5299,
        0.0271,
        0.7272,
        0.4767,
        0.5899,
        0.0997,
        0.7708,
        0.499,
        0.0385,
        0.6755,
        -0.0107,
        0.8458,
        0.5258,
    ]
)
q1 = A(
    [
        1.2232,
        -0.3481,
        0.0741,
        -0.3481,
        1.7443,
        0.5647,
        -0.0638,
        0.7461,
        0.4817,
        0.5594,
        0.0232,
        0.7466,
        0.4828,
        0.6173,
        0.0772,
        0.7882,
        0.5017,
        0.0501,
        0.6984,
        -0.0351,
        0.8503,
        0.5192,
    ]
)


def arc(t):
    return s(t, 1.16, 4.36)


def hold(t):
    t0 = arc(t)
    a = V("AZ", 0.10) + V("AM", 1.34) * t0
    T = ry(-a) @ rz(V("YAW", 0.0)) @ rx(-pi / 2)
    strength = V("F0", 0.0) + V("F", 0.40) * s(t, 0.0, 0.13)
    q = q0 + strength * (q1 - q0)
    q[[6, 10, 14, 19]] = [-0.11, -0.03, 0.025, 0.09]
    return origin() - T @ center, T, q


arm = V("ARM", 88.0)
lift = V("LIFT", 13.0)
lead = V("LEAD", 0.15)
aa = V("AA", 0.17)
span = V("SPAN", 1.13)


def plan(t, gap):
    a = aa + span * arc(t)
    n = ry(a) @ Z
    p = origin() * 1000 + ry(-V("AM", 1.34) * arc(t)) @ A([-2.0, -5.96, -2.28])
    r = 58.0 - (58.0 - V("DEP", 38.5) - gap) * s(t, 0.39, 1.12) + 38 * s(t, 4.48, 5.18)
    return p + n * r + Y * V("DY", 1.0)


def scene(gap):
    r, w = setup(hz)
    b = add(
        w,
        "body",
        name="apple",
        pos=origin() + V("OFF", 0) * A([-0.002, -0.00596, -0.00228]),
    )
    add(b, "freejoint")
    add(
        b,
        "geom",
        name="rind",
        type="sphere",
        size=[rad],
        mass=0.175,
        friction=[0.72, 0.001, 0.0002],
        contype=0,
        conaffinity=1,
    )
    add(
        b,
        "geom",
        name="pulp",
        type="sphere",
        size=[0.04135],
        mass=0,
        contype=0,
        conaffinity=2,
    )
    p = plan(0, gap)
    b = add(w, "body", name="peeler", pos=p * 0.001)
    add(b, "freejoint")
    add(
        b,
        "geom",
        type="box",
        pos=[arm * 0.001, 0, lift * 0.001],
        size=[0.023, 0.009, 0.013],
        quat=quat(rx(lead)),
        mass=0.014,
        name="handle",
    )
    add(
        b,
        "geom",
        type="capsule",
        fromto=[0.011, 0, lift * 0.001, (arm - 20) * 0.001, 0, lift * 0.001],
        size=[0.002],
        mass=0.002,
        name="bar",
    )
    for i in [-1, 1]:
        add(
            b,
            "geom",
            type="capsule",
            name="fork" + str(i),
            fromto=[0.011, 0, lift * 0.001, 0.0006, i * 0.009, 0.0012],
            size=[0.00088],
            mass=0.0005,
            contype=2,
            conaffinity=1,
        )
    b = add(b, "body", name="blade", pos=[0, 0, 0])
    add(
        b,
        "joint",
        name="swivel",
        type="hinge",
        axis=[0, 1, 0],
        damping=0.000064,
        armature=9.0e-8,
        limited="false",
    )
    add(
        b,
        "geom",
        type="capsule",
        fromto=[0, -0.008, 0, 0, 0.008, 0],
        size=[0.00035],
        mass=0.0009,
        name="edge",
        friction=[0.085, 0.00001, 0.00001],
        priority="3",
        contype=2,
        conaffinity=1,
    )
    return r


def path(t, gap):
    p = plan(t, gap) + arm * X + lift * Z
    rr = move(1, p, 17.88 - 3.77 * s(t, 0, 0.24), V("TIL", 1.10), V("YAWR", 0.0), lead)
    P, R, q = rr
    c0 = p * 0.001
    M = rx(lead) @ rz(V("TW", 0.139) * s(t, 0, 0.30)) @ rx(-lead)
    return hold(t), (c0 + M @ (P - c0), M @ R, q)


def run(name, folder):
    gap = 10 if name == "shallow" else 0.0
    o = Run(scene(gap), lambda t: path(t, gap), 6.24)
    m = o.m
    d = o.d
    g = m.geom("edge").id
    idb = m.body("blade").id
    ida = m.body("apple").id
    d.qpos[-1] = aa
    mjcf.kinematics(m, d)
    rows = []
    fn = 0.0
    for k in range(o.n + 1):
        t = k / hz
        d.qfrc_applied[:] = 0.0
        pc = d.xpos[idb]
        delta = pc - d.xpos[ida]
        n = delta / np.linalg.norm(delta)
        dep = max(0.0, rad + 0.00035 - np.linalg.norm(delta))
        T0 = d.xmat[idb].reshape(3, 3)
        axis = T0 @ X
        tangent = np.cross(T0 @ Y, n)
        tangent /= max(0.01, np.linalg.norm(tangent))
        vel = (
            d.qvel[64:67]
            - d.qvel[58:61]
            - np.cross(d.xmat[ida].reshape(3, 3) @ d.qvel[61:64], delta)
        )
        drive = np.tanh((vel @ tangent) / 0.006)

        def react(x, F):
            for ind, sign in [(ida, -1), (idb, 1)]:
                mj.mj_applyFT(m, d, sign * F, np.zeros(3), x, ind, d.qfrc_applied)

        # Finite support in the skin. The two feelers passively align the cutting edge.
        load = 0.0
        if dep:
            load = dep * 35.0
            react(pc, n * load - 0.095 * min(1.0, dep / 0.00095) * drive * tangent)
        for side in [0.0046, -0.0046]:
            deep = rad + 0.00035 - np.linalg.norm(delta + axis * side)
            if deep > 0:
                f = deep * V("KEDGE", 125.0)
                react(pc + axis * side, n * f)
                load += f
        o.step(k)
        T = d.xmat[idb].reshape(3, 3)
        U = d.xmat[ida].reshape(3, 3)
        p = d.xpos[idb] - d.xpos[ida]
        r0 = np.linalg.norm(p)
        f = cf(m, d, g) + load
        fn = max(fn, f)
        rows.append(
            [t, *d.xpos[ida], *U.ravel(), *p, *(T @ Y), *(T @ X), r0, f, vel @ tangent]
        )
        if k % (hz // 25) == 0:
            a = d.body("left_hand_C_MC")
            o.log(
                local=p,
                relative=U.T @ p,
                grip=a.xmat.reshape(3, 3).T @ (d.xpos[ida] - a.xpos),
                radius=r0,
                edgeN=f,
                holdN=cf(m, d, m.geom("rind").id),
                forward=vel @ tangent,
            )
    np.save(folder / (name + "-sweep"), rows)
    o.save(folder, name, {"peakN": fn})

    from .skin import solve

    solve(name, folder)
    if name == "apple":
        from .grip import check

        check(folder)
