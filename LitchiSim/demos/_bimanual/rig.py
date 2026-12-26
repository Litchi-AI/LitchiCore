"""Assemble the dual robot, solve wrist IK and drive the MuJoCo actuators."""

import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.robot.dynamic_dual_sharpa import (
    PINCH_OPEN,
    PINCH_SHUT,
    build_robot,
    vec,
)

A = np.array
Z = A([0.0, 0, 1])
Y = A([0.0, 1.0, 0])
X = A([1.0, 0, 0])


def rx(a):
    return Rot.from_rotvec(a * X).as_matrix()


def ry(a):
    return Rot.from_rotvec(a * Y).as_matrix()


def rz(a):
    return Rot.from_rotvec(a * Z).as_matrix()


def quat(M):
    return vec(np.roll(Rot.from_matrix(M).as_quat(), 1))


pi = np.pi


def add(parent, tag, **kw):
    return ET.SubElement(
        parent,
        tag,
        {
            k: vec(x) if type(x) in (list, tuple, np.ndarray) else str(x)
            for k, x in kw.items()
        },
    )


def xyz(m, d, i):
    g = m.geom(i).dataid[0]
    return (
        m.mesh_vert[m.mesh_vertadr[g] : m.mesh_vertadr[g] + m.mesh_vertnum[g]]
        @ d.geom_xmat[i].reshape(3, 3).T
        + d.geom_xpos[i]
    )


sides = ["left", "right"]


def read():
    root = build_robot(Path(__file__).resolve().parents[1])
    w = root.find("worldbody")
    arms = [w.find('.//body[@name="' + s + '_fr3v2_link0"]') for s in sides]
    for ob in list(w):
        w.remove(ob)
    ct = root.find("contact")
    names = {b.get("name") for arm in arms for b in arm.iter("body")}
    for ob in list(ct):
        if (
            ob.get("body1") not in names
            or ob.get("body2") not in names
            or ob.get("body1").endswith(("thumb_DP", "index_DP"))
            and ob.get("body2").endswith(("thumb_DP", "index_DP"))
        ):
            ct.remove(ob)
    for i, arm in enumerate(arms):
        w.append(arm)
        arm.set("pos", vec([-0.57 + 1.14 * i, -0.255, 0.0]))
        arm.set("quat", quat(rz(0.18 if i == 0 else pi - 0.18)))
    return root, w


def model(r):
    return mj.MjModel.from_xml_string(ET.tostring(r, encoding="unicode"))


def fwd(m, d):
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    mj.mj_camlight(m, d)
    mj.mj_fwdPosition(m, d)


@lru_cache(None)
def hand():
    m = model(read()[0])
    d = mj.MjData(m)
    mjcf.kinematics(m, d)
    from scipy.spatial import ConvexHull

    verts = {}
    for g in [47, 48, 52, 53]:
        b = d.body(m.geom_bodyid[g])
        v = (xyz(m, d, g) - b.xpos) @ b.xmat.reshape(3, 3)
        verts[g] = v[ConvexHull(v).vertices]
    return m, d, verts


C = A([0.079, 0.041, 0.151])


# Two discrete grasps solved on the true distal mesh. Width is target command, not object state.
@lru_cache(None)
def pinch(width=8, cx=79, cy=41, cz=151):
    m, d, v = hand()
    c = A([cx, cy, cz])
    q0 = PINCH_OPEN + (PINCH_SHUT - PINCH_OPEN) * (1.18 - width * 0.016)
    q0 = np.clip(q0, *m.jnt_range[36:].T)
    for offset, g, sg in [(0, 47, 1), (5, 52, -1)]:
        n = 5 if not offset else 4
        sl = slice(36 + offset, 36 + offset + n)
        seed = q0[offset : offset + n].copy()

        def fun(q, sl=sl, g=g, sg=sg, seed=seed):
            d.qpos[sl] = q
            mj.mj_kinematics(m, d)
            p = d.body("right_hand_C_MC")
            R = p.xmat.reshape(3, 3)
            b = d.body(m.geom_bodyid[g])
            T = R.T @ b.xmat.reshape(3, 3)
            u = R.T @ (b.xpos - p.xpos) * 1000 - c
            P = np.vstack((v[g], v[g + 1])) @ (T.T * 1000) + u
            z = P[:, 2] * sg
            weights = np.exp(3 * (z - z.max()))
            mid = weights @ P / weights.sum()
            return np.r_[
                mid[:2] * 0.23,
                (z.max() + width * 0.5) * 1.3,
                (q - seed) * 0.85,
                (T[:, 1] - sg * Z) * 0.6,
            ]

        res = least_squares(fun, seed, bounds=m.jnt_range[sl].T, max_nfev=70)
        q0[offset : offset + n] = res.x
    return q0


def pose(i, pt, w=8, tilt=0.55, yaw=0, roll=0, center=C):
    # Pinch axis Y. Inward angle from vertical, mirrored at the centre.
    sg = 2 * i - 1
    R = (
        rz(yaw)
        @ rx(roll)
        @ ry(sg * tilt)
        @ A([[0, -1.0, 0], [0, 0, 1.0], [-1.0, 0, 0]])
    )
    M = center * A([1, sg, 1])
    return A(pt) * 0.001 - R @ M, R, pinch(w, *np.round(center * 1000, 5))


def ik(m, d, i, target, seed, first=False):
    p, R = target[:2]
    k = i * 29
    sl = slice(k, k + 7)
    idx = m.body(sides[i] + "_hand_C_MC").id
    lo, hi = m.jnt_range[sl].T
    jac = np.empty((6, m.nv))
    j = jac[:, sl]

    def err(q):
        d.qpos[sl] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        return np.r_[
            p - d.xpos[idx],
            Rot.from_matrix(R @ d.xmat[idx].reshape(3, 3).T).as_rotvec() * 0.25,
        ]

    def J(q):
        mj.mj_jacBody(m, d, jac[:3], jac[3:], idx)
        j[3:] *= 0.25
        return j

    def track(q):
        for _ in range(14):
            e = err(q)
            if np.linalg.norm(e) < 2e-7:
                break
            a = J(q)
            dq = a.T @ np.linalg.solve(a @ a.T + np.eye(6) * 1.0e-5, e)
            q = np.clip(
                q + dq / max(1, np.abs(dq).max() / 0.24), lo + 0.006, hi - 0.006
            )
        return q, np.linalg.norm(err(q))

    if not first:
        q, er = track(seed)
        if er < 1.0e-5:
            return q
    candidates = []
    rng = np.random.default_rng(23)
    for n in range(12):
        start = (
            np.clip(seed, lo + 0.0101, hi - 0.0101)
            if n == 0
            else np.clip(
                seed + rng.normal(size=7) * [1.2, 0.65, 1.4, 0.7, 1.4, 0.9, 2.4],
                lo + 0.05,
                hi - 0.05,
            )
        )
        res = least_squares(
            lambda q, start=start: np.r_[err(q), 0.002 * (q - start)],
            start,
            jac=lambda q: np.vstack((-J(q), np.eye(7) * 0.002)),
            bounds=(lo + 0.01, hi - 0.01),
            max_nfev=55,
        )
        q, er = track(res.x)
        if er < 1.0e-5:
            margin = np.minimum(q - lo, hi - q)
            zmin = min(
                d.xpos[m.body(sides[i] + "_fr3v2_link" + str(k)).id][2]
                for k in [3, 4, 5]
            )
            candidates.append(
                (
                    np.linalg.norm(q - seed)
                    + np.sum(0.10 / (0.012 + margin))
                    + 80 * max(0, 0.265 - zmin)
                    + 1.7 * max(0, q[5] - 3.1),
                    q,
                )
            )
        if n > 6 and len(candidates) >= 3 and min(x[0] for x in candidates) < 6:
            break
    if not candidates:
        raise ValueError(("IK", i, p, er))
    return min(candidates, key=lambda r: r[0])[1]


def calc(m, fn, dur):
    """Fit a smooth joint command through the two wrist targets at 25 Hz."""
    d = mj.MjData(m)
    times = np.linspace(0, dur, int(dur * 25) + 1)
    a = A([[0.0, -0.5, 0, -2.0, 0.0, 1.6, 0.7]] * 2)
    hist = []
    for j, t in enumerate(times):
        both = fn(t)
        q = []
        for i, hand0 in enumerate(both):
            a[i] = ik(m, d, i, hand0, a[i], j == 0)
            q.extend(a[i])
            q.extend(hand0[2])
        hist.append(q)
    spline = CubicSpline(times, hist)
    return spline


def s(t, a, b):
    u = min(1, max(0, (t - a) / (b - a)))
    return u * u * (3 - 2 * u)


def contacts(m, d, cut=0):
    out = []
    f = np.empty(6)
    for j, co in enumerate(d.contact):
        mjcf.contact_force(m, d, j, f)
        if f[0] < cut:
            continue
        out.append(
            (
                m.geom(co.geom1).name,
                m.geom(co.geom2).name,
                round(co.dist * 1e3, 3),
                round(float(f[0]), 3),
            )
        )
    return out


def setup(hz):
    r, w = read()
    r.find("option").attrib.update(
        timestep=str(1 / hz),
        impratio="100",
        iterations="36",
        tolerance="1e-10",
        solver="Newton",
    )
    r.find("default/geom").attrib.update(solref=".0025 1", solimp=".95 .99 .001")
    for g in w.iter("geom"):
        if g.get("name", "").endswith(("elastomer", "_DP")):
            g.attrib.update(
                friction="1.05 .004 .0018", condim="6", solref=".0025 1", priority="1"
            )
    for j, act in enumerate(r.find("actuator")):
        k = j % 29
        kp, kd = (
            (
                [5200, 5400, 4900, 4500, 1600, 1300, 1000][k],
                [140, 180, 120, 115, 22, 19, 10][k],
            )
            if k < 7
            else ((29, 0.47) if k in [7, 12, 16, 20, 25] else (20, 0.19))
        )
        act.attrib.update(kp=str(kp), kv=str(kd))
    for j, jnt in enumerate(w.iter("joint")):
        if j % 29 < 7:
            jnt.set("armature", ".045")
    add(
        w,
        "geom",
        name="table",
        type="box",
        size=[0.775, 0.555, 0.025],
        pos=[0, 0, -0.025],
    )
    return r, w


def blend(a, b, t):
    return a[0] + t * (b[0] - a[0]), a[1], a[2] + t * (b[2] - a[2])


class Run:
    """Torque-limited position control and logging, without object pose commands."""

    def __init__(self, r, fn, dur):
        self.m = m = model(r)
        d = self.d = mj.MjData(m)
        self.names = [m.body(i).name for i in range(m.nbody)]
        self.spl = spl = calc(m, fn, dur)
        self.hz = hz = round(1 / m.opt.timestep)
        self.n = round(hz * dur)
        ts = np.arange(self.n + 1) / hz
        self.kp = m.actuator_gainprm[:, 0]
        self.u = spl(ts) + (-m.actuator_biasprm[:, 2] / self.kp) * spl(ts, 1)
        d.qpos[:58] = spl(0)
        mjcf.kinematics(m, d)
        self.logs = {}
        self.track = {}
        self.minima = {}
        self.torque = np.zeros(58)
        self.r = r

    def step(self, k):
        d = self.d
        m = self.m
        d.ctrl[:] = self.u[k] + d.qfrc_bias[:58] / self.kp
        mjcf.advance(m, d)
        if np.any(d.warning.number):
            raise RuntimeError((k, d.warning.number))
        if k % 4 == 0:
            self.torque = np.maximum(self.torque, abs(d.actuator_force))
            for c in d.contact:
                a, b = c.geom
                pa = m.geom_bodyid[a]
                pb = m.geom_bodyid[b]
                key = (
                    (m.geom(a).name or self.names[pa])
                    + "|"
                    + (m.geom(b).name or self.names[pb])
                )
                self.minima[key] = min(
                    self.minima.get(key, 0.0), round(c.dist * 1e3, 3)
                )
        if k % (self.hz // 25) == 0:
            self.log(
                t=k / self.hz,
                q=d.qpos,
                v=d.qvel,
                ctrl=d.ctrl,
                tau=d.actuator_force,
                geom=d.geom_xpos,
                rot=d.geom_xmat.reshape(-1, 3, 3),
                pos=d.xpos,
                mat=d.xmat.reshape(-1, 3, 3),
            )

    def log(self, **kw):
        for name, v in kw.items():
            self.logs.setdefault(name, []).append(np.array(v))

    def save(self, folder, name, metrics):
        metrics.update(
            contact_min_mm=self.minima, peak_axis_Nm=self.torque.tolist(), hz=self.hz
        )
        (folder / (name + ".json")).write_text(
            json.dumps(metrics, indent=2, default=float)
        )
        ET.ElementTree(self.r).write(folder / (name + ".xml"))
        np.savez_compressed(
            folder / name,
            **self.logs,
            names=self.names,
            gn=[self.m.geom(i).name for i in range(self.m.ngeom)],
        )


def cf(m, d, g):
    f = np.zeros(6)
    tot = 0.0
    for j in np.where((d.contact.geom1 == g) | (d.contact.geom2 == g))[0]:
        mjcf.contact_force(m, d, j, f)
        tot += f[0]
    return float(tot)


def point(d, b, x):
    p = d.body(b)
    return p.xpos + p.xmat.reshape(3, 3) @ A(x)


def move(i, p, w, tilt=1.0, yaw=0, roll=0, center=C, opens=18):
    a = pose(i, p, 0, tilt, yaw, roll, center)
    return blend(a, pose(i, p, opens, tilt, yaw, roll, center), w / opens)
