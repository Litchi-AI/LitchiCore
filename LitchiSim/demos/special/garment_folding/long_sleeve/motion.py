"""Direct fabric contact. Dynamic paired Panda arms and 22-joint Sharpa Wave hands."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as Rot

from litchisim.engine.robot import sharpa_wave as sw

BASE = ((-0.075, -0.71, np.pi / 2), (-0.005, 0.71, -np.pi / 2))
PADS = [f"{side}_{digit}_DP_pad" for side in sw.SIDES for digit in sw.DIGITS]


def build(dt=0.002):
    xml = ET.fromstring(f"""<mujoco model="Direct garment handling">
        <compiler angle="radian" autolimits="true"/>
        <option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="6" iterations="24" ls_iterations="12"/>
        <asset/><worldbody><geom name="worktop" pos="-.12 0 -.023" type="box" size=".83 .76 .023"
        contype="4" conaffinity="3"/></worldbody><actuator/><contact/></mujoco>""")
    world, art, hands, speed = sw.workcell(xml, BASE)
    for i in range(2):
        wrist = world.find(f".//body[@name='a{i}_panda_link8']")
        palm = wrist.find("body")
        palm.set("quat", sw.quat(sw.rx(60.0) @ sw.rz(np.pi / 2)))
        palm.set("pos", "0 0 .025")
        ET.SubElement(
            wrist,
            "geom",
            type="cylinder",
            size=".027 .0125",
            pos="0 0 .0125",
            mass=".058",
            contype=str(1 << i),
            conaffinity="31",
        )
        world.find(f"./body[@name='a{i}_panda_link0']").set(
            "pos", sw.text([BASE[i][0], BASE[i][1], 0.0])
        )
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    for j in (0, 29):
        m.dof_armature[j : j + 7] = [0.18, 0.18, 0.16, 0.114, 0.09, 0.065, 0.06]
    return m, (art, hands), np.asarray(speed)


# Pose fit in the physical Sharpa joint order, target finger pad centres in flange frame.
CLOSED = np.array(
    [
        0.87853,
        0.00211,
        0.915,
        -0.21232,
        0.43377,
        0.28961,
        -0.01513,
        1.36994,
        0.56709,
        0.33042,
        -0.02187,
        1.38093,
        0.56659,
        0.11102,
        0.08552,
        1.5643,
        0.78392,
        0.06904,
        0.23437,
        0.12813,
        1.6604,
        0.94241,
    ]
)
OPEN = np.array(
    [
        0.89135,
        -0.10283,
        0.9993,
        -0.24023,
        0.48157,
        0.15968,
        -0.01506,
        1.35999,
        0.58281,
        0.19404,
        -0.02203,
        1.37994,
        0.58825,
        0.11102,
        0.08552,
        1.5643,
        0.78392,
        0.06904,
        0.23437,
        0.12813,
        1.6604,
        0.94241,
    ]
)
HOME = [0.0, -0.45, 0.0, -2.32, 0.0, 1.87, 0.79]


def waypoints(
    lift=0.243,
    drop=-0.413,
    preload=0.0,
    release=0.054,
    retreat=0.315,
    cuff_x=-0.202,
    carry_x=0.073,
    fold_x=-0.192,
    narrow=0.0,
    pullaway=0.0,
    sleeve_release=0.058,
    hem_release=0.053,
    hem_height=0.0,
    cuff=0.3,
    height=0.00955,
    tuck=0.06,
    hem=-0.23125,
    hy=0.1375,
    end=0.238,
    carry=0.015,
    cy=0.126,
):
    return np.array(
        [
            [0, cuff_x, cuff, 0.115, 0],
            [0.74, cuff_x, cuff, height, 0],
            [1.02, cuff_x, cuff, height, 1.12],
            [1.86, cuff_x + 0.015, 0.230, 0.154, 1.12],
            [2.72, fold_x, tuck, sleeve_release, 1.12],
            [2.93, fold_x, tuck, sleeve_release, 0],
            [3.55, fold_x, tuck + pullaway, 0.142, 0],
            [4.32, hem, hy, 0.13, 0],
            [5.06, hem, hy, hem_height or height, 0],
            [5.37, hem, hy, hem_height or height, 1.12],
            [6.68, 0.009, hy - 0.4 * narrow, 0.231, 1.12],
            [8.04, end, hy - narrow, hem_release, 1.12],
            [8.30, end, hy - narrow, hem_release, 0],
            [9.06, 0.167, cy, 0.149, 0],
            [9.89, carry_x, cy, carry, 0],
            [10.18, carry_x, cy, carry - preload, 1.12],
            [11.16, carry_x, cy, lift, 1.12],
            [13.3, drop, cy, lift, 1.12],
            [14.16, drop, cy, release, 1.12],
            [14.49, drop, cy, release, 0],
            [15.28, drop, cy, 0.163, 0],
            [16.21, -0.34, retreat, 0.178, 0],
            [17.2, -0.34, retreat, 0.178, 0],
        ]
    )


def sample(keys, t):
    """Evaluate the quintic wrist and closure reference at time t."""
    i = np.clip(np.searchsorted(keys[:, 0], t), 1, len(keys) - 1)
    u = (t - keys[i - 1, 0]) / (keys[i, 0] - keys[i - 1, 0])
    u = u**3 * (10 + u * (-15 + 6 * u))
    return keys[i - 1, 1:] * (1 - u) + keys[i, 1:] * u


def plan(
    m,
    *,
    seed=None,
    sides=None,
    hem_offset=0.0,
    elbow_y=0.0,
    elbow_x=0.081,
    elbow_z=0.0123,
    elbow_end=0.063,
    phase=0.0,
    offset=0.0,
    finish=False,
    roll=0.0,
    seconds=16,
    hz=500,
    fps=25,
    no_close=False,
    **params,
):
    if sides is None:
        keys = waypoints(**params)
        if finish:
            x, y = keys[12, 1:3]
            assert keys[12, 0] == 8.30
            keys = np.vstack(
                (
                    keys[:13],
                    [
                        [9.2, x, y, 0.149, 0.0],
                        [10.3, 0.185, 0.329, 0.162, 0.0],
                        [11.2, 0.185, 0.329, 0.162, 0.0],
                    ],
                )
            )
        if elbow_y > 0.0:
            keys[7:, 0] += 4.95
            keys = np.vstack(
                (
                    keys[:7],
                    [
                        [4.75, elbow_x, elbow_y, 0.142, 0.0],
                        [5.38, elbow_x, elbow_y, elbow_z, 0.0],
                        [5.66, elbow_x, elbow_y, elbow_z, 1.12],
                        [6.42, 0.105, 0.151, 0.114, 1.12],
                        [7.08, 0.124, elbow_end, 0.047, 1.12],
                        [7.34, 0.124, elbow_end, 0.047, 0.0],
                        [7.94, 0.124, elbow_end, 0.148, 0.0],
                    ],
                    keys[7:],
                )
            )
        per_side = [keys.copy(), keys.copy()]
        for a in range(2):
            per_side[a][4:7, 1] += offset * (2 * a - 1)
            j = 14 if elbow_y > 0 else 7
            per_side[a][j : j + 3, 1] += hem_offset * (2 * a - 1)
        if phase > 0.0:
            per_side[0][7:, 0] += phase
            late = per_side[1]
            late[4:, 0] += phase
            per_side[1] = np.insert(
                late, 4, late[3] + np.array([phase, 0.0, 0.0, 0.0, 0.0]), axis=0
            )
    else:
        per_side = sides
    d = mj.MjData(m)
    for j in (0, 29):
        d.qpos[j : j + 7] = HOME if seed is None else seed[j : j + 7]
    links = [m.body(f"a{a}_panda_link8").id for a in range(2)]
    jac = np.zeros((6, m.nv))
    path = []
    issues = []
    for t in np.arange(round(seconds * fps) + 1) / fps:
        target = []
        for a, keys in enumerate(per_side):
            x, y, z, c = sample(keys, t)
            target.append((x, y, z))
            if no_close:
                c = 0.0
            d.qpos[a * 29 + 7 : a * 29 + 29] = OPEN + (CLOSED - OPEN) * c
        for _ in range(65):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            worst = 0.0
            for a, side in enumerate((-1, 1)):
                x, y, z = target[a]
                link = links[a]
                r = d.xmat[link].reshape(3, 3)
                lift = np.clip(min((t - 1.72) / 0.8, (4.30 - t) / 1.12), 0.0, 1.0)
                tilt = roll * lift**3 * (10 + lift * (-15 + 6 * lift))
                pitch = Rot.from_rotvec([-side * tilt, 0.0, 0.0]).as_matrix()
                desired = pitch @ sw.flange(a)
                p = np.array([x, side * y, z]) + pitch @ np.array([-0.021, side * 0.095, 0.155])
                err = np.r_[p - d.xpos[link], Rot.from_matrix(desired @ r.T).as_rotvec()]
                worst = max(worst, np.linalg.norm(err))
                mj.mj_jacBody(m, d, jac[:3], jac[3:], link)
                sl = slice(a * 29, a * 29 + 7)
                j = jac[:, sl]
                dq = j.T @ np.linalg.solve(j @ j.T + 1e-5 * np.eye(6), err)
                d.qpos[sl] = np.clip(
                    d.qpos[sl] + dq * min(1.0, 0.20 / (1.0e-9 + abs(dq).max())),
                    *(m.jnt_range[sl] + [0.003, -0.003]).T,
                )
            if worst < 1.0e-6:
                break
        if worst > 1.0e-4:
            raise RuntimeError((t, worst, d.qpos[:7], d.qpos[29:36]))
        mj.mj_fwdPosition(m, d)
        if d.ncon:
            issues.append(
                [
                    t,
                    *[
                        (m.geom(k.geom[0]).name, m.geom(k.geom[1]).name, round(k.dist * 1e3, 1))
                        for k in d.contact
                    ][:6],
                ]
            )
        path.append(d.qpos.copy())
    ref = CubicSpline(np.arange(len(path)) / fps, path)
    t = np.arange(round(seconds * hz)) / hz
    print("offline rigid contacts", len(issues), issues[:2], issues[-1:], flush=True)
    return np.c_[ref(t), ref(t, 1)]
