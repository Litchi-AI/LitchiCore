"""Overhand knot. Both hands empty. Laces have only eyelet joints and material contacts."""

import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from litchisim.engine.backend import host_mjcf as mjcf
from demos._bimanual.rig import (
    A,
    Run,
    X,
    add,
    contacts,
    move,
    pose,
    ry,
    rz,
    s,
    setup,
    sides,
)
from litchisim.engine.backend.custom.beam import SupportedBeam
from litchisim.engine.backend.custom.plastic_strand import Strand
from litchisim.engine.robot.dynamic_dual_sharpa import vec

hz = 750


config = {
    "INITX": 163.5,
    "SLOT": 19.5,
    "Z0": 38.4,
    "INITY": -1.0,
    "RISE": 148.0,
    "GOALX": -10.0,
    "SHORT": 18,
    "BX": -0.61,
    "BY": -0.235,
}
config.update(
    SHORT=16,
    SLOT=18.8,
    GOALX=-17,
    RISE=146,
    YAW=-0.98,
    LY=-33,
    LZ=92,
    LX=37,
    PIP=0.84,
    MCP=0,
    ADD=0.045,
    RX=99,
    DOWN=78,
    RY=35,
    TX=45,
    TZ=39.4,
    SQUEEZE=9,
    TY=-66,
    LTUG=33,
    SIDE=44,
    ADJT=0.32,
    EXIT=4,
)


def joint_k():
    # Equivalent hinge from small-load three point flexure on the 28 mm span.
    test = SupportedBeam(
        [0, L, 2 * L],
        (0, 2),
        bending_rigidity_nm2=V("EI", 3.88211e-6),
        shear_rigidity_n=9.5,
    )
    mid = test.solve([0.0, 0.001, 0.0]).deflection_m[1]
    return round(0.001 * L**2 / (4 * mid), 8)


def V(k, d=0.0):
    return float(config.get(k, d))


N = 29
L = 0.014
W = 0.00515
root = V("ROOT", 0.064)
eye = 0.023
M = int(V("SHORT", 17))


def scene():
    r, w = setup(hz)
    kappa = joint_k()
    w.find('.//body[@name="left_fr3v2_link0"]').set(
        "pos", vec([V("BX", -0.728), V("BY", -0.295), 0])
    )
    # Reserve space for simultaneous narrow-phase candidates from both cords.
    size = r.find("size")
    if size is None:
        size = ET.SubElement(r, "size")
    size.set("nconmax", "2048")
    # The articulated lace has very small armatures. Avoid a single-precision
    # Hessian factorization when the first tip contacts join the chain.
    r.find("option").attrib.update(solver="CG", jacobian="sparse", iterations="80", tolerance="1e-8")
    add(
        w,
        "geom",
        name="toe",
        type="box",
        pos=[0.125, 0, 0.015],
        size=[0.084, 0.070, 0.015],
    )
    add(
        w,
        "geom",
        name="quarter",
        type="box",
        pos=[-0.046, 0, 0.007],
        size=[0.088, 0.070, 0.007],
    )
    add(
        w,
        "geom",
        name="tongue",
        type="box",
        pos=[0, 0, 0.014],
        size=[0.049, 0.055, 0.002],
    )
    for i in [0, 1]:
        sg = 2 * i - 1
        x = np.arange(N + 1) * L
        st = Strand(
            {
                "density_kg_m3": 425.0,
                "young_pa": 2.4e6,
                "iterations": 2,
                "yield_strain": 0.6,
                "flow_s": 0.0,
                "damping_s": 2.0,
                "bending": 0.0001,
            },
            x[:, None] * X,
            np.full(N, W),
        )
        add(
            w,
            "geom",
            type="cylinder",
            name="eye" + str(i),
            pos=[0, sg * root, 0.0171],
            size=[0.008, 0.0005],
        )
        b = w
        for j in range((N if i == 0 else M) + 1):
            name = f"lace{i}_{j:02d}"
            b = add(
                b, "body", name=name, pos=[0, sg * root, eye] if j == 0 else [L, 0, 0]
            )
            add(
                b,
                "joint",
                type="ball",
                damping=V("DMP", 0.000028),
                stiffness=kappa if j else 0.000015,
                armature=4.0e-8,
            )
            if j == 13 and V("BAND", 1):
                add(
                    b,
                    "geom",
                    type="box",
                    name=name,
                    pos=[0.007, 0, 0],
                    size=[0.007, 0.00585, 0.0080],
                    mass=0.0021,
                    friction=[1.1, 0.0003, 0.0002],
                    condim=4,
                    solref=[0.002, 1],
                )
            elif j < (N if i == 0 else M):
                add(
                    b,
                    "geom",
                    name=name,
                    type="capsule",
                    fromto=[0, 0, 0, L, 0, 0],
                    size=[W],
                    friction=[V("MU", 0.79), 0.00028, 0.00005],
                    mass=st.volume[j] * st.cfg["density_kg_m3"],
                    condim=3,
                    solref=[0.002, 1],
                )
            else:
                add(
                    b,
                    "geom",
                    type="box",
                    name="tip" + str(i),
                    pos=[0.016, 0, 0],
                    size=[0.016, 0.0068, 0.0075],
                    mass=0.004,
                )
    return r


def begin(d):
    # Lay the two unknotted cords next to one another, loose ends flat.
    for i in range(2):
        sg = 2 * i - 1
        prev = np.eye(3)
        for j in range((N if i == 0 else M) + 1):
            yaw = (
                -sg * np.arcsin((root - 0.0056) / (12 * L))
                if j < 12
                else (sg * V("SPREAD", 0.19) if j >= 16 else 0.0)
            )
            pitch = -0.22 if j < 5 else (0.25 if 18 <= j < 26 else 0.0)
            if V("CROSS", 1):
                yaw = -sg * (
                    0.625
                    if j < 9
                    else (-0.043 if j < 12 else (0.0 if j < 16 else V("SPREAD", 0.19)))
                )
                if int(V("TOP", 0)) == i:
                    pitch = (
                        -0.22
                        if j < 5
                        else (
                            -0.34
                            if j < 8
                            else (0.194 if j < 13 else (0.25 if 18 <= j < 26 else 0.0))
                        )
                    )
            A1 = rz(yaw) @ ry(pitch)
            k = 58 + 4 * (i * (N + 1) + j)
            d.qpos[k : k + 4] = np.roll(Rot.from_matrix(prev.T @ A1).as_quat(), 1)
            prev = A1


def path(t):
    a = s(t, 0.1, 0.57)
    b = s(t, 0.62, 0.93)
    c = s(t, 1.0, 2.45)
    px = V("INITX", 177.5)
    p = [
        px + V("SHIFT", 0) * c,
        V("INITY", 0),
        85 - (85.0 - V("Z0", 37.2)) * a + V("RISE", 173) * c,
    ]
    p[0] += (V("GOALX", 0) - px) * s(t, 1.15, 2.55)
    w = 35.0 - (35.0 - V("SLOT", 16.3)) * b
    rel = s(t, 7.02, 7.35)
    right = s(t, 6.0, 7.02)
    p[0] += V("RX", 67) * right
    p[1] -= V("RY", 14) * right
    p[2] += -V("DOWN", 69) * right + 63 * s(t, 7.38, 8.1)
    w += (39.0 - w) * rel
    approach = s(t, 8.5, 9.62)
    desc = s(t, 8.72, 9.62)
    pinch2 = s(t, 9.7, 10.12)
    up = s(t, 10.16, 10.88)
    taut = s(t, 10.46, 12.24)
    p[0] += (V("TX", 54) - p[0]) * approach + V("FAR", 96) * taut
    p[1] += (V("TY", -28) - p[1]) * approach + V("SIDE", 8) * taut
    p[2] += (V("TZ", 38.5) - p[2]) * desc + V("HIGH", 44) * up
    w += (27.0 - w) * approach + (V("SQUEEZE", 9) - 27) * pinch2
    ease = s(t, 12.48, 13.09)
    release = s(t, 13.05, 13.68)
    back = s(t, 13.71, 14.66)
    p[0] += -11 * ease + 41 * back
    p[2] += -29 * ease + 108 * back
    w += (32 - w) * release
    r = move(
        1,
        p,
        w,
        0.35 + 0.53 * c - 0.26 * right - V("ADJT", 0.28) * approach + 0.03 * up,
        V("TWIST", 0) * c + V("ROT", 0) * approach,
        -0.112 - 0.04 * c + 0.04 * approach,
        opens=36,
    )
    z = s(t, 2.36, 3.96)
    cl = s(t, 4.0, 4.46)
    out = s(t, 4.54, 6.16)
    lf = V("LF", 0.46)
    y = V("LY", -29)
    target = V("LX", 44)
    reach = s(t, 6.0, 8.8)
    l = pose(
        0,
        [
            -183
            + (target + 183) * z
            - (target + V("PULL", 142)) * out
            - V("MORE", 85) * reach
            - V("LTUG", 16) * taut
            + 10 * ease
            + 18 * back,
            y + V("EXIT", 23) * release + V("YIN", 0) * cl,
            V("LZ", 102) + V("ZIN", 0) * cl + 33 * back,
        ],
        0,
        V("LT", 1.45),
        V("YAW", -1.0),
        V("ROLL", -0.27),
    )
    q = l[2].copy()
    q[:5] = [0.85, -0.31, 1.0, 0.0, 1.35]
    q[5:9] = [lf, 0.0, 0.09 + V("PIP", 1.16) * cl, 0.12 + V("DIP", 1.11) * cl]
    grab = s(t, 5.88, 6.55)
    q[5:9] += grab * A([V("MCP", 0.16), V("AA", 0), V("ADD", 0.33), 0.08])
    q[:5] += grab * A([V("C0", 0), V("C1", 0), V("C2", 0), 0, V("C4", 0)])
    q[5:9] += release * (A([0.45, 0.0, 0.07, 0.18]) - q[5:9])
    return (l[0], l[1], q), r


def run(name, folder):
    def policy(t):
        l, r = path(t)
        if name == "untied":
            l[2][5:9] = [0.46, 0, 0.09, 0.12]
        return l, r

    o = Run(scene(), policy, 16.2)
    m = o.m
    d = o.d
    begin(d)
    mjcf.kinematics(m, d)
    idx = [m.geom("tip" + str(i)).id for i in range(2)]
    ids = np.array(
        [
            [m.body(f"lace{i}_{min(j, M if i else N):02d}").id for j in range(N + 1)]
            for i in range(2)
        ]
    )
    for k in range(int(0.43 * hz)):
        d.ctrl[:] = o.u[0] + d.qfrc_bias[:58] / o.kp
        mjcf.advance(m, d)
    for k in range(o.n + 1):
        if k >= 12.48 * hz:
            m.opt.timestep = 1 / (hz * 2)
        o.step(k)
        if k >= 12.48 * hz:
            d.ctrl[:] = o.u[k] + d.qfrc_bias[:58] / o.kp
            mjcf.advance(m, d)
        if np.any(d.warning.number):
            raise RuntimeError((k, d.warning.number))
        if k % (hz // 25) == 0:
            f = contacts(m, d, 0.01)
            grab = [
                x
                for x in f
                if ("tip" in str(x) or "lace" in str(x))
                and ("left" in str(x) or "right" in str(x))
            ]
            o.log(
                line=d.xpos[ids],
                tips=d.geom_xpos[idx],
                load=[sum(x[-1] for x in grab if side in str(x)) for side in sides],
            )
    o.save(
        folder,
        name,
        {
            "hinge_Nm_per_rad": joint_k(),
            "last_contact_s": o.logs["t"][
                np.where(np.sum(o.logs["load"], axis=1) > 0.01)[0][-1]
            ],
        },
    )

    import json

    from .release import check

    result = check(name, folder)
    (folder / "release.json").write_text(json.dumps(result, indent=2) + "\n")
