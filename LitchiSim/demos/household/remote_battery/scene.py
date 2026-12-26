"""Contact-driven loading and closing of a two-cell remote control."""

import xml.etree.ElementTree as et

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from demos.industrial.insole_trimming import geometry as g

from .lid import ORIGIN, keepers, panels
from .motion import END, path
from .terminal import (
    CELL_END,
    NEG,
    STROKE,
    WALL,
    M,
    R,
    Y,
    Z,
    bearings,
    button,
    face,
    housing,
    response,
)

E = g.element
Q = [0.108, -0.082, R + 0.00005]
POS = 0.0252


def make(dt, shift=0.0):
    root = g.pair(dt)
    root.find("option").set("jacobian", "sparse")
    world = root.find("worldbody")

    def part(parent, name, size, xyz, mass, shape="box", **kw):
        attrs = {
            "name": name,
            "type": shape,
            "pos": np.array(xyz) * M,
            "size": np.array(size) * M,
            "mass": mass * 0.001,
            "friction": [0.45, 0.0004, 0.00005],
            "solref": [0.0009, 1],
            "solimp": [0.979, 0.998, 0.0003],
        }
        return E(parent, "geom", **{**attrs, **kw})

    part(
        world,
        "table",
        [870, 740, 30],
        [0, 0, -30],
        0,
        friction=[0.54, 0.00035, 0.00002],
        priority=1,
    )
    remote = E(world, "body", name="remote", pos=[0, 0, 0.00005])
    E(remote, "freejoint", name="case")
    part(remote, "lower", [102, 23, 4], [-68, 0, 4], 65)
    part(remote, "handle", [69, 23, 7], [-101, 0, 15], 64)
    for key, center, size, grams in housing():
        part(remote, key, np.asarray(size) * 0.5, center, grams)
    for key, vertices in bearings():
        E(root.find("asset"), "mesh", name=key, vertex=vertices)
        E(remote, "geom", name=key, type="mesh", mesh=key, mass=0.000025)
    for i, y in enumerate([-21.5, 21.5]):
        part(remote, "rim" + str(i), [28, 1.5, 1.2], [0, y, 9.2], 1)
    for key, center, size, grams in keepers():
        part(remote, key, np.asarray(size) * 0.5, center, grams)
    for i, x in enumerate([-20, 20]):
        for j, y in enumerate([-18.3, 0, 18.3]):
            part(remote, f"channel{i}{j}", [6.5, 1.15, 4], [x, y, 12], 1)
    # Contact properties at the metal interfaces take precedence over the
    # sleeve's higher friction against the fingers.
    contact = {
        "priority": 1,
        "friction": [0.2, 0.00015, 0.00004],
        "solref": [0.00025, 1],
        "solimp": [0.94, 0.985, 0.0003],
    }
    for sign, name in ((1, "terminal"), (-1, "terminal2")):
        part(
            remote,
            name,
            [(-WALL - POS) / 2 / M, 4.0, 5.6],
            [(POS - WALL) * sign / 2 / M, Y * sign / M, 13.6],
            0.9,
            **contact,
        )
    for i, sign in enumerate([1, -1]):
        s = E(
            remote,
            "body",
            name="leaf" + str(i),
            pos=[sign * NEG, sign * Y, Z + R],
        )
        E(
            s,
            "joint",
            name="spring" + str(i),
            type="slide",
            axis=[-sign, 0, 0],
            range=[0, STROKE],
            armature=0.0,
            damping=0.18,
            frictionloss=0.0,
            solreflimit=[0.00065, 1],
            solimplimit=[0.98, 0.999, 0.0001],
        )
        name = "target" + str(i)
        E(root.find("asset"), "mesh", name=name, vertex=face(sign))
        E(
            s,
            "geom",
            type="mesh",
            mesh=name,
            name=name,
            mass=0.000155,
            **contact,
        )
    cell = E(world, "body", name="cell", pos=np.array(Q) + [shift, 0, 0])
    E(cell, "freejoint", name="loose")
    t = (np.arange(64) + 0.5) * 2 * np.pi / 64
    verts = np.vstack(
        [
            np.c_[np.full(64, x), r * np.sin(t), r * np.cos(t)]
            for x, r in [
                (-CELL_END / M, 6.6),
                (-24.55, 7.1),
                (23.35, 7.1),
                (23.85, 6.6),
            ]
        ]
    )
    E(root.find("asset"), "mesh", name="aa", vertex=verts * M)
    E(root.find("asset"), "mesh", name="button", vertex=button().reshape(-1, 3))
    E(
        cell,
        "geom",
        name="shell",
        type="mesh",
        mesh="aa",
        mass=0.0225,
        friction=[0.37, 0.0003, 0.00005],
        solref=[0.0009, 1],
        solimp=[0.979, 0.998, 0.0003],
    )
    E(cell, "geom", name="nipple", type="mesh", mesh="button", mass=0.00065)
    cover = E(world, "body", name="cover", pos=ORIGIN)
    E(cover, "freejoint", name="lid")
    for key, center, size, grams in panels():
        part(cover, key, np.asarray(size) * 0.5, center, grams)
    spare = E(
        world, "body", name="spare", pos=[0.142, -0.019, R + 0.00005], quat=[0, 0, 0, 1]
    )
    E(spare, "freejoint", name="other")
    E(
        spare,
        "geom",
        name="spare_body",
        type="mesh",
        mesh="aa",
        mass=0.0225,
        friction=[0.37, 0.0003, 0.00005],
        solref=[0.0009, 1],
        solimp=[0.979, 0.998, 0.0003],
    )
    E(spare, "geom", name="spare_end", type="mesh", mesh="button", mass=0.00065)
    return mj.MjModel.from_xml_string(et.tostring(root, encoding="unicode"))


def observe(names, d):
    """Sum normal loads (N) by contact role at the recorded instant.

    Each payload row starts with thumb, fingers and table. Cells then
    record spring, positive plate, floor, positive button and side guides.
    The cover records the sill, end stop, keepers, cells and other contacts.
    The last row records left thumb and fingers, table support of the case,
    right hand on table, unintended right-hand contacts and cell interference.
    """
    loads = np.zeros((4, 8))
    cells = {"shell": 0, "nipple": 0, "spare_body": 1, "spare_end": 1}
    cover = {key for key, *_ in panels()}
    for pair, ef in zip(d.contact.geom, d.contact.efc_address, strict=True):
        if ef < 0:
            continue
        f = d.efc_force[ef]
        a, b = names[pair[0]], names[pair[1]]
        for name, other in ((a, b), (b, a)):
            if name in cells or name in cover:
                i = cells.get(name, 2)
                if other.startswith("right_thumb"):
                    loads[i, 0] += f
                elif other.startswith("right_"):
                    loads[i, 1] += f
                elif other == "table":
                    loads[i, 2] += f
                elif i < 2:
                    if other == "target" + str(i):
                        loads[i, 3] += f
                    elif other == ("terminal", "terminal2")[i]:
                        loads[i, 4] += f
                        if name in ("nipple", "spare_end"):
                            loads[i, 6] += f
                    elif other == "lower":
                        loads[i, 5] += f
                    elif other.startswith("channel"):
                        loads[i, 7] += f
                    else:
                        loads[3, 5] += f
                elif name.startswith("tab") and other.startswith("rim"):
                    loads[i, 3] += f
                elif name == "skirt" and other.startswith(("sill", "shoulder")):
                    loads[i, 4] += f
                elif other.startswith("keeper"):
                    loads[i, 5] += f
                elif other in cells:
                    loads[i, 6] += f
                else:
                    loads[i, 7] += f
            if name.startswith("left_") and other == "handle":
                loads[3, int(not name.startswith("left_thumb"))] += f
            if name == "table" and other in ("lower", "handle"):
                loads[3, 2] += f
            if (
                name.startswith("right_")
                and other not in cells
                and other not in cover
                and not other.startswith("right_")
            ):
                loads[3, 3 if other == "table" else 4] += f
    return loads


def simulate(hz, shift, control):
    m = make(1 / hz, shift)
    if m.neq or m.nu or np.any(m.dof_armature[58:]) or m.nq != 88:
        raise RuntimeError(
            "Expected two arms, a free case with two sliding terminals and three loose items"
        )
    stiffness = 0.0 if control == "no-spring" else 1.0 / response.compliance
    d = mj.MjData(m)
    t = np.arange(round(END * hz)) / hz
    l, r = path(m, 0, control), path(m, 1, control)
    qs, vs, acc = [np.hstack([l(t, i), r(t, i)]) for i in range(3)]
    d.qpos[:58] = qs[0]
    mjcf.kinematics(m, d)
    arm = np.r_[0:7, 29:36]
    finger = np.r_[7:29, 36:58]
    armmax = np.tile([87] * 4 + [12] * 3, 2)
    fg = np.tile([42, 44, 28, 17, 16] + [20, 14, 10, 8] * 3 + [9, 20, 14, 10, 8], 2)
    kd = 1.5 * np.sqrt(fg * m.dof_armature[finger])
    forces = np.empty(m.nv)
    qdd = np.zeros(m.nv)
    hist = []
    obs = []
    depth = 0.0
    worst = ""
    worst_time = 0.0
    # Keep both free poses and both strokes at contact rate. Video samples
    # alone would miss impacts as the cell leaves the fingers.
    assembly = np.empty((len(t), 30))
    stride = hz // 100
    # Both pole loads at the physics rate throughout the final 0.4 s.
    terminal_loads = np.empty((40 * stride, 2, 2))
    hold_start = len(t) - len(terminal_loads)
    names = [m.geom(j).name for j in range(m.ngeom)]
    deepest = np.zeros(m.ngeom)
    for i in range(len(t)):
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
        # These internal forces act on the two terminal slides in the free case.
        d.qfrc_applied[64:66] = -stiffness * d.qpos[65:67]
        assembly[i] = d.qpos[58:]
        if i % stride == 0:
            hist.append(d.qpos.copy())
        mjcf.advance(m, d)
        if -d.contact.dist.min(initial=0.0) > depth:
            j = d.contact.dist.argmin()
            worst = " / ".join(m.geom(h).name for h in d.contact.geom[j])
            depth = -d.contact.dist[j]
            worst_time = t[i]
        if d.ncon:
            geoms = d.contact.geom
            dist = d.contact.dist
            np.minimum.at(deepest, geoms[:, 0], dist)
            np.minimum.at(deepest, geoms[:, 1], dist)
        if i % stride == 0 or i >= hold_start:
            load = observe(names, d)
            if i % stride == 0:
                obs.append(load)
            if i >= hold_start:
                terminal_loads[i - hold_start] = load[:2, [3, 6]]
        if d.warning.number.any():
            raise RuntimeError("unstable")
    return {
        "qpos": np.array(hist),
        "loads": np.array(obs),
        "terminal_loads": terminal_loads,
        "depth": depth,
        "deepest_contact": worst,
        "deepest_time": worst_time,
        "assembly": assembly,
        "terminal_depth": -deepest[
            [m.geom(k).id for k in ("target0", "terminal", "target1", "terminal2")]
        ].reshape(2, 2),
        "lid_depth": -deepest[[m.geom(k).id for k, *_ in panels()]].min(),
        "stiffness": stiffness,
        "hz": hz,
        "control": control,
        "shift": shift,
    }
