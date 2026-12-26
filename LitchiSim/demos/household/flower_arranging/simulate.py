"""Offline dynamics reference. All loads outside the robot come from contacts."""

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from .botany import organs
from .motion import END, Effort
from .scene import ROSES, M, N, make

# Columns of the normal and world-force recordings. Only the flower being placed.
LT, LF, RT, RF, BASE, SIDE, NEIGHBOUR, TABLE = range(8)


def simulate(hz, young_pa, control, scale=1.0):
    m = make(hz, young_pa, scale)
    d = mj.MjData(m)
    t = np.arange(round(hz * END)) / hz
    drive = Effort(m, t, control)
    d.qpos[:58] = drive.pos[0]
    qpos = np.empty((round(END * 100), m.nq))
    normal = np.zeros((len(t), 8))
    force = np.zeros((len(t), 8, 3))
    poses = np.empty((len(qpos), 3, N + 1, 3))
    local = np.empty_like(poses)
    root = [m.body(f"stem{j}_0").id for j in range(3)]
    weight = m.body_subtreemass[root[0]] * 9.81
    stalk = np.array([[m.body(f"stem{j}_{i}").id for i in range(N)] for j in range(3)])
    # Record blade-tip deflections in the supporting stalk's local frame.
    # Transport or rotation of an otherwise rigid flower gives zero here.
    blades = [(i, b) for i, (_, _, ds) in enumerate(ROSES) for b in organs(i, ds)]
    names = np.array([b.name for i, b in blades])
    parents = np.array([stalk[i, b.section] for i, b in blades])
    ends = np.array([m.body(f"{b.name}_{b.count - 1}").id for i, b in blades])
    tip0 = np.array([b.centres[-1] for i, b in blades]) * M
    offset = tip0 - np.array([b.centres[-2] for i, b in blades]) * M
    flex = np.empty((len(qpos), len(names), 3))
    body_map = np.full(m.nbody, -1, int)
    for k, (_, b) in enumerate(blades):
        for j in range(b.count):
            body_map[m.body(f"{b.name}_{j}").id] = k
    blade_id = body_map[m.geom_bodyid]
    touches = []
    vase = m.body("vase").id
    ids = np.zeros(m.ngeom, int)
    target = np.zeros(m.ngeom, bool)
    robot = np.zeros(m.ngeom, bool)
    for i in range(m.ngeom):
        nm = m.geom(i).name
        body = m.body(m.geom_bodyid[i]).name
        target[i] = m.body_rootid[m.geom_bodyid[i]] == root[0]
        if body.startswith(("left_", "right_")):
            robot[i] = True
            ids[i] = (LT if body.startswith("left_") else RT) + int("thumb" not in body)
        elif body == "vase":
            ids[i] = BASE if nm == "floor" else SIDE
        elif nm == "table":
            ids[i] = TABLE
        else:
            ids[i] = NEIGHBOUR
    depth = 0.0
    unwanted = 0.0
    cf = np.empty(6)
    for i in range(len(t)):
        mjcf.kinematics(m, d)
        drive.apply(m, d, i)
        if i % (hz // 100) == 0:
            j = i // (hz // 100)
            qpos[j] = d.qpos
            tip = d.xpos[ends] + np.einsum(
                "nij,nj->ni", d.xmat[ends].reshape(-1, 3, 3), offset
            )
            flex[j] = (
                np.einsum(
                    "ni,nij->nj",
                    tip - d.xpos[parents],
                    d.xmat[parents].reshape(-1, 3, 3),
                )
                - tip0
            )
            poses[j, :, :N] = d.xpos[stalk]
            for k in range(3):
                poses[j, k, N] = d.geom(f"head{k}").xpos
            local[j] = (poses[j] - d.xpos[vase]) @ d.xmat[vase].reshape(3, 3)
        mjcf.advance(m, d)
        for ci, c in enumerate(d.contact):
            a, b = c.geom
            depth = max(depth, -c.dist)
            if blade_id[a] >= 0 or blade_id[b] >= 0:
                mjcf.contact_force(m, d, ci, cf)
                if cf[0] > 1.0e-8:
                    # Native world force on the second geom, in newtons.
                    touches.append(
                        [
                            i,
                            blade_id[a],
                            blade_id[b],
                            a,
                            b,
                            cf[0],
                            -c.dist,
                            *c.pos,
                            *(cf[:3] @ c.frame.reshape(3, 3)),
                        ]
                    )
            if target[a] != target[b]:
                label = ids[b if target[a] else a]
                mjcf.contact_force(m, d, ci, cf)
                normal[i, label] += cf[0]
                force[i, label] += (-1 if target[a] else 1) * (
                    cf[:3] @ c.frame.reshape(3, 3)
                )
            elif robot[a] or robot[b]:
                mjcf.contact_force(m, d, ci, cf)
                unwanted = max(unwanted, cf[0])
        if np.any(d.qfrc_applied[58:]) or np.any(d.xfrc_applied):
            raise RuntimeError("Unexpected object effort")
    if np.any(d.warning.number):
        raise RuntimeError(str(d.warning.number))
    return {
        "qpos": qpos,
        "blades": names,
        "flex": flex,
        "touches": np.array(touches, dtype=float).reshape(-1, 13),
        "scale": scale,
        "world": poses,
        "local": local,
        "normal": normal,
        "force": force,
        "weight": weight,
        "depth": depth,
        "other": unwanted,
        "hz": hz,
        "young_pa": young_pa,
        "control": control,
    }
