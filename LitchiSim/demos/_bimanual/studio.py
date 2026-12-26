"""Cycles geometry and cameras shared by the dual-arm tasks."""

import bpy
import numpy as np
from mathutils import Matrix

from demos._bimanual import visual as vv
from demos._bimanual.visual import camera, cyl, light, mat, mesh, metal, rubber, stage


def setup_robot(d, wood=False):
    global hands
    stage(0, wood)
    light((0, 690, 910), (0, 0, 160), 650, 18, "fff1dc", 0.72)
    light((-780, -510, 840), (0, -180, 200), 800, 9, "d1e7ff")
    light((720, -340, 640), (80, 0, 170), 460, 9, "fafffe")
    vv.sc.world.node_tree.nodes["Background"].inputs[0].default_value = (
        0.38,
        0.45,
        0.52,
        1,
    )
    graphite = mat("graphite", "262c33", 0.4, 0.27)
    cap = mat("ceramic shell", "dee5ea", 0.33, 0.21)
    base = mat("base", "363e48", 0.37, 0.53)
    skin = mat("pad", "71808c", 0.56)
    raw = np.load("robot.npz")
    hands = []
    links = np.load("arms.npz")
    colorLED = mat("indicator", "479fff", 0.16, 0.24)
    first = d["gn"].tolist().index("left_fr3v2_link0_geom")
    for j in range(70):
        idx = first + j
        name = d["gn"][idx]
        k = j % 35
        color = (
            cap
            if k in (0, 1, 2, 3, 4, 5, 6)
            else (base if k in (7, 8) or name.endswith(("_MC", "_MP")) else graphite)
        )
        if "elastomer" in name:
            color = skin
        if k < 8:
            idx = d["names"].tolist().index(name[:-5])
            ob = mesh(links["v" + str(k)], links["f" + str(k)], cap, name=name)
            for col1 in [rubber, colorLED, metal]:
                ob.data.materials.append(col1)
            ob.data.polygons.foreach_set("material_index", links["c" + str(k)])
            ob.rotation_mode = "QUATERNION"
            hands.append((ob, -idx))
            continue
        ob = mesh(raw["v" + str(j)], raw["f" + str(j)], color, name=name)
        ob.rotation_mode = "QUATERNION"
        hands.append((ob, idx))
    for i in [-1, 1]:
        origin = (
            d["pos"][
                0,
                d["names"]
                .tolist()
                .index(("left" if i == -1 else "right") + "_fr3v2_link0"),
            ]
            * 1000
        )
        cyl((*origin[:2], -1), (*origin[:2], 6), 98, base, 64, 2)


def pose_robot(d, i):
    for ob, j in hands:
        if j < 0:
            ob.location = d["pos"][i, -j] * 1000
            ob.rotation_quaternion = Matrix(d["mat"][i, -j]).to_quaternion()
            continue
        ob.location = d["geom"][i, j] * 1000
        ob.rotation_quaternion = Matrix(d["rot"][i, j]).to_quaternion()


def get(d, i, name):
    j = d["names"].tolist().index(name)
    return d["pos"][i, j] * 1000, d["mat"][i, j]


class frame:
    def __init__(self, d, i, name):
        self.p, self.M = get(d, i, name)

    def __enter__(self):
        self.objs = set(bpy.data.objects)
        return self

    def __exit__(self, *e):
        for ob in set(bpy.data.objects) - self.objs:
            ob.location = self.p + self.M @ np.array(ob.location)
            M = Matrix(self.M) @ ob.matrix_basis.to_3x3()
            ob.rotation_mode = "QUATERNION"
            ob.rotation_quaternion = M.to_quaternion()


def view(p, delta, span):
    if vv.wide_view:
        camera((220, 1830, 1140), (0, -91, 269), 1660, False)
    else:
        camera(np.array(p) + np.array(delta), p, span, False)
