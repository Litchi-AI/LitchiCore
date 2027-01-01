"""Workshop view and cutaway of the same recorded padlock trajectory."""

from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh as tm
from pxr import Gf, UsdGeom
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.custom.pin_tumbler import key_cut
from litchisim.engine.robot.panda_grasp import coupled_pose
from litchisim.render.ovrtx.hand_pair import IVORY, shape
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.workshop import (
    BLACK,
    DARK,
    ROOT,
    STEEL,
    TEAL,
    WHITE,
    matrix,
    tube,
    verts,
)

from .blank import BURNISH, blade, bow
from .finishes import DESK, JACKET, Finished, worklight
from .handheld import MOUNT, NECK, SOCKET
from .keyway import ENTRY, LAND, PIN_PITCH, SHEAR, TIP
from .model import (
    AXIS,
    BASE,
    BORE,
    GRIP,
    PITCH,
    RISE,
    SMALL_RISE,
    SMALL_SPAN,
    SMALL_WIRE,
    SPAN,
    THICK,
    TOE,
    TOP,
    WIRE,
    build,
)
from .set_dressing import dress

BRASS = (0.760, 0.515, 0.215)
SATIN = (0.900, 0.665, 0.335)
BRONZE = (0.363, 0.167, 0.038)
NICKEL = (0.700, 0.715, 0.730)
MILLED = (0.470, 0.470, 0.465)
ASH = (0.776, 0.518, 0.276)
GRAIN = (0.633, 0.367, 0.175)
COPPER = (0.713, 0.205, 0.064)
# Soiled hazard tape. Fresh yellow shows as orange clouds in the enamel above it.
TAPE = (0.200, 0.150, 0.055)


def bridge(a, b):
    n = len(a)
    i = np.arange(n)
    j = (i + 1) % n
    return np.vstack([a, b]), np.vstack([np.c_[i, j, j + n], np.c_[i, j + n, i + n]])


def ease(poses, frame):
    """Smoothstep between ``[frame, eye, target]`` keys, held outside their range."""
    for (start, eye, at), (end, next_eye, next_at) in zip(poses, poses[1:]):
        if frame <= end:
            t = max(0.0, (frame - start) / (end - start))
            t = t * t * (3 - 2 * t)
            return (
                (1 - t) * np.asarray(eye) + t * np.asarray(next_eye),
                (1 - t) * np.asarray(at) + t * np.asarray(next_at),
            )
    return poses[-1][1:]


def settle(v, f, c):
    """Paint the dark forearm cover as one part. Its stored tints run ragged over the rim."""
    points, weld = np.unique(v.round(6), axis=0, return_inverse=True)
    ring = weld.ravel()[f]
    edges = np.vstack([ring[:, :2], ring[:, 1:]])
    part = tm.graph.connected_component_labels(edges, node_count=len(points))
    white = c.mean(1) > 0.64
    cover = np.isin(part, part[weld.ravel()[~white]])[ring[:, 0]]
    near = abs(v[f] - [-0.0092, 0.0, -0.1130]) < [0.0070, 1.0, 0.0220]
    lettering = white[f].all(1) & near.all((1, 2))
    tints = c[f]
    tints[cover & ~lettering] = 0.5
    return v[f].reshape(-1, 3), np.arange(f.size).reshape(-1, 3), tints.reshape(-1, 3)


class Padlock(Finished):
    # In on the keyway for the insertion, round to the open side for the shackle, back out.
    shot = [
        [0, (-0.350, -0.155, 0.480), (0.000, -0.055, 0.262)],
        [34, (-0.180, -0.148, 0.385), (-0.022, -0.032, 0.276)],
        [50, (-0.185, -0.146, 0.387), (-0.022, -0.030, 0.276)],
        [90, (-0.280, 0.045, 0.442), (0.000, 0.000, 0.292)],
        [145, (-0.280, 0.045, 0.442), (0.000, 0.000, 0.292)],
        [195, (-0.340, 0.000, 0.452), (0.000, -0.035, 0.284)],
    ]
    # Used covers are darker than the raw robot colours and leave highlight range.
    covers = {WHITE: (0.55, 0.535, 0.49), IVORY: (0.50, 0.50, 0.475)}
    dressing = False

    def mesh(self, v, f, color, finish="", parent=None, smooth=False):
        if self.dressing:
            color = self.covers.get(color, color)
            if color == STEEL and finish == "metal" and smooth:
                color, finish = (0.20, 0.21, 0.22), "satin"
        super().mesh(v, f, color, finish, parent, smooth)

    def pair(self, m, model, art, bases):
        self.dressing = True
        model = [
            (n, body, *(settle(v, f, c) if body == "panda_link5" else (v, f, c)))
            for n, body, v, f, c in model
        ]
        super().pair(m, model, art, bases)
        self.dressing = False

    def bevel(self, p, size, r, c, finish="metal"):
        unit = tm.creation.icosphere(subdivisions=2, radius=r).vertices
        offset = tm.creation.box(extents=np.array(size) - 2 * r).vertices
        part = tm.convex.convex_hull((unit[:, None] + offset).reshape(-1, 3))
        self.mesh(part.vertices + p, part.faces, c, finish, smooth=True)

    def screw(self, p, r=0.0032, axis="z"):
        self.disk(p, r, 0.0009, STEEL, axis=axis)
        off = [0.0, 0.0, 0.00053] if axis == "z" else [0.0, -0.00053, 0.0]
        self.disk(np.add(p, off), r * 0.51, 0.0002, BLACK, "rubber", axis, n=6)

    def desk(self):
        self.parent = ROOT
        slab = tm.creation.box(extents=[*DESK, 0.04])
        v, ends = slab.vertices - [0.0, 0.0, 0.020], abs(slab.face_normals[:, 0]) > 0.5
        self.mesh(v, slab.faces[~ends], (1.0, 1.0, 1.0), "bench")
        self.mesh(v, slab.faces[ends], (1.0, 1.0, 1.0), "endgrain")
        dress(self)
        self.box(
            [-0.35, 0.0, 0.00014], [0.054, 1.32, 0.0002], TAPE, "rubber"
        )
        for y in np.arange(-0.60, 0.648, 0.105):
            v = [
                [-0.377, y - 0.05, 0.0003],
                [-0.323, y, 0.0003],
                [-0.323, y + 0.052, 0.0003],
                [-0.377, y + 0.002, 0.0003],
            ]
            self.mesh(v, [[0, 1, 2], [0, 2, 3]], BLACK, "rubber")
        self.box([0.0, 1.6, 0.66], [4.0, 0.25, 3.0], (0.289, 0.324, 0.350), "rubber")
        self.box([0.0, 1.44, 0.15], [3.8, 0.1, 1.2], (0.116, 0.141, 0.155), "rubber")
        self.box([0.0, 0.0, -0.78], [12.0, 12.0, 0.1], (0.075, 0.089, 0.10), "rubber")
        if self.free:
            return
        self.bevel(
            [0.379, 0.058, 0.006], [0.155, 0.246, 0.012], 0.0054, BLACK, "rubber"
        )
        self.bevel(
            [0.379, 0.058, 0.012],
            [0.148, 0.238, 0.0015],
            0.0006,
            (0.013, 0.031, 0.058),
            "screen",
        )
        self.disk([0.379, 0.173, 0.0129], 0.002, 0.0003)
        self.box(
            [0.379, 0.058, 0.013],
            [0.134, 0.205, 0.0003],
            (0.369, 0.553, 0.689),
            "satin",
        )
        for col in range(2):
            for row in range(6):
                self.box(
                    [0.347 + col * 0.064, 0.138 - row * 0.032, 0.0133],
                    [0.059, 0.027, 0.00015],
                    (0.544, 0.719, 0.804),
                    "satin",
                )
                self.box(
                    [0.347 + col * 0.064, 0.138 - row * 0.032, 0.0135],
                    [0.042, 0.002, 0.00015],
                    TEAL,
                )
        for x, y in [
            (-0.135, 0.11),
            (0.183, 0.11),
            (0.189, -0.171),
            (-0.157, -0.157),
            (-0.157, -0.025),
        ]:
            self.box(
                [x, y, 0.00013], [0.009, 0.009, 0.00018], (0.378, 0.188, 0.101), ""
            )
            self.box(
                [x, y, 0.00026], [0.0068, 0.0068, 0.0001], (0.85, 0.801, 0.726), ""
            )
        self.bevel([-0.035, 0.0, 0.0095], [0.132, 0.086, 0.019], 0.004, DARK)
        self.bevel([-0.035, 0.0, 0.003], [0.133, 0.087, 0.005], 0.002, BLACK, "rubber")
        for x in (-0.091, 0.021):
            for y in (-0.032, 0.032):
                self.screw([x, y, 0.019], 0.004)

    def strip(self, m):
        self.group(m, "strip")
        h = THICK * 0.5
        for j in range(3):
            left, right = [-0.017, 0.019, 0.057][j], [0.019, 0.057, 0.097][j]
            x = j * PITCH
            outer = np.array(
                [
                    [right, 0],
                    [right, 0.017],
                    [x, 0.017],
                    [left, 0.017],
                    [left, 0.0],
                    [left, -0.017],
                    [x, -0.017],
                    [right, -0.017],
                ]
            )

            def loop(xy, z):
                return np.c_[xy, np.full(len(xy), z)]

            a = (np.arange(8) + 0.5) * np.pi / 4
            normals = np.c_[np.cos(a), np.sin(a)] / np.cos(np.pi / 8)
            rim = normals * BORE + [x, 0.0]
            lip = normals * (BORE + 0.0008) + [x, 0.0]
            # Eight flat faces match the octagonal contact aperture.
            for s in [1.0, -1.0]:
                self.mesh(*bridge(loop(outer, s * h), loop(lip, s * h)), ASH)
                self.mesh(
                    *bridge(loop(lip, s * h), loop(rim, s * (h - 0.0008))),
                    (0.846, 0.604, 0.356),
                )
            self.mesh(*bridge(loop(rim, h - 0.0008), loop(rim, -h + 0.0008)), GRAIN)
            self.mesh(*bridge(loop(outer, -h), loop(outer, h)), ASH)
        for z in [-0.0037, -0.0009, 0.0018, 0.0047]:
            for s in [-1.0, 1.0]:
                self.box([0.0405, 0.01703 * s, z], [0.113, 0.00008, 0.00026], GRAIN, "")
        for y in [-0.0147, -0.0124, 0.0117, 0.0142]:
            self.box(
                [0.0405, y, h + 0.000016],
                [0.112, 0.00019, 0.00004],
                (0.708, 0.446, 0.217),
                "",
            )
        self.bevel([GRIP, 0.0, 0.0], [0.108, 0.028, 0.024], 0.0026, ASH, "satin")
        for x in [0.101, 0.200]:
            self.bevel([x, 0.0, 0.0], [0.0028, 0.0281, 0.0241], 0.001, GRAIN, "satin")

    def portable(self, m, cut, offset):
        """Red jacket and end plate, with the keyway opposite the shackle."""
        x = SOCKET[0]
        if cut:
            self.parent = ROOT
            self.bevel([x, 0.009, 0.059], [0.050, 0.008, 0.042], 0.002, BRONZE)
            self.bevel([x, 0.005, 0.059], [0.047, 0.002, 0.040], 0.0009, DARK)
            self.group(m, "plug")
            self.disk([0.0, -0.010, 0.0], 0.0058, 0.024, NICKEL, axis="y")
            self.bevel([0.0, 0.0, 0.004], [0.0026, 0.002, 0.009], 0.0006, SATIN)
            shape(self.mesh, m, m.geom("eccentric").id, self.parent, NICKEL)
            self.group(m, "bolt")
            shape(self.mesh, m, m.geom("follower").id, self.parent, COPPER)
            self.bevel(
                [-0.0384, -0.002, 0.070], [0.0023, 0.0038, 0.015], 0.0007, COPPER
            )
            self.bevel([-0.046, 0, 0.076], [0.016, 0.0036, 0.003], 0.0007, COPPER)
            shape(self.mesh, m, m.geom("dog").id, self.parent, SATIN)
            loop = np.linspace(0.0, 1.0, 180)
            self.return_coil = self.geo(
                None,
                tube(self.return_spring(loop, 0.0), 0.00023)[1],
                NICKEL,
                "wire",
                ROOT,
            ).CreatePointsAttr()
            self.coil = self.geo(
                None, tube(self.spring(loop, 0.0), 0.00035)[1], STEEL, "wire", ROOT
            ).CreatePointsAttr()
        else:
            self.group(m, "housing")
            # The enamel sheet is baked for this jacket, centred on its faces.
            self.parent = "/World/housing/jacket"
            UsdGeom.Xform.Define(self.s, self.parent).AddTranslateOp().Set(
                Gf.Vec3d(x, 0.0, 0.059)
            )
            self.bevel([0.0, 0.0, 0.0], JACKET, 0.0031, (1.0, 1.0, 1.0), "paint")
            self.parent = "/World/housing"
            # Rolled lips, thin stamped cap and two countersunk fasteners.
            for z in (0.0408, 0.0772):
                self.bevel(
                    [x, 0, z],
                    [0.05018, 0.02618, 0.0013],
                    0.0006,
                    (0.40, 0.018, 0.013),
                    "satin",
                )
            self.bevel([x, 0, 0.0381], [0.046, 0.022, 0.00095], 0.00044, BRASS)
            for leg in (TOE, TOE + SMALL_SPAN):
                for rad, h, z, c in [
                    (0.005, 0.00055, 0.080, BRONZE),
                    (0.00445, 0.00045, 0.08042, NICKEL),
                    (0.00355, 0.00023, 0.08069, BLACK),
                ]:
                    self.disk([leg, 0, z], rad, h, c)
                self.disk([leg, 0, 0.03752], 0.0027, 0.0005, SATIN)
                self.disk([leg, 0, 0.03719], 0.0012, 0.00018, BRONZE, n=6)
            for rad, z, h, c in [
                (0.0106, 0.0376, 0.0008, BRONZE),
                (0.0102, 0.03713, 0.00064, NICKEL),
                (0.00935, 0.03665, 0.00064, BLACK),
            ]:
                self.disk([x, 0, z], rad, h, c, n=80)
            self.group(m, "plug")
            # Annular plug face with a recessed slot in the turning frame.
            theta = np.arange(160) * np.pi / 80.0
            rim = np.c_[np.sin(theta), np.cos(theta)]
            length = np.max(np.abs(rim) / [0.0016, 0.005], axis=1)
            inner = rim / length[:, None]

            def plane(xz, y):
                return np.c_[xz[:, 0], np.full(len(xz), y), xz[:, 1]]

            for a, b, c in [
                (plane(rim * 0.00908, -0.0264), plane(rim * 0.00894, ENTRY), SATIN),
                (plane(rim * 0.00894, ENTRY), plane(inner * 1.15, ENTRY), BRASS),
                (plane(inner * 1.15, ENTRY), plane(inner, ENTRY + 0.00026), SATIN),
                (plane(inner, ENTRY + 0.00026), plane(inner, ENTRY + 0.001), DARK),
            ]:
                points, faces = bridge(a, b)
                self.mesh(points, faces, c, "metal")
            self.group(m, "key")
            blade(self, offset, self.neck)
            bow(self, self.neck, coated=True)
        self.shackle(m)

    def lock(self, m, cut, offset):
        if self.free:
            self.portable(m, cut, offset)
            return
        self.parent = ROOT
        if cut:
            self.bevel([-0.035, 0.013, 0.059], [0.1, 0.018, 0.080], 0.004, BRONZE)
            self.bevel(
                [-0.035, 0.004, 0.059],
                [0.094, 0.004, 0.075],
                0.0018,
                (0.087, 0.079, 0.079),
            )
            for x in [-0.078, -0.062]:
                self.box([x, 0.0, 0.060], [0.004, 0.012, 0.078], BRASS)
            self.box([0.011, 0.0, 0.059], [0.004, 0.012, 0.080], BRASS)
            self.box([-0.035, 0.0, 0.022], [0.097, 0.012, 0.006], BRASS)
            self.box([-0.070, 0.0, 0.025], [0.012, 0.012, 0.004], STEEL)
            self.box([-0.059, 0.0, 0.068], [0.003, 0.008, 0.009], BRASS)
            loop = np.linspace(0.0, 1.0, 180)
            self.return_coil = self.geo(
                None,
                tube(self.return_spring(loop, 0.0), 0.00038)[1],
                NICKEL,
                "wire",
                ROOT,
            ).CreatePointsAttr()
            self.coil = self.geo(
                None, tube(self.spring(loop, 0.0), 0.00054)[1], STEEL, "wire", ROOT
            ).CreatePointsAttr()
        else:
            self.bevel([-0.035, 0.0, 0.059], [0.100, 0.044, 0.080], 0.006, BRASS)
            for x in [-0.071, 0.001]:
                for z in [0.031, 0.087]:
                    self.screw([x, -0.022, z], 0.00335, "y")
            for x in [-SPAN, 0.0]:
                self.disk([x, 0.0, TOP], 0.008, 0.00082, BRONZE)
                self.disk([x, 0.0, TOP + 0.00042], 0.0066, 0.00024, NICKEL)
                self.disk([x, 0.0, TOP + 0.0006], 0.0054, 0.0002, BLACK, "rubber")
            for j in range(3):
                self.box(
                    [-0.035, -0.022, 0.081 + 0.0019 * j],
                    [0.026 - 0.004 * j, 0.00044, 0.0008],
                    SATIN,
                )
            for r, y, h, c in [
                (0.018, -0.022, 0.0013, BRONZE),
                (0.017, -0.023, 0.002, SATIN),
                (0.0157, -0.024, 0.001, BRASS),
                (0.0127, -0.0244, 0.0005, BLACK),
            ]:
                self.disk([AXIS[0], y, AXIS[2]], r, h, c, axis="y", n=72)
            for j in range(9):
                a = j * np.pi / 24 - 0.45
                self.disk(
                    [
                        AXIS[0] + 0.0142 * np.sin(a),
                        -0.0246,
                        AXIS[2] + 0.0142 * np.cos(a),
                    ],
                    0.00045,
                    0.00035,
                    BRONZE,
                    axis="y",
                )
        self.group(m, "plug")
        if cut:
            self.disk([0.0, 0.001, 0.0], 0.012, 0.006, NICKEL, axis="y")
            self.bevel([0.0, 0.003, 0.007], [0.005, 0.002, 0.016], 0.0007, SATIN)
            shape(self.mesh, m, m.geom("eccentric").id, self.parent, NICKEL)
            self.disk([0.0, -0.003, 0.0], 0.006, 0.003, DARK, axis="y")
            self.box([0.0, -0.005, 0.004], [0.0013, 0.001, 0.0085], SATIN)
            self.group(m, "bolt")
            shape(self.mesh, m, m.geom("follower").id, self.parent, COPPER)
            self.bevel([-0.0225, 0.0, 0.076], [0.040, 0.008, 0.004], 0.0013, COPPER)
            self.bevel([-0.0046, 0.0, 0.0845], [0.0038, 0.006, 0.020], 0.0013, COPPER)
            self.disk([-0.003, 0.0, TOP - 0.006], 0.0026, 0.0032, COPPER, axis="x")
            shape(self.mesh, m, m.geom("dog").id, self.parent, SATIN)

        else:
            self.disk([0.0, -0.025, 0.0], 0.012, 0.004, NICKEL, axis="y", n=72)
            self.disk([0.0, -0.027, 0.0], 0.0105, 0.0006, BRASS, axis="y")
            self.box([0.0, ENTRY, 0.0], [0.0034, 0.0003, 0.0106], BLACK, "rubber")
            self.box(
                [0.0016, ENTRY - 0.00013, -0.0015], [0.0011, 0.00012, 0.0015], BRONZE
            )
            self.box([0.0, -0.0275, 0.0084], [0.0015, 0.0004, 0.0036], BRONZE)
            self.group(m, "key")
            blade(self, offset, self.neck)
            bow(self, self.neck)
        self.shackle(m)

    def shackle(self, m):
        rise = SMALL_RISE if self.free else RISE
        span = SMALL_SPAN if self.free else SPAN
        wire = SMALL_WIRE if self.free else WIRE
        guide = -0.034 if self.free else -0.063
        self.group(m, "shackle")
        arc = np.linspace(0.0, np.pi, 45)
        path = np.c_[
            span * 0.5 * (np.cos(arc) - 1.0),
            np.zeros_like(arc),
            rise + span * 0.5 * np.sin(arc),
        ]
        path = np.vstack(
            [
                [0.0, 0.0, -0.002],
                [0.0, 0.0, rise - 0.007],
                path,
                [-span, 0.0, rise - 0.007],
                [-span, 0.0, guide],
            ]
        )
        self.mesh(*tube(path, wire, 32), NICKEL, "polish", smooth=True)
        self.disk([-span, 0.0, guide], wire + 0.0002, 0.001, STEEL)
        shape(self.mesh, m, m.geom("stem").id, self.parent, NICKEL)
        # Render the actual ramp that drives the bolt on closure.
        g = m.geom("catch")
        i = m.geom_dataid[g.id]
        v = m.mesh_vert[m.mesh_vertadr[i] : m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        f = m.mesh_face[m.mesh_faceadr[i] : m.mesh_faceadr[i] + m.mesh_facenum[i]]
        v = Rotation.from_quat(g.quat[[1, 2, 3, 0]]).apply(v) + g.pos
        self.mesh(v, f, MILLED, "metal")

    def return_spring(self, t, h):
        a = t * 11 * np.pi
        if self.free:
            return np.c_[
                -0.058 + t * (0.0184 - h),
                -0.0075 + 0.0015 * np.cos(a),
                0.063 + 0.0015 * np.sin(a),
            ]
        return np.c_[
            -0.058 + t * (0.058 - 0.0424 - h),
            0.0026 * np.cos(a),
            0.068 + 0.0026 * np.sin(a),
        ]

    def spring(self, t, h):
        a = t * 12 * np.pi
        if self.free:
            return np.c_[
                TOE + SMALL_SPAN + 0.0026 * np.cos(a),
                0.0026 * np.sin(a),
                0.039 + t * (0.007 + h),
            ]
        return np.c_[
            -SPAN + 0.004 * np.cos(a),
            0.004 * np.sin(a),
            0.027 + t * (TOP - 0.063 + h - 0.027),
        ]

    def keyway(self, m, offset):
        """Lateral section. The bottom pins move with the plug, the drivers stay in the case."""
        self.parent = ROOT
        self.box(AXIS + [-0.023, -0.025, 0.0], [0.006, 0.35, 0.25], DARK, "rubber")
        self.bevel(AXIS + [-0.013, -0.012, 0.002], [0.005, 0.031, 0.057], 0.002, BRONZE)
        self.box(
            AXIS + [-0.0097, -0.0125, 0.003],
            [0.002, 0.029, 0.048],
            (0.054, 0.036, 0.021),
            "rubber",
        )
        self.box(AXIS + [0.0, -0.012, 0.024], [0.005, 0.03, 0.0028], BRASS)
        self.box(AXIS + [-0.004, -0.013, -0.015], [0.013, 0.028, 0.0076], BRASS)
        for j in range(6):
            y = TIP - (j + 0.5) * PIN_PITCH
            self.box(AXIS + [-0.002, y, 0.01665], [0.007, 0.0008, 0.012], SATIN)
        for y in [ENTRY + 0.00085, -0.0045]:
            self.box(AXIS + [-0.002, y, 0.01665], [0.007, 0.0011, 0.012], BRASS)
        self.group(m, "plug")
        self.box([-0.003, -0.014, -0.0078], [0.006, 0.0265, 0.0057], BURNISH)
        self.box([-0.0007, -0.014, -0.0102], [0.002, 0.0265, 0.00045], SATIN)
        for j in range(6):
            y = TIP - (j + 0.5) * PIN_PITCH
            self.box([-0.0018, y, 0.0078], [0.005, 0.0008, 0.00515], BURNISH)
        self.stacks = []
        t = np.linspace(0.0, 1.0, 72)
        for j in range(5):
            y = TIP - (j + 1) * PIN_PITCH
            height = SHEAR - LAND - key_cut(j)
            self.parent = f"/World/plug/follower{j}"
            op = UsdGeom.Xform.Define(self.s, self.parent).AddTranslateOp()
            # Conical tips sit in the narrow flat at the root of each tooth.
            self.disk(
                [0.0, 0.0, (height + 0.00145) * 0.5], 0.00126, height - 0.00145, NICKEL
            )
            cone = tm.creation.cone(radius=0.00126, height=0.0015, sections=32)
            self.mesh(
                cone.vertices * [1.0, -1.0, -1.0] + [0.0, 0.0, 0.0015],
                cone.faces,
                STEEL,
                "metal",
            )
            self.disk([0.0, 0.0, height - 0.000135], 0.00128, 0.00027, STEEL)
            self.parent = f"/World/driver{j}"
            up = UsdGeom.Xform.Define(self.s, self.parent).AddTranslateOp()
            self.disk([0.0, 0.0, 0.00285], 0.00131, 0.0057, COPPER)
            for z in [0.00024, 0.00545]:
                self.disk([0.0, 0.0, z], 0.00133, 0.00032, SATIN)
            coil = self.geo(
                None, tube(self.helix(t, y, SHEAR), 0.00016, 8)[1], NICKEL, "wire", ROOT
            ).CreatePointsAttr()
            self.stacks.append((op, up, coil, y, height))
        self.group(m, "key")
        blade(self, offset, self.neck)
        bow(self, self.neck, coated=self.free)

    @staticmethod
    def helix(u, y, bottom):
        a = u * np.pi * 10.0
        return (
            AXIS
            + np.c_[
                0.00094 * np.cos(a),
                y + 0.00094 * np.sin(a),
                bottom + 0.0057 + u * (0.0226 - bottom - 0.0057),
            ]
        )

    def lift_pins(self, r, k, frame):
        for j, (op, up, coil, y, h) in enumerate(self.stacks):
            z = LAND + float(r["pins"][k, j])
            op.Set(Gf.Vec3d(0.0, y, z), frame)
            up.Set(Gf.Vec3d(*list(AXIS + [0.0, y, z + h])), frame)
            coil.Set(
                verts(
                    tube(self.helix(np.linspace(0.0, 1.0, 72), y, z + h), 0.00016, 8)[0]
                ),
                frame,
            )

    @staticmethod
    def follow(frame):
        """Ease from the keyway to the shackle before the turning wrist blocks it."""
        poses = [
            [0, [-0.28601, -0.1353, 0.45864], [-0.006, -0.062, 0.249]],
            [43, [-0.19099, -0.12662, 0.4346], [-0.018, -0.035, 0.277]],
            [54, [-0.19099, -0.12662, 0.4346], [-0.018, -0.035, 0.277]],
            [78, [-0.0965, -0.01366, 0.48664], [-0.021, 0.001, 0.277]],
            [133, [-0.0965, -0.01366, 0.48664], [-0.021, 0.001, 0.277]],
            [190, [-0.26782, -0.10478, 0.48683], [-0.012, -0.052, 0.264]],
        ]
        return ease(poses, frame)

    def camera(self, idx, view, ratio):
        cam = UsdGeom.Camera.Define(self.s, "/World/ReleaseCamera")
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.002, 30.0))
        cam.CreateHorizontalApertureAttr(24.0 * ratio)
        cam.CreateVerticalApertureAttr(24.0)
        angle = 44.0 if view == "follow" else 33.0
        cam.CreateFocalLengthAttr(12.0 / np.tan(np.radians(angle) / 2.0))
        # An f/11 full-frame lens; the focus follows the keyway during export.
        self.focus = None
        if self.free and view == "service":
            cam.CreateFStopAttr(1100.0)
            self.focus = cam.CreateFocusDistanceAttr()
        op = cam.AddTransformOp()
        self.sight = []
        for j, i in enumerate(idx):
            t = (i + 1) / 25.0
            eye, at = (0.338, -2.02, 1.18), (0.012, -0.117, 0.261)
            if view == "key":
                eye, at = (0.084, -0.044, 0.062), (-0.035, -0.038, 0.059)
            elif self.free and view == "mechanism":
                eye, at = (-0.037, -0.120, 0.083), (-0.035, 0.0, 0.069)
            elif view == "mechanism":
                eye, at = (-0.045, -0.172, 0.091), (-0.035, 0.0, 0.073)
            elif self.free and view == "grip":
                eye, at = (0.222, -0.257, 0.420), (-0.017, -0.004, 0.278)
            elif self.free and view == "follow":
                eye, at = self.follow(i)
            elif self.free and view == "ego":
                eye, at = (-0.410, -0.032, 0.437), (-0.016, -0.033, 0.263)
            elif self.free and view == "service":
                eye, at = ease(self.shot, i)
            elif view == "service":
                # The blade and the bore need different sight lines. The
                # transfer view includes the shackle tip throughout its stroke.
                if t < 0.48 or t >= 10.64:
                    eye, at = (-0.154, -0.443, 0.246), (0.010, -0.012, 0.108)
                elif t < 2.52:
                    eye, at = (-0.196, -0.162, 0.082), (-0.035, -0.047, 0.061)
                elif t < 5.44:
                    eye, at = (0.215, -0.225, 0.224), (-0.006, -0.008, 0.133)
                else:
                    eye, at = (0.104, -0.286, 0.353), (0.020, 0.0, 0.145)
            line = np.subtract(at, eye)
            self.sight.append((np.asarray(eye), line / np.linalg.norm(line)))
            op.Set(
                Gf.Matrix4d()
                .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*at), Gf.Vec3d(0.0, 0.0, 1.0))
                .GetInverse(),
                j,
            )

    def export(self, r, idx, view, ratio):
        if r["q"].shape[1] not in (65, 71):
            raise ValueError("Expected a bench or compact padlock trajectory")
        self.free = r["q"].shape[1] == 71
        self.neck = NECK if self.free else 0.0
        m, (model, art), _ = build(bench=not self.free)
        d = mj.MjData(m)
        cut = view == "mechanism"
        offset = float(r["cut_error"][0])
        if view == "key":
            self.keyway(m, offset)
        else:
            if not cut:
                self.pair(m, model, art, BASE)
            self.desk()
            if not self.free:
                self.strip(m)
            self.lock(m, cut, offset)
        self.camera(idx, view, ratio)
        self.flush()
        for frame, k in enumerate(idx):
            coupled_pose(m, d, r["q"][k], r["v"][k])
            if self.focus:
                i = m.body("housing").id
                keyway = d.xpos[i] + d.xmat[i].reshape(3, 3) @ SOCKET
                eye, line = self.sight[frame]
                self.focus.Set(float((keyway - eye) @ line), frame)
            if self.free and view in ("mechanism", "key"):
                i = m.body("housing").id
                basis = d.xmat[i].reshape(3, 3).copy()
                origin = d.xpos[i].copy()
                if view == "key":
                    # Show the same lateral section in the unturned barrel frame.
                    origin += basis @ (SOCKET - MOUNT @ AXIS)
                    basis = basis @ MOUNT
                d.xmat[:] = (basis.T @ d.xmat.reshape(-1, 3, 3)).reshape(-1, 9)
                d.xpos[:] = (d.xpos - origin) @ basis
            # A change below float32 resolution makes OVRTX restart accumulation forever.
            turn, place = d.xmat.astype("f"), d.xpos.astype("f")
            for link, op in self.links.items():
                op.Set(matrix(turn[link], place[link]), frame)
            if view == "key":
                self.lift_pins(r, k, frame)
            if cut:
                self.return_coil.Set(
                    verts(
                        tube(
                            self.return_spring(
                                np.linspace(0.0, 1.0, 180),
                                d.qpos[62 if self.free else 56],
                            ),
                            0.00038,
                        )[0]
                    ),
                    frame,
                )
                self.coil.Set(
                    verts(
                        tube(
                            self.spring(
                                np.linspace(0.0, 1.0, 180),
                                d.qpos[63 if self.free else 57],
                            ),
                            0.00054,
                        )[0]
                    ),
                    frame,
                )
        self.s.GetRootLayer().Save()


def shoot(
    r,
    output,
    view="service",
    width=1152,
    height=768,
    spp=12,
    python=None,
    device="cuda:0",
    frames=None,
):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    idx = list(range(len(r["q"]))) if frames is None else frames
    path = output / (view + ".usdc")
    Padlock(path, len(idx)).export(r, idx, view, width / height)
    # The section views keep the neutral studio; the bench has its own lights.
    lights = {}
    if view not in ("key", "mechanism"):
        lights["environment"] = worklight(output / (view + "_light.usda"))
        lights["studio_lights"] = False
    return render_usd(
        path,
        output / view,
        start=0,
        end=len(idx) - 1,
        fps=25,
        resolution=(width, height),
        samples=spp,
        denoise=True,
        max_bounces=5,
        python=Path(python) if python else None,
        device=device,
        write_png=frames is not None,
        texture_streaming=False,
        **lights,
    )
