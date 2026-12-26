"""Shared USD primitives and articulated Panda / Wuji workbench geometry."""

from collections import defaultdict

import numpy as np
import trimesh as tm
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from .hand_pair import hands, node

BLACK = (0.013, 0.019, 0.025)
STEEL = (0.46, 0.52, 0.56)
DARK = (0.054, 0.079, 0.098)
WHITE = (0.853, 0.841, 0.798)
TEAL = (0.009, 0.183, 0.144)
ROOT = "/World"


def verts(x):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x, "f"))


def matrix(r, p):
    a = np.eye(4)
    a[:3, :3] = r.reshape((3, 3))
    a[:3, 3] = p
    return Gf.Matrix4d(a.T.tolist())


def tube(path, radius, n=9):
    z = np.gradient(path, axis=0)
    z /= np.maximum(1.0e-10, np.linalg.norm(z, axis=1))[:, None]
    x = np.zeros_like(z)
    x[0] = np.cross(z[0], np.array([1.0, 0.47, 0.123]))
    for i in range(len(path)):
        if i:
            x[i] = x[i - 1] - z[i] * z[i].dot(x[i - 1])
        x[i] /= np.linalg.norm(x[i]) + 1.0e-10
    y = np.cross(z, x)
    a = (np.arange(n) * 2.0 * np.pi / n).reshape(1, -1, 1)
    p = path[:, None] + radius * (x[:, None] * np.cos(a) + y[:, None] * np.sin(a))
    i = np.arange((len(path) - 1) * n)
    j = np.where(i % n == n - 1, i - n + 1, i + 1)
    return p.reshape(-1, 3), np.vstack((np.c_[i, j, j + n], np.c_[i, j + n, i + n]))


class Workshop:
    def __init__(self, path, n):
        self.s = s = Usd.Stage.CreateNew(str(path))
        UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(s, 1.0)
        s.SetFramesPerSecond(25.0)
        s.SetTimeCodesPerSecond(25.0)
        s.SetStartTimeCode(0)
        s.SetEndTimeCode(n - 1)
        UsdGeom.Xform.Define(s, ROOT)
        self.palette = {}
        self.links = {}
        self.count = 0
        self.buffer = defaultdict(list)
        self.parent = ROOT

    def coat(self, color, finish):
        key = color, finish
        if key in self.palette:
            return self.palette[key]
        name = f"/World/coat{len(self.palette)}"
        mat = UsdShade.Material.Define(self.s, name)
        sh = UsdShade.Shader.Define(self.s, name + "/surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        ty = Sdf.ValueTypeNames
        sh.CreateInput("diffuseColor", ty.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput("metallic", ty.Float).Set(
            {"metal": 0.71, "screen": 0.39, "wire": 0.54}.get(finish, 0.0)
        )
        sh.CreateInput("roughness", ty.Float).Set(
            {"metal": 0.29, "rubber": 0.62, "screen": 0.10, "wire": 0.21}.get(
                finish, 0.385
            )
        )
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        self.palette[key] = mat
        return mat

    def mesh(self, v, f, color, finish="", parent=None, smooth=False):
        self.buffer[parent or self.parent, color, finish, smooth].append(
            (np.asarray(v), np.asarray(f))
        )

    def geo(self, v, f, color, finish, parent, smooth=False):
        self.count += 1
        m = UsdGeom.Mesh.Define(self.s, parent + f"/mesh{self.count}")
        m.CreateDoubleSidedAttr(True)
        m.CreateSubdivisionSchemeAttr("none")
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, "i")))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(f, "i").ravel()))
        if v is not None:
            m.CreatePointsAttr(verts(v))
            if smooth:
                m.SetNormalsInterpolation("vertex")
                m.CreateNormalsAttr(
                    verts(tm.Trimesh(v, f, process=False).vertex_normals)
                )
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(self.coat(color, finish))
        return m

    def flush(self):
        for key, items in self.buffer.items():
            v, f = zip(*items, strict=True)
            off = np.cumsum([0] + [len(a) for a in v[:-1]])
            parent, col, kind, smooth = key
            self.geo(
                np.vstack(v),
                np.vstack([x + k for x, k in zip(f, off, strict=True)]),
                col,
                kind,
                parent,
                smooth,
            )
        self.buffer.clear()

    def box(self, p, h, c=STEEL, kind="metal"):
        obj = tm.creation.box(extents=h)
        self.mesh(obj.vertices + p, obj.faces, c, kind)

    def disk(self, p, r, h, c=STEEL, kind="metal", axis="z", n=36):
        part = tm.creation.cylinder(radius=r, height=h, sections=n)
        v = part.vertices
        if axis == "x":
            v = v[:, [2, 0, 1]]
        if axis == "y":
            v = v[:, [1, 2, 0]]
        self.mesh(v + p, part.faces, c, kind)

    def wire(self, p, r, c):
        self.mesh(*tube(np.asarray(p), r), c, "wire", smooth=True)

    def group(self, m, name):
        self.parent = node(self.s, self.links, m, name)

    def pair(self, m, model, art, bases):
        hands(self.s, m, art, self.mesh, self.links)
        for i, (x, y, _) in enumerate(bases):
            self.parent = ROOT
            self.disk([x, y, 0.002], 0.102, 0.004, DARK)
            for a in np.arange(8) * np.pi / 4:
                self.disk(
                    [x + 0.091 * np.cos(a), y + 0.091 * np.sin(a), 0.005],
                    0.004,
                    0.006,
                    n=6,
                )
            for j in range(9):
                link = f"panda_link{j}"
                self.group(m, f"a{i}_" + link)
                for _, body, v, f, c in model:
                    if body != link:
                        continue
                    masks = np.digitize(c[f].mean((1, 2)), [0.35, 0.64, 0.86])
                    for k, col in enumerate(
                        (BLACK, (0.085, 0.094, 0.112), STEEL, WHITE)
                    ):
                        sel = f[masks == k]
                        if len(sel):
                            ids, idx = np.unique(sel.ravel(), return_inverse=True)
                            self.mesh(
                                v[ids],
                                idx.reshape(-1, 3),
                                col,
                                "metal" if k == 2 else "",
                                smooth=True,
                            )
            self.disk([0.0, 0.0, 0.005], 0.035, 0.012, BLACK, "rubber")
            self.disk([0.0, 0.0, 0.009], 0.036, 0.004, TEAL)
