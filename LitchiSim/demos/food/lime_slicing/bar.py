"""Juice bar décor, scale, service pieces and a cut-scored polyethylene board."""

import numpy as np
import trimesh as tm
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation

from .arms import BOARD
from .citrus import material, normals, points, surface

BLACK = (0.022, 0.024, 0.025)
STEEL = (0.42, 0.45, 0.46)
LIGHT = (0.82, 0.84, 0.78)
INK = (0.045, 0.081, 0.067)
ENAMEL = (0.79, 0.755, 0.648)
AQUA = (0.008, 0.275, 0.236)
AMBER = (0.67, 0.298, 0.082)


BOARD_BASE = (229.0, 226.0, 203.0)


def board_map(folder, base=BOARD_BASE):
    rng = np.random.default_rng(23491)
    nx, ny = 1860, 1488
    y, x = np.meshgrid(
        np.linspace(0.169, -0.169, ny, dtype="f"),
        np.linspace(-0.211, 0.211, nx, dtype="f"),
        indexing="ij",
    )

    def bloom(a, b, w, h):
        return np.exp(-(((x - a) / w) ** 2) - ((y - b) / h) ** 2)

    wear = (
        bloom(-0.023, -0.012, 0.095, 0.113) * 0.80
        + bloom(0.052, 0.007, 0.037, 0.062) * 0.25
    )
    score = Image.new("L", (nx, ny))
    draw = ImageDraw.Draw(score)
    for i in range(3400):
        u = rng.normal(nx * 0.5, nx * 0.122)
        v = rng.normal(ny * 0.5, ny * 0.125)
        angle = rng.normal(0.22, 0.28) if i % 4 else rng.uniform(-3.14, 3.14)
        l = rng.uniform(15, 220)
        draw.line(
            [
                (u - l * np.sin(angle), v - l * np.cos(angle)),
                (u + l * np.sin(angle), v + l * np.cos(angle)),
            ],
            fill=int(rng.uniform(63, 250)),
            width=1 if i % 4 else 2,
        )
    lines = np.asarray(score, dtype="f") / 255.0
    color = np.array(base) + np.array([-12.0, -19.0, -74.0]) * wear[..., None]
    color += (-17 * lines + rng.standard_normal(wear.shape) * 3.8)[..., None]
    Image.fromarray(np.clip(color, 0, 255).astype("B")).save(folder / "board.png")
    gy, gx = np.gradient(-0.25 * lines + 0.04 * rng.standard_normal(wear.shape))
    n = np.stack([-gx, gy, np.ones_like(gy)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Image.fromarray(np.clip(127.5 + 127.5 * n, 0, 255).astype("B")).save(
        folder / "board_n.png"
    )


def rounded(width, depth, radius, n=14):
    edge = np.pi / 2
    ang = np.concatenate([np.linspace(i * edge, (i + 1) * edge, n) for i in range(4)])
    sgn = np.repeat([[1, 1], [-1, 1], [-1, -1], [1, -1]], n, 0)
    return (
        sgn * ([width - radius, depth - radius])
        + radius * np.c_[np.cos(ang), np.sin(ang)]
    )


class Counter:
    """Use with a Citrus instance and a horizontal work plane at z=0."""

    def __init__(self, citrus):
        self.s = citrus.s
        self.look = citrus
        self.palette = {}
        self.n = 0

    def coat(self, color, finish):
        key = (tuple(color), finish)
        if key in self.palette:
            return self.palette[key]
        path = f"/World/LimeMaterials/bar{len(self.palette)}"
        mat = UsdShade.Material.Define(self.s, path)
        sh = UsdShade.Shader.Define(self.s, path + "/surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        rough = {
            "satin": 0.58,
            "steel": 0.30,
            "polish": 0.18,
            "vinyl": 0.67,
            "glass": 0.17,
            "rubber": 0.74,
            "porcelain": 0.23,
            "blade": 0.25,
        }.get(finish, 0.49)
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        if finish in ("steel", "polish", "blade"):
            sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(
                0.88 if finish == "polish" else 0.72
            )
        if finish == "glass":
            from litchisim.render.ovrtx.usd import set_mdl_surface

            set_mdl_surface(
                mat,
                path + "/glass",
                "OmniGlass.mdl",
                "OmniGlass",
                {
                    "glass_color": [0.94, 0.98, 1.0],
                    "reflection_color": [1.0, 1.0, 1.0],
                    "thin_walled": True,
                    "depth": 0.0,
                    "glass_ior": 1.5,
                    "frosting_roughness": 0.085,
                },
            )
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        self.palette[key] = mat
        return mat

    def mesh(self, v, f, col=STEEL, finish="steel", parent="/World/Bar", smooth=False):
        self.n += 1
        mesh = UsdGeom.Mesh.Define(self.s, parent + f"/mesh{self.n}")
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, "i")))
        mesh.CreateFaceVertexIndicesAttr(
            Vt.IntArray.FromNumpy(np.asarray(f, "i").ravel())
        )
        mesh.CreatePointsAttr(points(v))
        if smooth:
            mesh.SetNormalsInterpolation("vertex")
            mesh.CreateNormalsAttr(points(normals(v, f)))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self.coat(col, finish))
        return mesh

    def box(self, p, size, col=STEEL, finish="steel", parent="/World/Bar"):
        m = tm.creation.box(extents=size)
        return self.mesh(m.vertices + p, m.faces, col, finish, parent)

    def cylinder(
        self, p, r, h, col=STEEL, finish="steel", parent="/World/Bar", axis=2, n=44
    ):
        m = tm.creation.cylinder(radius=r, height=h, sections=n)
        return self.mesh(
            np.roll(m.vertices, axis - 2, axis=1) + p, m.faces, col, finish, parent
        )

    def lathe(self, p, profile, col=STEEL, finish="steel", parent="/World/Bar"):
        m = tm.creation.revolve(np.array(profile), sections=84)
        return self.mesh(m.vertices + p, m.faces, col, finish, parent, True)

    board_base = BOARD_BASE

    board_edge = ENAMEL

    def board_material(self):
        board_map(self.look.folder, self.board_base)
        return material(self.s, self.look.folder, "board", 0.54)

    def board(self):
        w, h, t = BOARD
        thickness = 2 * t
        outer = rounded(w, h, 0.017)
        center = np.array([-w + 0.017, 0])
        inner = rounded(0.007, 0.056, 0.006) + center
        both = np.vstack([outer, inner])
        f = Delaunay(both).simplices
        f = f[(f < len(outer)).any(1)]
        base = np.c_[both, np.zeros(len(both))]
        mat = self.board_material()
        surface(
            self.s,
            "/World/Bar/Board",
            base,
            f,
            mat,
            both / np.array([2 * w, 2 * h]) + 0.5,
        )
        self.mesh(base - [0, 0, thickness], f[:, ::-1], self.board_edge, "vinyl")
        for ring in (outer, inner[::-1]):
            n = len(ring)
            v = np.vstack(
                [np.c_[ring, np.zeros(n)], np.c_[ring, np.full(n, -thickness)]]
            )
            j = np.arange(n)
            k = (j + 1) % n
            self.mesh(
                v,
                np.vstack([np.c_[j, j + n, k], np.c_[k, j + n, k + n]]),
                self.board_edge,
                "vinyl",
                smooth=True,
            )

    def bowl(self, p, sliced=False):
        self.lathe(
            p,
            [
                (0.0, 0.0),
                (0.061, 0.0),
                (0.067, 0.005),
                (0.100, 0.072),
                (0.108, 0.104),
                (0.107, 0.107),
                (0.102, 0.107),
                (0.095, 0.074),
                (0.062, 0.012),
                (0.053, 0.006),
                (0.0, 0.006),
            ],
            (0.78, 0.8, 0.775),
            "porcelain",
        )
        rng = np.random.default_rng(2945)
        if sliced:
            for j in range(8):
                a = j * np.pi / 4
                pos = np.array(p) + [
                    0.066 * np.cos(a),
                    0.066 * np.sin(a),
                    0.062 + 0.0038 * j,
                ]
                self.look.fruit(
                    "/World/Bar/bowlSeg" + str(j),
                    pos,
                    [0.034, 0.026, 0.026],
                    -0.09,
                    0.09,
                    Rotation.from_euler("zyz", [a, -1.16, a]).as_matrix(),
                    48,
                    2,
                )
            for j in range(4):
                self.look.fruit(
                    "/World/Bar/highSlice" + str(j),
                    np.array(p)
                    + [
                        0.017 * np.cos(j * 1.4),
                        0.018 * np.sin(j * 1.4),
                        0.074 + j * 0.007,
                    ],
                    [0.034, 0.026, 0.026],
                    -0.09,
                    0.09,
                    Rotation.from_euler("y", -np.pi / 2 + 0.055 * j).as_matrix(),
                    48,
                    2,
                )
        else:
            for j in range(6):
                a = j * np.pi / 3
                self.look.fruit(
                    "/World/Bar/bowlLime" + str(j),
                    np.array(p) + [0.061 * np.cos(a), 0.061 * np.sin(a), 0.087],
                    [0.030, 0.028, 0.028],
                    rotation=Rotation.random(random_state=rng).as_matrix(),
                    steps=44,
                    rings=18,
                )
            self.look.fruit(
                "/World/Bar/coreFruit",
                np.array(p) + [0.001, -0.001, 0.096],
                [0.029, 0.027, 0.027],
                rotation=Rotation.random(random_state=rng).as_matrix(),
            )

    def props(self):
        z = -2 * BOARD[2]
        self.bowl([-0.360, 0.040, z])
        self.bowl([-0.594, 0.034, z], True)
        # A scale, drip grate and cup stack frame the active cutting board.
        self.box([-0.358, -0.185, z + 0.014], [0.17, 0.146, 0.028], BLACK, "vinyl")
        self.box([-0.358, -0.17, z + 0.030], [0.164, 0.107, 0.005], STEEL, "steel")
        self.box(
            [-0.358, -0.232, z + 0.0295],
            [0.061, 0.016, 0.001],
            (0.078, 0.138, 0.137),
            "vinyl",
        )
        for s in (-1, 1):
            self.cylinder(
                [-0.358 + 0.058 * s, -0.232, z + 0.030], 0.007, 0.002, INK, "rubber"
            )
        self.box([0.016, -0.251, z + 0.003], [0.217, 0.13, 0.006], STEEL, "polish")
        for i in range(9):
            for j in range(7):
                self.box(
                    [0.016 + 0.023 * (i - 4), -0.251 + 0.016 * (j - 3), z + 0.0061],
                    [0.017, 0.006, 0.0001],
                    BLACK,
                    "rubber",
                )
        self.lathe(
            [0.276, -0.316, z],
            [
                (0.038, 0.0),
                (0.053, 0.0),
                (0.053, 0.042),
                (0.046, 0.045),
                (0.041, 0.043),
                (0.041, 0.007),
                (0.038, 0.002),
            ],
            STEEL,
            "polish",
        )
        for i in range(7):
            self.lathe(
                [0.276, -0.316, z + 0.007 + 0.007 * i],
                [
                    (0.0, 0.0),
                    (0.033, 0.0),
                    (0.048, 0.124),
                    (0.049, 0.125),
                    (0.047, 0.127),
                    (0.046, 0.124),
                    (0.032, 0.002),
                    (0.0, 0.002),
                ],
                LIGHT,
                "porcelain",
            )
        for j in range(3):
            self.lathe(
                [-0.48 + 0.096 * j, 0.29, z],
                [
                    (0, 0),
                    (0.036, 0),
                    (0.039, 0.01),
                    (0.039, 0.135),
                    (0.029, 0.16),
                    (0.016, 0.163),
                    (0.016, 0.18),
                    (0, 0.18),
                ],
                (0.88, 0.89, 0.76),
                "vinyl",
            )
            self.lathe(
                [-0.48 + 0.096 * j, 0.29, z + 0.18],
                [
                    (0, 0),
                    (0.018, 0.0),
                    (0.019, 0.016),
                    (0.008, 0.020),
                    (0.003, 0.048),
                    (0, 0.048),
                ],
                (AQUA, AMBER, INK)[j],
                "vinyl",
            )
        self.box(
            [-0.658, 0.261, z + 0.039],
            [0.16, 0.13, 0.078],
            (0.28, 0.304, 0.312),
            "steel",
        )
        for i in range(27):
            self.box(
                [-0.723 + 0.005 * i, 0.262, z + 0.079],
                [0.004, 0.10, 0.036],
                (0.916, 0.908, 0.843),
                "vinyl",
            )

    def build(self):
        self.box(
            [0.0, 0.0, -0.043], [1.68, 1.58, 0.050], (0.458, 0.478, 0.496), "steel"
        )
        for sign in (-1, 1):
            self.box(
                [0.841 * sign, 0.0, -0.043], [0.002, 1.582, 0.050], STEEL, "polish"
            )
            for side in (-1, 1):
                self.box(
                    [0.78 * sign, 0.736 * side, -0.442],
                    [0.05, 0.05, 0.744],
                    STEEL,
                    "steel",
                )
        self.board()
        self.props()
        # Recessed steel washing tray and slotted drain to the right of the board.
        self.box([0.372, 0.02, -0.013], [0.227, 0.398, 0.010], STEEL, "steel")
        for side in (-1, 1):
            self.box(
                [0.372 + 0.109 * side, 0.02, -0.005],
                [0.009, 0.398, 0.016],
                STEEL,
                "polish",
            )
            self.box(
                [0.372, 0.02 + 0.195 * side, -0.005],
                [0.21, 0.008, 0.016],
                STEEL,
                "polish",
            )
        for i in range(16):
            self.box(
                [0.372, -0.151 + 0.023 * i, -0.005],
                [0.203, 0.006, 0.006],
                (0.35, 0.38, 0.39),
                "steel",
            )
        # Cabinets and floor around the island.
        for i in range(-4, 10):
            for j in range(-4, 10):
                v = 0.118 + 0.008 * ((3 * i + j) % 4)
                self.box(
                    [i * 0.349, j * 0.349, -0.843],
                    [0.347, 0.347, 0.064],
                    (v, v + 0.008, v + 0.010),
                    "vinyl",
                )
        self.box([1.0, 1.0, -0.885], [8.0, 8.0, 0.06], (0.046, 0.052, 0.066), "vinyl")

        for side in (0, 1):

            def rect(x, y, z, w, d, h, color, kind="vinyl", side=side):
                p = [x, y, z]
                size = [w, d, h]
                self.box(
                    p if side else [y, x, z], size if side else [d, w, h], color, kind
                )

            rect(0.0, 2.36, 0.047, 4.8, 0.080, 1.94, (0.62, 0.668, 0.64))
            rect(0.0, 2.10, -0.43, 4.8, 0.44, 0.713, (0.08, 0.118, 0.113))
            rect(0.0, 2.073, -0.052, 4.8, 0.52, 0.050, STEEL, "steel")
            rect(0.0, 2.305, 0.029, 4.8, 0.025, 0.107, STEEL, "steel")
            for door in range(-5, 4):
                x = door * 0.51
                rect(
                    x, 1.864, -0.41, 0.505, 0.024, 0.652, (0.194, 0.273, 0.276), "satin"
                )
                rect(x, 1.841, -0.177, 0.23, 0.022, 0.013, STEEL, "steel")
            for i in range(7):
                x = -0.74 + 0.091 * i
                self.cylinder(
                    [x, 2.015, 0.048] if side else [2.015, x, 0.048],
                    0.035,
                    0.15,
                    (0.70, 0.716, 0.625),
                    "porcelain",
                )
                self.cylinder(
                    [x, 2.015, 0.129] if side else [2.015, x, 0.129],
                    0.036,
                    0.012,
                    BLACK,
                    "rubber",
                )
