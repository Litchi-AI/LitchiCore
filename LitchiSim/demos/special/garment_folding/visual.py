"""Offline OVRTX photography of simulated vertices and measured robot joint angles."""

from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh as tm
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from litchisim.engine.robot.panda_grasp import coupled_pose
from litchisim.render.ovrtx.hand_pair import hands

from .arms import BASE, GRASPS, HEIGHT, INSERT_BASE, PAD, REACH, STROKE, build

STEEL = (0.32, 0.36, 0.39)
BLACK = (0.024, 0.029, 0.040)
WHITE = (0.76, 0.795, 0.82)
PLUM = (0.20, 0.036, 0.083)


def jersey(path):
    """Knit, narrow contrasting stripes, collar tape, cuff and double-needle hem stitching."""
    x = np.linspace(-0.25, 0.25, 1600, dtype="f")[None, :]
    y = np.linspace(0.34, -0.34, 2176, dtype="f")[:, None]
    yy = np.abs(y)
    a = (x + 0.25 + 0.00027 * np.sin(y * 55)) % 0.0115
    pale = np.array([238, 216, 214], dtype="f")
    wine = np.array([107, 41, 77], dtype="f")
    rgb = np.where((a < 0.0047)[..., None], pale, wine)
    binding = np.hypot((x - 0.25) / 0.061, y / 0.0875)
    collar = (binding < 1.13) & (x > 0.172)
    edge = (x < -0.235) | (yy > 0.310)
    rgb[edge] *= 0.91
    rgb[collar] = [0.98 * 125, 44, 83]
    stitch = ((abs(x + 0.237) < 0.00045) | (abs(x + 0.240) < 0.00045)) & (
        y % 0.003 < 0.002
    )
    stitch |= ((abs(yy - 0.315) < 0.00045) | (abs(yy - 0.312) < 0.00045)) & (
        x % 0.003 < 0.002
    )
    stitch |= abs(binding - 1.085) < 0.009
    rgb[stitch] = [0.88 * 242, 0.88 * 222, 0.88 * 215]
    rib = 1.0 + 0.058 * np.cos(y * 4200) + 0.032 * np.sin(x * 5500)
    rib += np.random.default_rng(12).normal(0.0, 0.043, a.shape)
    Image.fromarray(np.clip(rgb * rib[..., None], 0, 255).astype("uint8")).save(path)


def matrix(rotation, p):
    a = np.eye(4)
    a[:3, :3], a[:3, 3] = rotation, p
    return Gf.Matrix4d(a.T.tolist())


def normals(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    n = np.zeros_like(points)
    for j in range(3):
        np.add.at(n, faces[:, j], cross)
    return n / np.maximum(1.0e-12, np.linalg.norm(n, axis=1, keepdims=True))


def array(a):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a, np.float32))


class Studio:
    def __init__(self, file, fps, length):
        self.s = s = Usd.Stage.CreateNew(str(file))
        UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(s, 1)
        s.SetFramesPerSecond(fps)
        s.SetTimeCodesPerSecond(fps)
        s.SetStartTimeCode(0)
        s.SetEndTimeCode(length - 1)
        UsdGeom.Xform.Define(s, "/World")
        self.texture = file.with_name(file.stem + "_jersey.png")
        jersey(self.texture)
        self.palette = {}
        self.count = 0

    def material(self, color, kind):
        if (color, kind) in self.palette:
            return self.palette[color, kind]
        name = f"/World/finish{len(self.palette)}"
        mat = UsdShade.Material.Define(self.s, name)
        sh = UsdShade.Shader.Define(self.s, name + "/surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        ty = Sdf.ValueTypeNames
        base = sh.CreateInput("diffuseColor", ty.Color3f)
        if kind == "jersey":
            uv = UsdShade.Shader.Define(self.s, name + "/coordinates")
            uv.CreateIdAttr("UsdPrimvarReader_float2")
            uv.CreateInput("varname", ty.Token).Set("st")
            uv.CreateOutput("result", ty.Float2)
            paint = UsdShade.Shader.Define(self.s, name + "/knit")
            paint.CreateIdAttr("UsdUVTexture")
            paint.CreateInput("file", ty.Asset).Set(
                Sdf.AssetPath("./" + self.texture.name)
            )
            paint.CreateInput("sourceColorSpace", ty.Token).Set("sRGB")
            paint.CreateInput("st", ty.Float2).ConnectToSource(
                uv.ConnectableAPI(), "result"
            )
            paint.CreateOutput("rgb", ty.Float3)
            base.ConnectToSource(paint.ConnectableAPI(), "rgb")
        else:
            base.Set(Gf.Vec3f(*color))
        rough = {
            "rubber": 0.67,
            "metal": 0.32,
            "jersey": 0.89,
            "fabric": 0.84,
            "enamel": 0.26,
        }
        sh.CreateInput("roughness", ty.Float).Set(rough.get(kind, 0.41))
        if kind == "metal":
            sh.CreateInput("metallic", ty.Float).Set(0.74)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        self.palette[color, kind] = mat
        return mat

    def mesh(self, v, f, color, kind="", parent="/World", uv=None, smooth=False):
        self.count += 1
        mesh = UsdGeom.Mesh.Define(self.s, parent + f"/mesh{self.count}")
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, "i")))
        mesh.CreateFaceVertexIndicesAttr(
            Vt.IntArray.FromNumpy(np.asarray(f, "i").ravel())
        )
        if v is not None:
            mesh.CreatePointsAttr(array(v))
            if smooth:
                mesh.SetNormalsInterpolation("vertex")
                mesh.CreateNormalsAttr(array(normals(v, f)))
        if uv is not None:
            tex = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
            )
            tex.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, "f")))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
            self.material(color, kind)
        )
        return mesh

    def box(self, center, size, color, kind="", parent="/World"):
        box = tm.creation.box(extents=size)
        self.mesh(box.vertices + center, box.faces, color, kind, parent)

    def cylinder(self, center, r, h, color, kind="", parent="/World", sections=40):
        obj = tm.creation.cylinder(radius=r, height=h, sections=sections)
        self.mesh(obj.vertices + center, obj.faces, color, kind, parent)

    def workroom(self):
        mint = (0.378, 0.56, 0.498)
        for i in range(-8, 9):
            for j in range(-6, 7):
                value = 0.177 + 0.006 * ((i * 2 + j) % 3)
                self.box(
                    (i * 0.60, j * 0.60, -0.787),
                    (0.597, 0.597, 0.03),
                    (value, value + 0.012, value + 0.02),
                )
        self.box((0, 0, -0.81), (8, 8, 0.05), (0.07, 0.073, 0.08))
        self.box((-0.12, 0, -0.027), (1.66, 1.52, 0.038), (0.74, 0.78, 0.77))
        self.box((-0.12, 0, -0.004), (1.66, 1.52, 0.008), mint, "enamel")
        for side in [-1, 1]:
            self.box(
                (-0.12, side * 0.760, -0.028), (1.67, 0.005, 0.044), STEEL, "metal"
            )
            self.box(
                (-0.12 + side * 0.83, 0, -0.028), (0.005, 1.52, 0.044), STEEL, "metal"
            )
            for x in (-0.865, 0.625):
                self.box((x, side * 0.68, -0.4), (0.065, 0.065, 0.71), STEEL, "metal")
                self.cylinder((x, side * 0.68, -0.76), 0.047, 0.024, BLACK)
            for x in (
                BASE[0] + GRASPS[0, 0]
                if self.dex
                else (INSERT_BASE if self.insert else BASE)[0],
            ):
                self.box(
                    (x, side * 0.615, 0.002), (0.224, 0.226, 0.004), STEEL, "metal"
                )
                for a in (-0.096, 0.096):
                    for b in (-0.096, 0.096):
                        self.cylinder(
                            (x + a, side * 0.615 + b, 0.005),
                            0.006,
                            0.004,
                            BLACK,
                            "metal",
                            sections=6,
                        )
        # Flush corner marks on the receiving surface and a fine inlaid rule at the table edge.
        for i in range(131):
            depth = 0.018 if i % 10 == 0 else 0.010 if i % 5 == 0 else 0.006
            self.box(
                (-0.77 + 0.01 * i, -0.726 + depth / 2, 0.00008),
                (0.0008, depth, 0.00013),
                (0.08, 0.23, 0.21),
            )
        for i in (-1, 1):
            for j in (-1, 1):
                self.box(
                    (-0.414 + i * 0.186, j * 0.237, 0.00005),
                    (0.055, 0.002, 0.0001),
                    (0.12, 0.34, 0.29),
                )
                self.box(
                    (-0.414 + i * 0.213, j * 0.210, 0.00005),
                    (0.002, 0.056, 0.0001),
                    (0.12, 0.34, 0.29),
                )
        # Finished samples and paper awaiting use stay well clear of the moving garment.
        self.box((0.51, self.stack_y, 0.012), (0.248, 0.352, 0.024), (0.84, 0.82, 0.75))
        for i in range(4):
            self.box(
                (0.51 + 0.0007 * i, self.stack_y - 0.001 * i, 0.0246 + i * 0.0005),
                (0.245, 0.349, 0.00045),
                (0.86, 0.835, 0.76),
            )
        for layer in range(4):
            self.sample(layer)
        self.box((0.499, 0.432, 0.033), (0.292, 0.221, 0.066), (0.44, 0.283, 0.15))
        self.box((0.499, 0.432, 0.069), (0.297, 0.226, 0.008), (0.54, 0.37, 0.22))
        self.box((0.499, 0.432, 0.0734), (0.082, 0.224, 0.0007), (0.59, 0.473, 0.34))
        self.box((0.548, 0.414, 0.074), (0.118, 0.071, 0.0006), (0.82, 0.825, 0.78))
        for i in range(33):
            self.box(
                (0.514 + 0.0022 * i, 0.416, 0.07442),
                (0.00065 * (1 + i % 3), 0.028, 0.00016),
                BLACK,
            )

    def sample(self, layer):
        # Rounded sewn edges and very shallow waviness along the fold.
        u = np.linspace(-1.0, 1.0, 60)
        x, y = np.meshgrid(u, u)
        z = 0.004 * np.sqrt(
            np.maximum(0.0, (1 - x**16) * (1 - y**16))
        ) + 0.00086 * np.cos(y * 11 + x * 4 + layer)
        x, y = (0.111 * x * (1.0 - 0.021 * y**10)), (0.159 * y * (1.0 - 0.023 * x**10))
        n = len(u)
        a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
        f = np.vstack([np.c_[a, a + 1, a + n + 1], np.c_[a, a + n + 1, a + n]])
        center = [
            0.51 + 0.002 * np.sin(2 * layer),
            0.008 + 0.002 * np.cos(layer),
            0.033 + 0.010 * layer,
        ]
        for sign in (1, -1):
            q = np.c_[x.ravel(), y.ravel(), sign * z.ravel()] + center
            self.mesh(
                q,
                f if sign == 1 else f[:, ::-1],
                PLUM,
                "jersey",
                uv=np.c_[x.ravel() * 2 + 0.5, y.ravel() + 0.5],
                smooth=True,
            )

    def robots(self, m, model):
        self.joints, self.needles = {}, []
        if self.dex:
            model, art = model
            hands(self.s, m, art, self.mesh, self.joints)
        for i in range(2):
            for j in range(9):
                link = f"panda_link{j}"
                name = f"a{i}_" + link
                parent = "/World/" + name
                self.joints[m.body(name).id] = UsdGeom.Xform.Define(
                    self.s, parent
                ).AddTransformOp()
                for _, body, v, f, c in model:
                    if body != link:
                        continue
                    # The source atlas distinguishes the polymer covers, exposed metal and seals.
                    tone = c[f].mean((1, 2))
                    masks = np.digitize(tone, [0.35, 0.64, 0.86])
                    for k, color in enumerate(
                        (BLACK, (0.085, 0.094, 0.112), STEEL, WHITE)
                    ):
                        sel = f[masks == k]
                        if not len(sel):
                            continue
                        ids, idx = np.unique(sel.ravel(), return_inverse=True)
                        self.mesh(
                            v[ids],
                            idx.reshape(-1, 3),
                            color,
                            "metal" if k == 2 else "",
                            parent,
                            smooth=True,
                        )
            if self.dex:
                parent = f"/World/tool_body{i}/sole"
                rot = m.site_quat[i]
                basis = UsdGeom.Xform.Define(self.s, parent)
                basis.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
                    Gf.Quatd(float(rot[0]), Gf.Vec3d(*rot[1:]))
                )
                basis.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -HEIGHT))
                self.box((0, 0, 0.109), (0.034, PAD * 2, 0.012), STEEL, "metal", parent)
            else:
                self.cylinder((0, 0, 0.004), 0.041, 0.008, STEEL, "metal", parent)
                self.cylinder((0, 0, 0.014), 0.035, 0.012, BLACK, "rubber", parent)
                self.cylinder(
                    (0, 0, 0.024), 0.0353, 0.006, (0.01, 0.4, 0.34), "enamel", parent
                )
                self.cylinder((0, 0, 0.05), 0.034, 0.047, WHITE, "enamel", parent)
                if self.insert:
                    y = (2 * i - 1) * REACH
                    self.cylinder((0, 0, 0.0865), 0.033, 0.027, STEEL, "metal", parent)
                    self.box(
                        (0, y / 2, 0.106), (0.024, REACH, 0.012), STEEL, "metal", parent
                    )
                    self.box(
                        (0, y / 2, 0.099),
                        (0.011, REACH - 0.008, 0.002),
                        BLACK,
                        "",
                        parent,
                    )
                    self.box(
                        (0, y / 2, 0.098),
                        (0.003, REACH - 0.009, 0.001),
                        (0.04, 0.29, 0.28),
                        "enamel",
                        parent,
                    )
                    parent += "/shoe"
                    UsdGeom.Xform.Define(self.s, parent).AddTranslateOp().Set(
                        Gf.Vec3d(0.0, y, 0.0)
                    )
                    self.box(
                        (0, 0, 0.109), (0.034, PAD * 2, 0.012), STEEL, "metal", parent
                    )
                else:
                    self.cylinder((0, 0, 0.073), 0.034, 0.009, STEEL, "metal", parent)
                    self.box(
                        (0, 0, 0.096), (0.034, 0.086, 0.039), STEEL, "metal", parent
                    )
                    for s in [-1, 1]:
                        self.box(
                            (0.0172 * s, 0, 0.097),
                            (0.002, 0.062, 0.022),
                            BLACK,
                            "",
                            parent,
                        )
                        for h in [-1, 1]:
                            self.box(
                                (0.0179 * s, h * 0.018, 0.097),
                                (0.002, 0.006, 0.016),
                                (0.69, 0.48, 0.18),
                                "metal",
                                parent,
                            )
            span = PAD * 2 if self.insert else 0.086
            self.box((0, 0, 0.119), (0.034, span, 0.012), BLACK, "rubber", parent)
            self.box(
                (0, 0, HEIGHT - 0.001),
                (0.034, span, 0.002),
                (0.37, 0.40, 0.42),
                "metal",
                parent,
            )
            pin = parent + "/pins"
            second = pin + "_inner"
            self.needles.append(
                (
                    UsdGeom.Xform.Define(self.s, pin).AddTranslateOp(),
                    UsdGeom.Xform.Define(self.s, second).AddTranslateOp(),
                )
            )
            for s in (-1, 1):
                for b in np.linspace(
                    -span / 2 + 0.005, span / 2 - 0.005, 17 if self.insert else 9
                ):
                    self.cylinder(
                        (0.009 * s, b, HEIGHT - (0.011 if self.insert else 0.009)),
                        0.00055,
                        0.022 if self.insert else 0.018,
                        STEEL,
                        "metal",
                        second if self.insert and (1 - 2 * i) * b >= -0.011 else pin,
                        sections=8,
                    )

    def camera(self, view, aspect):
        lens = UsdGeom.Camera.Define(self.s, "/World/ReleaseCamera")
        lens.CreateClippingRangeAttr(Gf.Vec2f(0.003, 50.0))
        lens.CreateHorizontalApertureAttr(24.0 * aspect)
        lens.CreateVerticalApertureAttr(24.0)
        if view == "hands":
            lens.CreateFocalLengthAttr(12.0 / np.tan(np.radians(40.0) / 2.0))
            op = lens.AddTransformOp()
            for j, k in enumerate(self.samples):
                if k < 21 or k >= 365:
                    eye, target = (0.76, -1.24, 1.54), (-0.055, 0.0, 0.14)
                elif k < 87:
                    eye, target = (-0.518, -0.166, 0.94), (0.062, 0.0, 0.058)
                elif k < 216:
                    eye, target = (-0.286, -0.089, 1.16), (-0.071, 0.0, 0.048)
                elif k < 265:
                    eye, target = (-0.407, -0.293, 0.512), (0.095, 0.0, 0.104)
                else:
                    eye, target = (-0.863, -0.554, 0.939), (-0.19, 0.0, 0.168)
                op.Set(
                    Gf.Matrix4d()
                    .SetLookAt(
                        Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0)
                    )
                    .GetInverse(),
                    j,
                )
            return
        eye, target, fov = {
            "wide": ((1.43, -0.46, 1.55), (-0.14, 0, 0.15), 38.0),
            "detail": ((-1.17, -0.385, 0.88), (-0.147, 0, 0.066), 35.6),
            "profile": ((-0.15, -0.008, 1.23), (-0.15, 0, 0.06), 40.0),
        }[view]
        if self.insert:
            eye, target, fov = {
                "wide": ((0.72, -1.2, 1.68), (-0.072, 0, 0.146), 40.8),
                "detail": ((-0.412, -0.416, 0.77), (-0.173, 0, 0.070), 56.8),
                "profile": ((-0.189, -0.031, 0.947), (-0.189, 0, 0.045), 51.4),
            }[view]
        lens.CreateFocalLengthAttr(12.0 / np.tan(np.radians(fov) / 2))
        mat = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)
        )
        lens.AddTransformOp().Set(mat.GetInverse())

    def export(self, record, samples, view, aspect):
        self.samples = samples
        self.dex = record["q"].shape[1] > 14
        self.insert = np.any(record["panel"] == 3)
        self.stack_y = -0.408 if self.insert else 0.008
        self.workroom()
        self.camera(view, aspect)
        m, geometry, _ = build(
            float(record.get("dt", 0.002)), self.insert, dex=self.dex
        )
        d = mj.MjData(m)
        self.robots(m, geometry)
        uv = record["uv"] / [0.5, 0.68] + 0.5
        f, groups = record["faces"], record["panel"]
        parts = []

        def surface(mask, color, kind, texture=None):
            if not mask.any():
                return
            ids, idx = np.unique(f[mask].ravel(), return_inverse=True)
            faces = idx.reshape(-1, 3)
            mesh = self.mesh(None, faces, color, kind, uv=texture)
            mesh.SetNormalsInterpolation("vertex")
            parts.append(
                (ids, faces, mesh.CreatePointsAttr(), mesh.CreateNormalsAttr())
            )

        surface(groups < 3, PLUM, "jersey", uv)
        surface(groups == 3, (0.955, 0.955, 0.925), "paper")
        q, x, action = record["q"], record["x"], record["act"]
        # MJ Warp exposes the site transforms used for contact one servo tick before
        # its returned integrated joint angles. Undo that hinge Euler increment for
        # photography so both surfaces are sampled at the exact coupling pose.
        for frame, k in enumerate(samples):
            coupled_pose(m, d, q[k], record["v"][k])
            for idx, op in self.joints.items():
                op.Set(matrix(d.xmat[idx].reshape(3, 3), d.xpos[idx]), frame)
            for i, (front, back) in enumerate(self.needles):
                stroke = max(
                    0.0,
                    min(
                        action[k, 28 + i] * (STROKE if self.insert else 0.013),
                        record["p"][k, i, 2] - 0.0003,
                    ),
                )
                front.Set(Gf.Vec3d(0.0, 0.0, float(stroke)), frame)
                inner = 0.0 if self.insert and record["zone"][k] else float(stroke)
                back.Set(Gf.Vec3d(0.0, 0.0, inner), frame)
            for ids, faces, points, n in parts:
                block = x[k, ids]
                points.Set(array(block), frame)
                n.Set(array(normals(block, faces)), frame)
        self.s.GetRootLayer().Save()


def shoot(
    record,
    output,
    *,
    view="wide",
    samples=None,
    width=1152,
    height=768,
    spp=16,
    python=None,
    device="cuda:0",
    stills=False,
):
    from litchisim.render.ovrtx.stage import render_usd

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if samples is None:
        samples = range(len(record["q"]))
    path = output / (view + ".usdc")
    studio = Studio(path, 25, len(samples))
    studio.export(record, samples, view, width / height)
    return render_usd(
        path,
        output / view,
        start=0,
        end=len(samples) - 1,
        fps=25,
        resolution=(width, height),
        samples=spp,
        denoise=True,
        max_bounces=5,
        python=python,
        device=device,
        write_png=stills,
    )
