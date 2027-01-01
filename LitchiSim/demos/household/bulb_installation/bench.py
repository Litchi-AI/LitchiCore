"""Surface finishes and fixed scenery for the electrical test bench, in metres."""

from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
from scipy.interpolate import CubicSpline

from demos.food.lime_slicing.bar import BLACK, LIGHT, STEEL, Counter
from demos.food.lime_slicing.citrus import material
from litchisim.render.ovrtx.workshop import tube


def map_file(folder, name, pixels):
    image = Image.fromarray(np.uint8(np.clip(pixels, 0, 255)))
    image.save(folder / (name + ".png"), compress_level=2)


def worktop(folder, rng):
    """One full-width ESD mat on a phenolic laminate, with a centimetre scale."""
    width, height = 4096, 2760
    y, x = np.ogrid[:height, :width]
    x = (x - width / 2) * (1.84 / width)
    y = (height / 2 - y) * (1.24 / height)
    on_mat = (abs(x) < .466) & (abs(y + .09) < .378)
    base = np.where(on_mat[..., None], [78, 112, 116], [154, 115, 84]).astype('f')
    wear = Image.new("L", (width, height))
    pen = ImageDraw.Draw(wear)
    for i in range(920):
        u, v = rng.normal((2080, 1390), (450, 330))
        angle = rng.normal(.14, .28) if i % 2 else rng.uniform(0, np.pi)
        length = rng.uniform(3, 100)
        pen.line((u, v, u + length*np.cos(angle), v + length*np.sin(angle)),
                 int(rng.uniform(22, 183)), width=1 + (i % 9 == 0))
    for left, top, diameter in ((1510, 1060, 165), (2440, 1420, 134), (2120, 790, 160)):
        pen.arc((left, top, left + diameter, top + diameter), 8, 258, 82, 3)
    marks = np.asarray(wear, 'f') / 255
    dust = rng.standard_normal(marks.shape, dtype='f')
    cloud = noise(rng, wear.size, (50, 34))
    grain = noise(rng, wear.size, (27, 1280))
    base += (3.2*cloud + 5*dust + 26*marks + np.where(on_mat, 0, 5*grain))[..., None]
    surface = Image.fromarray(np.uint8(np.clip(base, 0, 255)))
    pen = ImageDraw.Draw(surface)
    ink = (122, 147, 141)
    pen.rounded_rectangle((1033, 763, 3063, 2390), 18, outline=ink, width=2)
    for j in range(-44, 45):
        u = round(width/2 + j*.01*width/1.84)
        pen.line((u, 765, u, 778 if j % 5 else 792), ink, 2)
        pen.line((u, 2388, u, 2375 if j % 5 else 2361), ink, 2)
    surface.save(folder / "mat.png", compress_level=2)
    map_file(folder, "mat_r", 152 + 13*cloud - 41*marks + 9*dust)
    bump(folder, "mat", .075*dust - .23*marks)


def noise(rng, size, grid):
    field = rng.standard_normal(grid[::-1], dtype='f')
    return np.asarray(Image.fromarray(field).resize(size, Image.Resampling.BICUBIC))


def bump(folder, name, height):
    gy, gx = np.gradient(height)
    n = np.stack((-gx, gy, np.ones_like(gx)), axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    map_file(folder, name + "_n", 127.5 + 127.5*n)


def finishes(folder):
    """Build all maps in the USD output directory. No external texture assets."""
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(187)
    worktop(folder, rng)
    for name, size, color, roughness in [
        ("shell", (2048, 1024), (218, 217, 207), 91),
        ("alloy", (1024, 1024), (224, 161, 84), 62),
        ("abs", (1024, 1024), (211, 210, 202), 108),
        ("rocker", (256, 384), (158, 33, 18), 54),
    ]:
        brushed = name == "alloy"
        fine = rng.standard_normal(size[::-1], dtype='f')
        smear = noise(rng, size, (37, 22))
        grain = noise(rng, size, (9, 870)) if brushed else fine
        # A partial oily fingerprint in the specular lobe, not in the pigment.
        y, x = np.ogrid[:size[1], :size[0]]
        radius = np.hypot((x - 311)*.81, (y - 327)*1.3 + .21*(x-311))
        oil = np.exp(-((radius-60)/58)**2) * np.cos(.88*radius + .75*smear)
        tone = 1.9*smear + (10 if brushed else 3)*grain
        image = Image.fromarray(np.uint8(np.clip(np.float32(color) + tone[..., None], 0, 255)))
        pen = ImageDraw.Draw(image)
        if name == "shell":
            # Pad-printed registration ticks and insulation mark on the moulding.
            for u in [320, 1344]:
                for j in range(-15, 16):
                    x0 = u + j*14
                    pen.line((x0, 170, x0, 186 if j % 5 else 198), (100, 98, 91), 4)
                for r in (21, 11):
                    pen.rectangle((u-r, 779-r, u+r, 779+r), outline=(88, 85, 78), width=3)
        elif name == "rocker":
            pen.ellipse((91, 248, 165, 316), outline=(236, 235, 222), width=12)
        image.save(folder / (name + ".png"), compress_level=2)
        map_file(folder, name + "_r", roughness + 8*smear + 9*fine + 27*oil)
        bump(folder, name, .032*grain + .018*fine)
    # Vertical irradiance through the opal diffuser. The skirt masks the rim.
    t = np.linspace(1, 0, 512, dtype='f')[:, None]
    level = .065 + .935*(1 - np.exp(-2.4*t))
    level = level + .009*rng.standard_normal((512, 512), dtype='f')
    map_file(folder, "opal", level[..., None]*np.array([255, 203, 133]))


def texture(shader, name, file, *, scale=None):
    ty = Sdf.ValueTypeNames
    path = str(shader.GetPath()) + "/" + name
    tex = UsdShade.Shader.Define(shader.GetPrim().GetStage(), path)
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", ty.Asset).Set(Sdf.AssetPath("./finishes/" + file + ".png"))
    tex.CreateInput("sourceColorSpace", ty.Token).Set("raw")
    uv = UsdShade.Shader.Define(shader.GetPrim().GetStage(), path + "/uv")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", ty.Token).Set("st")
    tex.CreateInput("st", ty.Float2).ConnectToSource(uv.CreateOutput("result", ty.Float2))
    if scale:
        tex.CreateInput("scale", ty.Float4).Set(Gf.Vec4f(*scale, 1))
        tex.CreateInput("wrapT", ty.Token).Set("clamp")
        shader.CreateInput(name, ty.Color3f).ConnectToSource(tex.CreateOutput("rgb", ty.Float3))
    else:
        shader.CreateInput(name, ty.Float).ConnectToSource(tex.CreateOutput("r", ty.Float))


class Bench(Counter):
    """Use face-corner UVs without splitting or displacing any contact mesh."""

    def __init__(self, stage, folder):
        super().__init__(SimpleNamespace(s=stage))
        self.light_stage = stage
        self.film_colors = {}
        self.skins = {}
        finishes(folder)
        for name in ("mat", "shell", "abs", "alloy", "rocker"):
            mat = material(self.s, folder, name, .4)
            sh = UsdShade.Shader.Get(self.s, str(mat.GetPath()) + "/surface")
            texture(sh, "roughness", name + "_r")
            if name == "alloy":
                sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(.88)
            self.skins[name] = mat
        opal = self.coat((.32, .255, .157), "porcelain")
        sh = UsdShade.Shader.Get(self.s, str(opal.GetPath()) + "/surface")
        texture(sh, "emissiveColor", "opal", scale=(3.5, 1.95, .79))
        self.skins["opal"] = opal

    def coat(self, color, finish):
        if finish in self.skins:
            return self.skins[finish]
        return super().coat(self.film_colors.get(tuple(color), color), finish)

    def mesh(self, v, f, col=STEEL, finish="steel", parent="/World/Bar", smooth=False):
        mesh = super().mesh(v, f, col, finish, parent, smooth)
        if finish not in self.skins:
            return mesh
        p = np.asarray(v)[f]
        if finish == "mat":
            uv = p[..., :2] / (1.84, 1.24) + .5
        elif finish == "rocker":
            uv = (p[..., :2] - p[..., :2].min(axis=(0, 1))) / (.021, .036)
        elif finish in ("shell", "opal"):
            angle = np.arctan2(p[..., 1], p[..., 0]) / (2*np.pi) + .5
            angle += (np.ptp(angle, axis=1)[:, None] > .5) & (angle < .5)
            z = p[..., 2]
            height = (z-.019)/.0265 if finish == "opal" else z/.10
            uv = np.stack([angle, height], axis=-1)
        else:
            n = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
            axis = np.abs(n).argmax(axis=1)
            dims = np.array([[1, 2], [0, 2], [0, 1]])[axis]
            uv = np.take_along_axis(p, dims[:, None, :], axis=2)
            uv = uv / (.035 if finish == "alloy" else .120) + .5
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        )
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), "f")))
        return mesh


def scenery(b):
    """Window, parts shelf, bench supply and test leads behind the swept volume."""
    # The reverse angles look past the front edge at the opposite cabinets.
    b.box([0, 0, -.854], [5, 5, .05], (.14, .13, .119), "vinyl")
    b.box([0, -2.26, .44], [4, .05, 2.7], (.41, .425, .403), "satin")
    b.box([0, -2.03, .129], [3, .44, .033], (.25, .147, .069), "satin")
    for x in np.linspace(-1.2, 1.2, 6):
        b.box([x, -2.06, -.36], [.475, .402, .934], (.104, .133, .143), "satin")
        for z in (-.015, -.313, -.612):
            b.box([x, -1.849, z], [.461, .022, .29], (.204, .229, .235), "satin")
            b.box([x, -1.82, z+.071], [.188, .032, .014], STEEL, "steel")
    ink = (.036, .042, .044)
    red = (.345, .022, .014)
    b.box([0, .72, .21], [3.2, .08, 2.45], (.22, .24, .24), "satin")
    b.box([0, .652, .6], [1.78, .02, .82], (.73, .78, .82), "satin")
    for x in (-.87, -.47, -.07, .33, .73):
        b.box([x, .628, .6], [.023, .04, .83], LIGHT, "satin")
    b.box([0, .55, .19], [1.8, .18, .024], (.27, .15, .073), "vinyl")
    b.box([0, .48, .175], [1.8, .018, .006], STEEL)
    for col, x in enumerate((-.56, -.45, -.34, -.23)):
        for z in (.0415, .1245):
            b.box([x, .541, z], [.109, .154, .083], ink, "vinyl")
            b.box([x, .461, z], [.102, .01, .075], (.176, .217, .22), "satin")
            b.box([x, .45, z+.009], [.062, .013, .009], STEEL)
            if col != 2 or z < .1:
                b.box([x, .455, z-.012], [.044, .003, .013], (.52, .49, .39), "vinyl")
                for j in range(2):
                    length = .011 + .003*((col + 2*j + int(z*100)) % 6)
                    b.box([x-.017+length/2, .453, z-.010-.004*j],
                          [length, .001, .0011], ink, "vinyl")
    b.box([.25, .526, .086], [.325, .17, .172], LIGHT, "abs")
    b.box([.25, .439, .087], [.315, .008, .16], ink, "rubber")
    b.box([.196, .434, .103], [.165, .004, .09], (.24, .26, .26), "steel")
    b.box([.196, .431, .103], [.156, .004, .081], (.014, .056, .064), "polish")
    for i in range(11):
        b.box([.126+i*.014, .4285, .103], [.00042, .001, .075], (.127, .246, .25), "satin")
    for i in range(6):
        b.box([.196, .4285, .068+i*.014], [.14, .001, .00042], (.127, .246, .25), "satin")
    for x, c in ((.319, red), (.371, BLACK)):
        b.cylinder([x, .426, .116], .019, .022, STEEL, axis=1)
        b.cylinder([x, .411, .116], .016, .015, ink, "satin", axis=1)
        b.box([x+.004, .403, .125], [.0014, .002, .009], LIGHT, "satin")
        b.cylinder([x, .429, .052], .011, .025, c, "rubber", axis=1)
        b.cylinder([x, .403, .052], .006, .038, c, "rubber", axis=1)
    for i in range(7):
        b.cylinder([.125 + .022*i, .431, .032], .006, .013, LIGHT, "satin", axis=1)

    def wire(points, color):
        line = CubicSpline(np.arange(len(points)), points)
        v = line(np.linspace(0, len(points)-1, 180))
        v[:, 2] = np.maximum(.0022, v[:, 2])
        b.mesh(*tube(v, .0022), color, "rubber", smooth=True)

    for j, c in enumerate((red, BLACK)):
        x = .319+.052*j
        # The return lead runs inside the loop without crossing the red cable.
        wire([
            [x, .384, .052], [x, .37, .052], [x, .348, .041],
            [x-.056, .32-.015*j, .004], [.155+.015*j, .34-.020*j, .0022],
            [.102+.027*j, .26+.012*j, .0022], [.25, .24+.015*j, .0022],
            [.40, .275+.019*j, .0022], [.60, .32+.04*j, .0022],
        ], c)
    for x, c in ((-.104, (.18, .037, .019)), (-.039, ink), (.023, (.19,.23,.18))):
        for z in (.003, .055):
            b.cylinder([x,.419,z], .030, .006, ink, "satin")
        b.cylinder([x,.419,.03], .025, .048, c, "satin")
        for z in np.linspace(.009, .050, 16):
            b.cylinder([x, .419, z], .0256, .0017, c, "porcelain", n=36)
        b.cylinder([x,.419,.058], .009, .001, BLACK, "rubber")
