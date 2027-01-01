"""Seeded surface maps, part-frame UVs and work light for the workshop render."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt
from scipy import fft

from litchisim.render.ovrtx.film import area_light
from litchisim.render.ovrtx.mesh_normals import compute_facevarying_crease_normals
from litchisim.render.ovrtx.workshop import Workshop, verts

TY = Sdf.ValueTypeNames
DESK = 1.714, 1.35
MAT = 0.60, 0.84
# Red jacket: the three projected face pairs sit side by side in one 80 mm sheet.
JACKET = np.array([0.050, 0.026, 0.042])
SHEET = 0.080
CELLS = {0: ((1, 2), (0.066, 0.023)), 1: ((0, 2), (0.027, 0.023)), 2: ((0, 1), (0.027, 0.061))}


def noise(rng, shape, sigma):
    """Unit-variance periodic noise, blurred by ``sigma`` pixels on each axis."""
    field = fft.rfft2(rng.standard_normal(shape, dtype="f"), workers=-1)
    rows, cols = np.broadcast_to(sigma, 2)
    down, across = fft.fftfreq(shape[0]), fft.rfftfreq(shape[1])
    field *= np.exp(-2.0 * (np.pi * rows * down) ** 2).astype("f")[:, None]
    field *= np.exp(-2.0 * (np.pi * cols * across) ** 2).astype("f")
    field[0, 0] = 0.0
    out = fft.irfft2(field, shape, workers=-1)
    return out / out.std()


def scratches(rng, n, count, length, lean=np.pi, width=1):
    img = Image.new("L", (n, n))
    pen = ImageDraw.Draw(img)
    for x, y, a, s, shade in rng.uniform([0, 0, -lean, 0.1, 40], [n, n, lean, 1, 255], (count, 5)):
        dx, dy = 0.5 * s * length * np.array([np.cos(a), np.sin(a)])
        pen.line([x - dx, y - dy, x + dx, y + dy], fill=int(shade), width=width)
    return np.asarray(img, "f") / 255.0


def grid(n, span):
    """Texture coordinates in metres. Row zero is the top of the image, ``v = 1``."""
    t = (np.arange(n, dtype="f") + 0.5) / n
    return np.meshgrid(t * span[0], (1.0 - t) * span[1])


def bench(rng):
    """Edge-glued maple staves along x with wear, oil and swarf stains."""
    n = 4096
    x, y = grid(n, DESK)
    stave = np.floor(y / 0.075).astype(int)
    shift = rng.uniform(0.0, 0.8, 40)[stave]
    along = (x + shift) % 0.62
    block = np.floor((x + shift) / 0.62).astype(int) + 5 * stave
    pick = rng.uniform(-1.0, 1.0, (4, 200))[:, block]
    # Rings of a log whose pith lies below each block and drifts along the board.
    across = (y % 0.075) - 0.0375 + 0.045 * pick[0] + 0.0035 * noise(rng, (n, n), (30, 260))
    depth = 0.035 + 0.02 * pick[1] + 0.05 * pick[2] * along
    ring = np.hypot(across, depth) / 0.0042 % 1.0
    late = ring**5 * (1.0 - np.clip((ring - 0.93) / 0.07, 0.0, 1.0))
    fibre = noise(rng, (n, n), (0.8, 45))
    fleck = np.clip(noise(rng, (n, n), (1.0, 9)) - 2.0, 0.0, 1.0)
    tone = 1.0 + 0.16 * pick[3] - 0.30 * late + 0.055 * fibre - 0.22 * fleck
    joint = np.minimum(y % 0.075, 0.075 - y % 0.075) < 0.00035
    joint |= along < 0.0005
    oil = np.clip(noise(rng, (n, n), 95) - 0.8, 0.0, 1.4) / 1.4
    drip = np.clip(3.0 * noise(rng, (n, n), (6, 5)) - 10.0, 0.0, 1.0)
    grime = 0.5 + 0.5 * np.tanh(noise(rng, (n, n), (60, 150)))
    cut = scratches(rng, n, 900, 260) + scratches(rng, n, 60, 900, 0.5, 2)
    cup = np.zeros((n, n), "f")
    for cx, cy, r in ((0.98, 0.98, 0.041), (1.22, 0.30, 0.036), (1.03, 0.94, 0.041)):
        cup += np.exp(-(((np.hypot(x - cx, y - cy) - r) / 0.0014) ** 2))
    ringed = np.clip(cup, 0.0, 1.0) * (grime + 0.2)
    tone *= (1.0 - 0.42 * grime - 0.45 * oil) * (1.0 - 0.4 * drip) * (1.0 - 0.3 * ringed)
    tone = np.where(joint, 0.35 * tone, tone) * (1.0 + 0.24 * cut * (1.0 - oil))
    albedo = tone[..., None] * (0.262, 0.183, 0.116)
    height = 1e-5 * fibre - 5e-5 * late - 9e-5 * cut - 1.6e-4 * joint
    rough = 0.50 + 0.12 * grime - 0.19 * oil - 0.10 * drip + 0.05 * fibre + 0.08 * cut
    return albedo, height, rough, None, DESK[0] / n


def endgrain(rng):
    n = 1024
    x, y = grid(n, (0.30, 0.30))
    pick = rng.uniform(-1.0, 1.0, (2, 8))[:, (x / 0.075).astype(int)]
    ring = np.hypot(x % 0.075 - 0.0375 + 0.04 * pick[0], y % 0.04 + 0.05) / 0.0042 % 1.0
    tone = 0.72 + 0.1 * pick[1] - 0.3 * ring**4 + 0.07 * noise(rng, (n, n), 1.2)
    return tone[..., None] * (0.27, 0.175, 0.10), 4e-5 * ring, 0.72 + 0 * x, None, 0.30 / n


def paint(rng):
    """Baked enamel with orange peel, handling marks and bare steel at the edges."""
    n = 3072
    x, y = grid(n, (SHEET, SHEET))
    edge = np.ones((n, n), "f")
    for axes, centre in CELLS.values():
        half = 0.5 * JACKET[list(axes)]
        inside = np.minimum(half[0] - abs(x - centre[0]), half[1] - abs(y - centre[1]))
        edge = np.where(inside > -0.001, abs(inside - 0.0008), edge)
    peel = noise(rng, (n, n), 13)
    coarse, fine = noise(rng, (n, n), 42), noise(rng, (n, n), 6)
    # Knocks gather on some stretches of the edges and leave others whole.
    knock = 1.9 + 0.9 * np.tanh(noise(rng, (n, n), 190))
    chip = knock * np.exp(-((edge / 0.00075) ** 2)) + 0.62 * coarse + 0.40 * fine
    bare = np.clip(5.0 * (chip - 2.45), 0.0, 1.0)
    halo = np.clip(2.5 * (chip - 2.05), 0.0, 1.0) * (1.0 - bare)
    rub = scratches(rng, n, 130, 420, 0.5) * np.clip(coarse + 0.4, 0, 1)
    prints = np.zeros((n, n), "f")
    for cx, cy, a in rng.uniform([0.004, 0.004, 0], [0.076, 0.074, np.pi], (11, 3)):
        u = (x - cx) * np.cos(a) + (y - cy) * np.sin(a)
        v = (y - cy) * np.cos(a) - (x - cx) * np.sin(a)
        pad = np.clip(1.6 - 1.6 * np.hypot(u / 0.0058, v / 0.0078), 0.0, 1.0)
        ridge = np.sin(2 * np.pi * (np.hypot(u, 0.7 * v + 0.002) / 0.00048) + 0.8 * coarse)
        prints = np.maximum(prints, pad * (0.62 + 0.38 * ridge))
    dust = np.clip(noise(rng, (n, n), 75), 0.0, 1.5)
    red = np.array([0.43, 0.017, 0.013]) * (1.0 + 0.04 * coarse[..., None])
    red = red + (rub * 0.13 + dust * 0.003 + prints * 0.005)[..., None] * (1.0, 0.75, 0.6)
    red = red * (1.0 - 0.45 * halo[..., None])
    steel = np.array([0.40, 0.385, 0.365]) * (1.0 + 0.12 * fine[..., None])
    albedo = red + bare[..., None] * (steel - red)
    height = 2.6e-6 * peel - 4.5e-5 * bare - 5e-6 * rub
    rough = 0.20 + 0.24 * prints + 0.05 * dust + 0.22 * rub + 0.20 * bare + 0.12 * halo
    return albedo, height, rough, bare, SHEET / n


def metal(rng):
    """Drawn and handled metal, tinted by the part colour."""
    n = 2048
    line = noise(rng, (n, n), (0.7, 70))
    stain = np.clip(noise(rng, (n, n), 55), -2, 2)
    cut = scratches(rng, n, 1500, 190, 0.5)
    tone = 0.90 + 0.035 * line + 0.05 * stain - 0.10 * np.clip(noise(rng, (n, n), 14) - 1.5, 0, 1)
    rough = 0.285 + 0.035 * line + 0.065 * stain + 0.16 * cut
    return tone, 5e-7 * line - 2.5e-6 * cut, rough, None, 0.096 / n


def shell(rng):
    """Moulded and painted robot covers that have been used at a bench."""
    n = 2048
    smudge = np.clip(noise(rng, (n, n), 70) - 0.15, 0.0, 1.8)
    speck = np.clip(noise(rng, (n, n), 2.2) - 3.1, 0.0, 0.5) * 2
    cut = scratches(rng, n, 220, 130)
    tone = 0.98 - 0.18 * smudge - 0.45 * speck - 0.20 * cut
    rough = 0.36 + 0.13 * smudge + 0.03 * noise(rng, (n, n), 24) + 0.14 * cut
    return tone, 1.3e-6 * noise(rng, (n, n), 3.5) - 4e-6 * cut, rough, None, 0.24 / n


def rubber(rng):
    n = 1024
    grain = noise(rng, (n, n), 1.7)
    dust = np.clip(noise(rng, (n, n), 40), -1, 2)
    return 0.92 + 0.10 * dust + 0.05 * grain, 6e-6 * grain, 0.66 + 0.05 * dust, None, 0.05 / n


def plaster(rng):
    n = 2048
    patch, fine = noise(rng, (n, n), 130), noise(rng, (n, n), 2.0)
    trowel = noise(rng, (n, n), (7, 40))
    crack = np.clip(1.0 - abs(noise(rng, (n, n), 60)) * 90, 0, 1) * (patch > 0.9)
    tone = 0.86 + 0.06 * patch + 0.02 * fine + 0.03 * trowel - 0.3 * crack
    return tone, 1.1e-4 * trowel + 3e-5 * fine, 0.82 + 0.03 * patch, None, 1.2 / n


def mat(rng):
    """Pebbled rubber bench mat with knife cuts, short gouges, filings and small oil spots."""
    n = 4096
    x, y = grid(n, MAT)
    grain, pebble = noise(rng, (n, n), 1.2), noise(rng, (n, n), (3.4, 4.8))
    middle = np.exp(-(((x - 0.30) / 0.17) ** 2) - ((y - 0.42) / 0.24) ** 2)
    worn = np.clip(0.5 * middle + 0.10 * noise(rng, (n, n), 240), 0.0, 1.0)
    cut = scratches(rng, n, 520, 620, width=2) + 0.8 * scratches(rng, n, 90, 1500, 0.4, 3)
    nick = scratches(rng, n, 1500, 46, width=4) * np.clip(pebble + 0.9, 0.0, 1.0)
    oil = np.clip(noise(rng, (n, n), 34) - 2.5, 0.0, 0.6) / 0.6
    dust = np.clip(2.2 * noise(rng, (n, n), (2.6, 3.6)) - 6.4, 0.0, 1.0)
    swarf = scratches(rng, n, 1100, 17, width=5)
    tone = 1.0 + 0.09 * grain + 0.17 * pebble + 0.35 * worn - 0.45 * oil
    tone += 2.0 * cut + 0.9 * nick + 1.5 * dust
    albedo = tone[..., None] * (0.056, 0.068, 0.070) + swarf[..., None] * (0.26, 0.245, 0.21)
    height = 6e-6 * grain + 2.6e-5 * pebble - 1.1e-4 * np.clip(cut + 0.6 * nick, 0, 1)
    rough = 0.78 + 0.05 * worn - 0.14 * oil + 0.03 * pebble
    return albedo, height, rough, None, MAT[0] / n


def pegboard(rng):
    """Painted hardboard with quarter-inch holes on a one-inch pitch, eight to a tile."""
    n = 2048
    x, y = grid(n, (0.2032, 0.2032))
    r = np.hypot(x % 0.0254 - 0.0127, y % 0.0254 - 0.0127)
    hole = np.clip((0.0032 - r) / 0.0002, 0.0, 1.0)
    worn = np.clip((0.0047 - r) / 0.0015, 0.0, 1.0) * np.clip(noise(rng, (n, n), 50), 0, 1)
    tone = 0.92 + 0.05 * noise(rng, (n, n), 90) + 0.03 * noise(rng, (n, n), 2) + 0.5 * worn
    height = -7e-4 * hole + 1.3e-5 * noise(rng, (n, n), 4)
    return tone * (1.0 - 0.96 * hole), height, 0.58 + 0.3 * hole, None, 0.2032 / n


# Finish: map, tile in metres, metallic, roughness scale.
SPECS = {
    "metal": (metal, 0.096, 1.0, 1.0),
    "polish": (metal, 0.096, 1.0, 0.62),
    "satin": (shell, 0.24, 0.0, 0.92),
    "": (shell, 0.24, 0.0, 1.0),
    "rubber": (rubber, 0.05, 0.0, 1.0),
    "paint": (paint, SHEET, 0.0, 1.0),
    "bench": (bench, DESK, 0.0, 1.0),
    "endgrain": (endgrain, 0.30, 0.0, 1.0),
    "mat": (mat, MAT, 0.0, 1.0),
    "plaster": (plaster, 1.2, 0.0, 1.0),
    "pegboard": (pegboard, 0.2032, 0.0, 1.0),
}


def projected(v, f, finish):
    """Dominant-axis UVs in the part frame, so the pattern travels with the part."""
    tri = np.asarray(v, float)[np.asarray(f)]
    axis = np.argmax(abs(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])), axis=1)
    uv = np.empty((len(tri), 3, 2))
    for k, (axes, centre) in CELLS.items():
        uv[axis == k] = tri[axis == k][..., list(axes)]
        if finish == "paint":
            uv[axis == k] += centre
    if finish in ("bench", "mat"):
        uv += np.multiply(SPECS[finish][1], 0.5)
    return uv / SPECS[finish][1]


class Finished(Workshop):
    """Workshop parts with metre-scaled maps written beside the exported stage."""

    def __init__(self, path, n):
        super().__init__(path, n)
        self.folder = Path(path).with_name(Path(path).stem + "_maps")
        self.sheets = {}

    def sheet(self, finish):
        make = SPECS[finish][0]
        if make in self.sheets:
            return self.sheets[make]
        name = make.__name__
        albedo, height, rough, bare, pitch = make(np.random.default_rng(503))
        # USD measures v upwards while image rows run down.
        down, right = np.gradient(height, pitch)
        normal = np.dstack([-right, down, np.ones_like(right)])
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        linear = np.clip(albedo, 0.0, 1.0)
        srgb = np.where(linear < 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
        maps = {"diffuseColor": srgb, "normal": 0.5 + 0.5 * normal, "roughness": rough}
        if bare is not None:
            maps["metallic"] = bare
        self.folder.mkdir(parents=True, exist_ok=True)
        for channel, data in maps.items():
            data = (np.clip(data, 0.0, 1.0) * 255.0 + 0.5).astype("u1")
            Image.fromarray(data).convert("RGB").save(
                self.folder / f"{name}_{channel}.png", compress_level=1
            )
        self.sheets[make] = name, list(maps)
        return self.sheets[make]

    def coat(self, color, finish):
        fresh = (color, finish) not in self.palette
        mat = super().coat(color, finish)
        if not fresh or finish not in SPECS:
            return mat
        _, _, metallic, gloss = SPECS[finish]
        name, channels = self.sheet(finish)
        root = mat.GetPath()
        surface = UsdShade.Shader.Get(self.s, root.AppendChild("surface"))
        surface.GetInput("metallic").Set(metallic)
        if finish == "paint":
            surface.CreateInput("clearcoat", TY.Float).Set(0.35)
            surface.CreateInput("clearcoatRoughness", TY.Float).Set(0.09)
        reader = UsdShade.Shader.Define(self.s, root.AppendChild("uv"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", TY.Token).Set("st")
        reader.CreateOutput("result", TY.Float2)
        for channel in channels:
            tex = UsdShade.Shader.Define(self.s, root.AppendChild(channel))
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", TY.Asset).Set(
                Sdf.AssetPath(f"./{self.folder.name}/{name}_{channel}.png")
            )
            tex.CreateInput("sourceColorSpace", TY.Token).Set(
                "sRGB" if channel == "diffuseColor" else "raw"
            )
            for wrap in ("wrapS", "wrapT"):
                tex.CreateInput(wrap, TY.Token).Set("repeat")
            tex.CreateInput("st", TY.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
            scale, bias = Gf.Vec4f(1.0), Gf.Vec4f(0.0)
            if channel == "diffuseColor":
                scale = Gf.Vec4f(*color, 1.0)
            elif channel == "normal":
                scale, bias = Gf.Vec4f(2, 2, 2, 1), Gf.Vec4f(-1, -1, -1, 0)
            elif channel == "roughness":
                scale = Gf.Vec4f(gloss, gloss, gloss, 1.0)
            tex.CreateInput("scale", TY.Float4).Set(scale)
            tex.CreateInput("bias", TY.Float4).Set(bias)
            vector = channel in ("diffuseColor", "normal")
            tex.CreateOutput("rgb" if vector else "r", TY.Float3 if vector else TY.Float)
            kind = {"diffuseColor": TY.Color3f, "normal": TY.Normal3f}.get(channel, TY.Float)
            surface.CreateInput(channel, kind).ConnectToSource(
                tex.ConnectableAPI(), "rgb" if vector else "r"
            )
        return mat

    def geo(self, v, f, color, finish, parent, smooth=False):
        mesh = super().geo(v, f, color, finish, parent, smooth)
        if v is not None and smooth:
            # Covers arrive with split vertices; weld them and keep only real creases.
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
            mesh.CreateNormalsAttr(verts(compute_facevarying_crease_normals(v, f)))
        if v is not None and finish in SPECS:
            st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", TY.TexCoord2fArray, UsdGeom.Tokens.faceVarying
            )
            uv = projected(v, f, finish).reshape(-1, 2)
            st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, "f")))
        return mesh


def worklight(path):
    """A four-pane window on the left, a warm bench lamp on the right and a dim room."""
    s = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(s, 1.0)
    root = "/WorkLight"
    room = UsdLux.DomeLight.Define(s, root + "/Room")
    room.CreateIntensityAttr(118.0)
    room.CreateColorAttr(Gf.Vec3f(0.80, 0.89, 1.0))
    at = np.array([0.0, -0.03, 0.25])
    for i in range(4):
        eye = np.array([0.30 + 0.46 * (i % 2 - 0.5), 1.05, 0.85 + 0.40 * (i // 2 - 0.5)])
        area_light(s, f"{root}/Pane{i}", (0.40, 0.34), eye, at + eye - [0.30, 1.05, 0.85],
                   30000.0, (0.86, 0.93, 1.0))
    area_light(s, root + "/Lamp", 0.075, (-0.10, -0.62, 0.92), at, 100000.0, (1.0, 0.86, 0.70))
    area_light(s, root + "/Bounce", (0.9, 0.7), (-1.05, 0.05, 0.95), at, 420.0, (1.0, 0.95, 0.88))
    area_light(s, root + "/Wall", (1.3, 0.10), (0.66, 0.0, 1.25), (1.10, 0.0, 0.20),
               6000.0, (1.0, 0.86, 0.68))
    s.GetRootLayer().Save()
    return path
