"""Stationary baize, polished resin and woodgrain in local coordinates."""

import itertools
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pxr import Gf, Sdf, UsdShade
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from demos.industrial.insole_trimming.replay import CARBON, CERAMIC, RUBBER, STEEL
from demos.industrial.measure_board.finishes import Shop, coords, planar, printed, setup
from litchisim.render.ovrtx.workshop import Workshop, verts

from .scene import LEN, SPOTS, M, R

FELT = (0.026, 0.173, 0.091)
RAIL = (0.022, 0.155, 0.078)
DARK = (0.019, 0.012, 0.008)
BRASS = (0.64, 0.359, 0.113)
PEARL = (0.88, 0.802, 0.592)
WALNUT = (0.147, 0.041, 0.013)
BROWN = (0.19, 0.051, 0.02)
WRAP = (0.029, 0.03, 0.03)
MAPLE = (0.766, 0.525, 0.275)
WALL = (0.2, 0.232, 0.187)
LEATHER = (0.112, 0.034, 0.023)
HIDE = (0.078, 0.045, 0.031)
FLOOR = (0.21, 0.12, 0.068)
GLASS = (0.9, 0.78, 0.6)
TILE = 0.245
ROOT = "/World"


def scale(sc, c, kind, mult):
    mat = sc.coat(c, kind)
    sh = UsdShade.Shader.Get(sc.s, mat.GetPath().AppendChild("diffuseColor"))
    sh.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((*mult, 1.0))


def tune(sc, color, kind, **values):
    sh = UsdShade.Shader.Get(
        sc.s, sc.coat(color, kind).GetPath().AppendChild("surface")
    )
    for name, value in values.items():
        sh.CreateInput(name, Sdf.ValueTypeNames.Float).Set(value)


def linked(sc, mat, slot, file, repeat=None):
    """Connect a raw data map, optionally tiled independently of the colour map."""
    root = mat.GetPath()
    kinds = Sdf.ValueTypeNames
    source = UsdShade.Shader.Get(sc.s, root.AppendChild("UV")).ConnectableAPI()
    if repeat:
        tile = UsdShade.Shader.Define(sc.s, root.AppendChild("tile"))
        tile.CreateIdAttr("UsdTransform2d")
        tile.CreateInput("in", kinds.Float2).ConnectToSource(source, "result")
        tile.CreateInput("scale", kinds.Float2).Set(Gf.Vec2f(*repeat))
        tile.CreateOutput("result", kinds.Float2)
        source = tile.ConnectableAPI()
    image = UsdShade.Shader.Define(sc.s, root.AppendChild(slot))
    image.CreateIdAttr("UsdUVTexture")
    image.CreateInput("file", kinds.Asset).Set(Sdf.AssetPath(file.resolve().as_posix()))
    image.CreateInput("sourceColorSpace", kinds.Token).Set("raw")
    for axis in "ST":
        image.CreateInput("wrap" + axis, kinds.Token).Set("repeat")
    image.CreateInput("st", kinds.Float2).ConnectToSource(source, "result")
    channel, kind = "r", kinds.Float
    if slot == "normal":
        channel, kind = "rgb", kinds.Normal3f
        image.CreateInput("scale", kinds.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        image.CreateInput("bias", kinds.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
    image.CreateOutput(channel, kinds.Float if slot != "normal" else kinds.Float3)
    surface = UsdShade.Shader.Get(sc.s, root.AppendChild("surface"))
    surface.CreateInput(slot, kind).ConnectToSource(image.ConnectableAPI(), channel)


class Room(Shop):
    def __init__(self, path, model, poses):
        Workshop.__init__(self, path, len(poses))
        self.s.SetDefaultPrim(self.s.GetPrimAtPath(ROOT))
        self.m = model
        self.poses = poses
        self.fps = 25.0
        self.finishes = {}
        self.bound = set()
        self.rng = np.random.default_rng(11)
        self.finishes[CERAMIC, ""] = (0.18, {"maps": "mould", "rough": 0.34})
        self.finishes[STEEL, ""] = (0.29, {"rough": 0.29, "metal": 0.72})
        self.finishes[RUBBER, "rubber"] = (0.13, {"maps": "mould", "rough": 0.68})
        self.finishes[CARBON, ""] = (0.19, {"maps": "mould", "rough": 0.48})
        self.finishes[BRASS, "metal"] = (
            0.14,
            {"maps": "mould", "rough": 0.27, "metal": 0.76},
        )
        self.finishes[DARK, ""] = (0.13, {"maps": "mould", "rough": 0.43})
        self.finishes[WRAP, ""] = (0.058, {"maps": "mould", "rough": 0.77})
        self.finishes[WALL, ""] = (0.9, {"maps": "mould", "rough": 0.82})
        self.finishes[LEATHER, ""] = (0.11, {"maps": "mould", "rough": 0.37})
        glow = UsdShade.Shader.Get(
            self.s, self.coat(GLASS, "").GetPath().AppendChild("surface")
        )
        glow.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(70, 37, 15)
        )
        for c, tint, sz in [
            (WALNUT, (0.286, 0.159, 0.107), 0.74),
            (BROWN, (0.225, 0.148, 0.102), 0.80),
            (MAPLE, (1.19, 1.12, 1.04), 0.62),
            (FLOOR, (0.36, 0.25, 0.17), 0.83),
        ]:
            setup(self, self.coat(c, ""), maps="oak", rough=0.3, coat=0.7)
            tune(self, c, "", clearcoatRoughness=0.13)
            scale(self, c, "", tint)
            self.finishes[c, ""] = (sz, {})
            self.bound.add((c, ""))
        # Trodden boards keep only a satin seal.
        tune(self, FLOOR, "", roughness=0.5, clearcoat=0.2, clearcoatRoughness=0.4)
        self.baize(Path(path).parent)
        self.hide(Path(path).parent)

    def mesh(self, v, f, color, finish="", parent=None, smooth=False):
        if color not in (WALNUT, BROWN, MAPLE, FLOOR):
            return super().mesh(v, f, color, finish, parent, smooth)
        # Project each board before batching to keep the oak fibres on its long axis.
        mesh = self.geo(v, f, color, finish, parent or self.parent, smooth)
        span = self.finishes[color, finish][0]
        p = np.roll(v, -np.argmax(np.ptp(v, axis=0)), axis=1)
        if color == MAPLE and self.parent != ROOT:
            # The 0.72 m maple shaft of the moving cue is turned from one blank.
            coords(mesh, planar(p, f, 0.76) * [1, 2] - [0.5, 0.65])
            return
        # The 2:1 oak map does not tile. Each board is cut whole from inside it.
        size = np.ptp(p, axis=0)
        across = max(span / 2, 1.02 * size[1:].max())
        reach = np.array([max(span, 1.02 * size[0]), across, across])
        p = (p - p.min(axis=0)) / reach + self.rng.random(3) * (1 - size / reach)
        coords(mesh, planar(p, f, 1.0) - 0.5)

    def save(self):
        self.flush()
        folder = Path(self.s.GetRootLayer().realPath).parent
        # The shared material helpers initially bind absolute map paths.
        for prim in self.s.Traverse():
            attr = prim.GetAttribute("inputs:file")
            if not attr:
                continue
            path = Path(attr.Get().path)
            if path.parent != folder and not (folder / path.name).exists():
                shutil.copyfile(path, folder / path.name)
            attr.Set(Sdf.AssetPath("./" + path.name))
        super().save()

    def baize(self, folder):
        """Napped worsted at 0.12 mm per pixel and one unrepeated 4K x 8K bed sheet."""
        rng = np.random.default_rng(6318)
        n = 2048
        grain = rng.normal(size=(n, n)).astype("f4")

        def soft(*sigma):
            g = gaussian_filter(grain, sigma, mode="wrap")
            return g / g.std()

        y, x = np.mgrid[0:n, 0:n]
        weave = np.sin(2 * np.pi * (x + y) / 8) * np.sin(2 * np.pi * (x - y) / 8)
        fibre = 0.6 * soft(5, 0.8) + 0.35 * soft(1.0, 3.5) + 0.28 * weave
        slope = [np.roll(fibre, -1, i) - np.roll(fibre, 1, i) for i in (1, 0)]
        nap = np.dstack([-0.22 * slope[0], 0.22 * slope[1], np.ones((n, n))])
        nap /= np.linalg.norm(nap, axis=2, keepdims=True)
        bump = folder / "nap.png"
        Image.fromarray(((nap * 0.5 + 0.5) * 255).astype("uint8")).save(bump)
        dye = np.array([31.0, 106.0, 86.0], "f4")
        tint = 1 + 0.055 * fibre + 0.006 * soft(40, 30)
        p = folder / "worsted.png"
        Image.fromarray(np.clip(dye * tint[..., None], 0, 255).astype("uint8")).save(p)
        for color, albedo, span in [
            (RAIL, p, TILE),
            (FELT, self.bed(folder, dye, tint, rng), np.array([1, 2]) * LEN * M),
        ]:
            mat = self.coat(color, "")
            setup(self, mat, albedo=albedo, rough=0.94)
            linked(
                self, mat, "normal", bump, tuple(span / TILE) if color == FELT else None
            )
            self.finishes[color, ""] = (span, {})
            self.bound.add((color, ""))

    def hide(self, folder):
        """Pebbled leather, 1 mm grain, paler where hands and balls have rubbed it."""
        rng = np.random.default_rng(271)
        n, span = 1536, 0.14
        y, x = np.mgrid[0:n, 0:n] / n
        cells = cKDTree(rng.random((17000, 2)), boxsize=1)
        near, far = cells.query(np.c_[x.ravel(), y.ravel()], k=2, workers=-1)[0].T
        pebble = np.clip((far - near).reshape(n, n) * 210, 0, 1) ** 0.6
        height = gaussian_filter(pebble, 1.6, mode="wrap") * 5
        slope = [np.roll(height, -1, i) - np.roll(height, 1, i) for i in (1, 0)]
        bump = np.dstack([-0.7 * slope[0], 0.7 * slope[1], np.ones((n, n))])
        bump /= np.linalg.norm(bump, axis=2, keepdims=True)
        normal = folder / "hide_normal.png"
        Image.fromarray(((bump * 0.5 + 0.5) * 255).astype("uint8")).save(normal)
        broad = gaussian_filter(rng.normal(size=(n, n)), 70, mode="wrap")
        wear = np.clip(0.5 + 0.3 * broad / broad.std(), 0, 1)
        tone = (0.72 + 0.28 * pebble) * (0.98 + 0.16 * wear)
        color = np.array([92.0, 65.0, 51.0]) * tone[..., None]
        albedo = folder / "hide.png"
        Image.fromarray(np.clip(color, 0, 255).astype("uint8")).save(albedo)
        mat = self.coat(HIDE, "")
        setup(self, mat, albedo=albedo, rough=0.46)
        linked(self, mat, "normal", normal)
        self.finishes[HIDE, ""] = (span, {})
        self.bound.add((HIDE, ""))

    def bed(self, folder, dye, tint, rng):
        # Table coordinates put x = 0 and y = 0 at the middle after the half turn.
        w, h = 4096, 8192
        mm = LEN / w
        sheet = np.tile(tint, (4, 2))
        wide = gaussian_filter(rng.normal(size=(256, 128)), 5, mode="wrap")
        wide = Image.fromarray((wide / wide.std()).astype("f4")).resize((w, h), 3)
        sheet *= 1 + 0.011 * np.asarray(wide)
        # Brushed lengthwise, with the long travelled lines polished paler.
        across = np.arange(w) * mm
        sheet *= 1 + 0.012 * np.sin(across / 11.5 + 1.4 * np.sin(across / 83))
        color = sheet[..., None] * dye

        def pixel(x, y):
            return (x / mm + w / 2) % w, (h / 2 - y / mm) % h

        marks = Image.new("L", (w, h))
        pen = ImageDraw.Draw(marks)
        for _ in range(52):
            x, y = pixel(rng.uniform(80, 1190), rng.uniform(-1150, 1150))
            a, reach = rng.uniform(0, 2 * np.pi), rng.uniform(90, 720)
            pen.line(
                (x, y, x + reach * np.cos(a), y + reach * np.sin(a)),
                fill=int(rng.uniform(26, 70)),
                width=int(rng.uniform(5, 13)),
            )
        for _ in range(70):
            x, y = pixel(rng.uniform(60, 1210), rng.uniform(-1160, 1160))
            r = rng.uniform(2, 6)
            pen.ellipse((x - r, y - r, x + r, y + r), fill=int(rng.uniform(50, 120)))
        rub = np.asarray(marks.filter(ImageFilter.GaussianBlur(3)), "f4") / 255
        color += rub[..., None] * np.array([34.0, 42.0, 40.0], "f4")
        # Chalk falls where players bridge and address the cue ball.
        chalk = Image.new("L", (w, h))
        pen = ImageDraw.Draw(chalk)
        for x, y, sx, sy, count in [
            (470, -215, 70, 48, 520),
            (1185, -330, 28, 110, 420),
            (120, -190, 60, 80, 420),
            (760, -330, 160, 120, 380),
            (640, 700, 260, 240, 600),
            (640, -760, 240, 220, 600),
        ]:
            for u, v in rng.normal((x, y), (sx, sy), (count, 2)):
                a, b = pixel(u, v)
                r = rng.uniform(0.6, 2.0)
                pen.ellipse(
                    (a - r, b - r, a + r, b + r), fill=int(rng.uniform(40, 170))
                )
        dust = np.asarray(chalk.filter(ImageFilter.GaussianBlur(1.0)), "f4") / 255
        color += (
            0.62 * dust[..., None] * (np.array([112.0, 158.0, 186.0], "f4") - color)
        )
        file = folder / "bed.jpg"
        Image.fromarray(np.clip(color, 0, 255).astype("uint8")).save(file, quality=93)
        return file


def label(number, color):
    # Two medallions on the equator. The decal turns with the rigid body.
    w, h = 2048, 1024
    cream = (238, 229, 203)
    im = Image.new("RGB", (w, h), cream if number > 8 or not number else color)
    pen = ImageDraw.Draw(im)
    if number > 8:
        pen.rectangle((0, 338, w, 686), fill=color)
    if not number:
        for x, y in [
            (512, 512),
            (1536, 512),
            (1024, 512),
            (10, 512),
            (2037, 512),
            (1024, 42),
            (1024, 982),
        ]:
            if y != 512:
                pen.rectangle(
                    [0, 0 if y == 42 else 1006, w, 18 if y == 42 else h],
                    fill=(163, 29, 20),
                )
            else:
                pen.ellipse((x - 20, y - 20, x + 20, y + 20), fill=(163, 29, 20))
        return im
    for f in ["arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"]:
        try:
            font = ImageFont.truetype(f, 135 if number < 10 else 116)
            break
        except OSError:
            font = None
    if font is None:
        font = ImageFont.load_default(size=110)
    for u in (w // 4, 3 * w // 4):
        pen.ellipse((u - 108, 405, u + 108, 619), fill=cream)
        box = pen.textbbox((0, 0), str(number), font=font)
        pen.text(
            (u - (box[0] + box[2]) / 2, 512 - (box[1] + box[3]) / 2),
            str(number),
            font=font,
            fill=(20, 15, 10),
        )
    return im


def worn(img, number):
    """Faint handling scuffs, and on the cue ball blue chalk left by the tip."""
    rng = np.random.default_rng(40 + number)
    w, h = img.size
    layer = Image.new("L", img.size)
    pen = ImageDraw.Draw(layer)
    for _ in range(26 if number else 0):
        x, y = rng.uniform(0, w), rng.uniform(0.2 * h, 0.8 * h)
        a, reach = rng.uniform(0, 6.3), rng.uniform(5, 42)
        end = x + reach * np.cos(a), y + reach * np.sin(a)
        pen.line((x, y, *end), fill=int(rng.uniform(20, 65)), width=2)
    img = Image.composite(Image.new("RGB", img.size, (118, 108, 92)), img, layer)
    if number:
        return img
    kiss = Image.new("L", (w // 4, h // 4))
    pen = ImageDraw.Draw(kiss)
    for _ in range(9):
        x, y = rng.uniform(0, w // 4), rng.uniform(0.25 * h / 4, 0.75 * h / 4)
        a, b = rng.uniform(3, 7, 2)
        pen.ellipse((x - a, y - b, x + a, y + b), fill=int(rng.uniform(30, 75)))
    kiss = kiss.filter(ImageFilter.GaussianBlur(2.4)).resize((w, h), 3)
    return Image.composite(Image.new("RGB", (w, h), (72, 122, 158)), img, kiss)


def polish(folder):
    # Fingertip oil dulls the resin in soft, broken patches.
    rng = np.random.default_rng(918)
    a = rng.normal(size=(512, 1024))
    broad = gaussian_filter(a, 22, mode="wrap")
    fine = gaussian_filter(a, (1.2, 3), mode="wrap")
    smear = np.clip(broad / broad.std() - 0.7, 0, 1.4) * (1 + 0.35 * fine / fine.std())
    file = folder / "polish.png"
    Image.fromarray(np.clip(17 + 30 * smear, 0, 255).astype("uint8")).save(file)
    return file


def spheres(sc):
    from scipy.spatial.transform import Rotation

    uv = np.stack(
        np.meshgrid(np.linspace(0, 1, 129), np.linspace(0, 1, 81)), axis=-1
    ).reshape(-1, 2)
    u = 2 * np.pi * uv[:, 0]
    v = np.pi * (uv[:, 1] - 0.5)
    normals = np.c_[np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)]
    i = np.arange(80 * 129)
    i = i[i % 129 < 128]
    faces = np.vstack([np.c_[i, i + 1, i + 129], np.c_[i + 1, i + 130, i + 129]])
    colors = [
        (0, (238, 229, 203)),
        (10, (20, 66, 146)),
        (3, (184, 35, 22)),
        (11, (182, 31, 17)),
        (4, (78, 40, 125)),
    ]
    oil = polish(Path(sc.s.GetRootLayer().realPath).parent)
    for name, (n, col), angles in zip(
        SPOTS,
        colors,
        [(24, 56, 20), (-58, -32, 45), (-6, 11, 63), (35, -24, 72), (35, 17, 31)],
        strict=True,
    ):
        body = sc.anchor(sc.m.body(name).id)
        a = Rotation.from_euler("xyz", angles, degrees=True).apply(normals)
        paint = (0.81, 0.73, 0.6 + n * 0.01)
        mesh = sc.geo(a * (R * M), faces, paint, "", body)
        mesh.SetNormalsInterpolation("vertex")
        mesh.CreateNormalsAttr(verts(a))
        art = worn(label(n, col), n)
        printed(sc, mesh, paint, uv, art, name + ".png", 0.069, coat=1.0)
        linked(sc, sc.coat(paint, ""), "roughness", oil)
        tune(sc, paint, "", clearcoatRoughness=0.03)


def cue(sc):
    sc.parent = sc.anchor(sc.m.body("cue").id)
    ebony = (0.009, 0.008, 0.011)
    blue = (0.023, 0.162, 0.29)
    # Radius and axial distance, from leather tip to rubber bumper.
    profile = [
        (0, 0.1, blue),
        (0.45, 3.9, blue),
        (1.8, 6.28, blue),
        (2.1, 6.3, DARK),
        (6, 6.3, PEARL),
        (26, 6.35, MAPLE),
        (133, 7.25, MAPLE),
        (615, 7.25, MAPLE),
        (724, 9.9, DARK),
        (729, 10, BRASS),
        (731, 10, ebony),
        (741, 10.1, PEARL),
        (743, 10.2, ebony),
        (757, 10.4, BROWN),
        (907, 13.88, ebony),
        (917, 14.1, BRASS),
        (920, 14.1, ebony),
        (926, 14.25, PEARL),
        (929, 14.49, ebony),
        (943, 15.3, WRAP),
        (1328, 15.8, ebony),
        (1336, 15.8, PEARL),
        (1339, 15.8, ebony),
        (1350, 15.8, BROWN),
        (1417, 15.8, BRASS),
        (1421, 15.8, ebony),
        (1435, 15.8, PEARL),
        (1442, 15.8, DARK),
        (1455, 14, DARK),
        (1458, 0.2, DARK),
    ]
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    for (x, r, c), (x2, r2, _) in itertools.pairwise(profile):
        v = np.vstack(
            [
                np.c_[np.full_like(t, -a), b * np.cos(t), b * np.sin(t)]
                for a, b in [(x, r), (x2, r2)]
            ]
        )
        i = np.arange(len(t))
        j = (i + 1) % len(t)
        f = np.vstack([np.c_[i, i + 64, j], np.c_[j, i + 64, j + 64]])
        sc.mesh(v * M, f, c, "metal" if c == BRASS else "", smooth=True)
    for s in np.arange(4) * np.pi / 2:
        for span, reach, c in [(0.33, 122, PEARL), (0.25, 103, DARK)]:
            x = np.linspace(904 - reach, 904, 24)
            y = (x - x[0]) / (x[-1] - x[0])
            t = (s + y[:, None] * np.array([-span, span])).ravel()
            xx = np.repeat(x, 2)
            rr = 10.4 + (xx - 757) * 3.48 / 150 + 0.05 + (c == DARK) * 0.025
            v = np.c_[-xx, rr * np.cos(t), rr * np.sin(t)]
            i = np.arange(0, len(v) - 2, 2)
            sc.mesh(
                v * M,
                np.vstack([np.c_[i, i + 2, i + 1], np.c_[i + 1, i + 2, i + 3]]),
                c,
            )
    sc.parent = ROOT


def print_frame(sc, center, w, h, seed):
    """Aged print of ball paths on a table, without lettering."""
    rng = np.random.default_rng(70 + seed)
    im = Image.new("RGB", (int(w * 2), int(h * 2)), (205, 190, 158))
    pen = ImageDraw.Draw(im)
    a, b = im.size
    left, top, right, low = 0.14 * a, 0.17 * b, 0.86 * a, 0.83 * b
    pen.rectangle((left - 12, top - 12, right + 12, low + 12), fill=(86, 50, 31))
    pen.rectangle((left, top, right, low), fill=(63, 101, 78))
    path = np.c_[
        rng.uniform(left + 25, right - 25, 5), np.tile([top + 8, low - 8], 3)[:5]
    ]
    pen.line([tuple(p) for p in path], fill=(222, 210, 172), width=4)
    for (x, y), c in zip(
        path, [(225, 215, 190), (150, 47, 32), (190, 145, 48)], strict=False
    ):
        pen.ellipse((x - 13, y - 13, x + 13, y + 13), fill=c)
    v = np.array([[-w, 0, -h], [w, 0, -h], [w, 0, h], [-w, 0, h]]) / 2 + center
    paint = (0.7, 0.6, 0.45 + 0.01 * seed)
    mesh = sc.geo(v * M, np.array([[0, 1, 2], [0, 2, 3]]), paint, "", ROOT)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    printed(sc, mesh, paint, uv, im, f"print{seed}.png", 0.5, coat=0.8)


def chalk_face(sc, corners):
    """Worn top of the chalk: a round dish from the tip and pale crushed edges."""
    n = 256
    rng = np.random.default_rng(8)
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n * 2 - 1
    grit = gaussian_filter(rng.normal(size=(n, n)), 1.2)
    rough = gaussian_filter(rng.normal(size=(n, n)), 9)
    grit, rough = grit / grit.std(), rough / rough.std()
    r = np.hypot(x + 0.06, y - 0.04) + 0.03 * rough
    dish = 1 / (1 + np.exp((r - 0.66) * 22))
    lip = np.exp(-(((r - 0.76) / 0.09) ** 2))
    edge = np.clip(np.maximum(abs(x), abs(y)) - 0.86 + 0.04 * rough, 0, 0.12) / 0.12
    light = 1 - 0.42 * dish + 0.22 * lip + 0.4 * edge + 0.05 * grit
    color = np.array([66.0, 122.0, 158.0]) * light[..., None]
    im = Image.fromarray(np.clip(color, 0, 255).astype("uint8"))
    paint = (0.07, 0.2, 0.34)
    mesh = sc.geo(corners * M, np.array([[0, 1, 2], [0, 2, 3]]), paint, "", ROOT)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    printed(sc, mesh, paint, uv, im, "chalk.png", 0.95)
