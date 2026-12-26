"""What the shot draws at its simulated supports (a desk top and a parcel carton), things on the sideboard, robot paint."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pxr import Gf, UsdGeom, UsdShade
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import warp as wp

from litchisim.render.finish import linear, save_map
from litchisim.render.ovrtx.film import write_mesh
from litchisim.render.ovrtx.solids import unit
from litchisim.render.ovrtx.usd import set_mdl_surface

from .export_replay import _material

WALNUT = Path(__file__).resolve().parents[3] / "data/runtime/sets/home_rooms/textures/walnut_veneer"
# a box's faces: corners (x fastest, then y, then z) and the two axes that span them
FACES = {"-z": ([0, 2, 3, 1], 0, 1), "+z": ([4, 5, 7, 6], 0, 1), "-y": ([0, 1, 5, 4], 0, 2), "+y": ([2, 6, 7, 3], 0, 2),
         "-x": ([0, 4, 6, 2], 1, 2), "+x": ([1, 3, 7, 5], 1, 2)}


# ---------------------------------------------------------------- materials and maps

def image(file):
    """A texture of ``_material``, taken as it is."""
    return file, None, None


def relief(file, strength=1.0):
    """A normal map of ``_material``."""
    k = strength
    return file, (2 * k, 2 * k, 2.0, 1.0), (-k, -k, -1.0, 0.0)


def omni_pbr(stage, name, **inputs):
    """An OmniPBR material with sRGB colours; ``Path`` values are textures."""
    material = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    inputs = {key: linear(value) if np.ndim(value) and len(value) == 3 else value for key, value in inputs.items()}
    set_mdl_surface(material, f"/World/Looks/{name}/Shader", "OmniPBR.mdl", "OmniPBR", inputs)
    if "diffuse_texture" in inputs:
        UsdShade.Shader.Get(stage, f"/World/Looks/{name}/Shader").GetInput("diffuse_texture").GetAttr().SetColorSpace("sRGB")
    return material


def save_normals(path, height, strength) -> Path:
    """Write the OpenGL tangent normals of a height field, flat at exactly 128: around 127.5 the mip levels round to
    either side, which grazing light shows as clouds."""
    gy, gx = np.gradient(height * strength)
    Image.fromarray((128.5 + 127 * unit(np.dstack([-gx, gy, np.ones_like(gx)]))).astype(np.uint8)).save(path)
    return Path(path)


def blotches(shape, scale, rng):
    """Smooth unit-variance noise with features of ``scale`` px."""
    h, w = shape
    a = gaussian_filter(rng.normal(size=(int(h / scale) + 4, int(w / scale) + 4)), 0.7).astype(np.float32)
    return np.asarray(Image.fromarray(a / a.std()).resize((w, h), Image.BICUBIC))


def scratches(shape, count, rng, length, strength):
    """Fine bent lines, 0..1; ``length`` (px) and ``strength`` (of 255) are ranges."""
    h, w = shape
    lines = Image.new("L", (w, h), 0)
    pen = ImageDraw.Draw(lines)
    for _ in range(count):
        start, angle, half = rng.uniform(0, (w, h)), rng.uniform(0, np.pi), 0.5 * rng.uniform(*length)
        bent = angle + rng.uniform(-0.15, 0.15)
        middle = start + half * np.array([np.cos(angle), np.sin(angle)])
        end = middle + half * np.array([np.cos(bent), np.sin(bent)])
        pen.line([tuple(start), tuple(middle), tuple(end)], fill=int(rng.uniform(*strength)), width=1)
    return np.asarray(lines.filter(ImageFilter.GaussianBlur(0.6)), np.float32) / 255.0


def mix(a, colour, amount):
    """Image ``a`` taken towards ``colour`` by ``amount`` (one value per pixel)."""
    return a + (np.asarray(colour) - a) * np.asarray(amount)[..., None]


def box(stage, path, lo, hi, material, rects=None, tile=None):
    """An axis-aligned box on one texture: one tile every ``tile`` metres, or the whole image on each face, or
    ``rects``: (u0, v0, u1, v1) by face, '*' for the rest."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    corners = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])])
    points, uvs = [], []
    for face, (index, a, b) in FACES.items():
        p = corners[index]
        if tile:
            uv = p[:, [a, b]] / tile
        else:
            uv = (p[:, [a, b]] - lo[[a, b]]) / np.maximum(hi[[a, b]] - lo[[a, b]], 1e-9)
            if face in ("+y", "-x"):                             # so that print reads the right way round from outside
                uv[:, 0] = 1.0 - uv[:, 0]
            if rects:
                u0, v0, u1, v1 = rects.get(face, rects.get("*"))
                uv = [u0, v0] + uv * [u1 - u0, v1 - v0]
        points.append(p)
        uvs.append(uv)
    triangles = (4 * np.arange(6)[:, None, None] + [[0, 1, 2], [0, 2, 3]]).reshape(-1, 3)
    return write_mesh(stage, path, np.concatenate(points), triangles, uv=np.concatenate(uvs), material=material)


# ---------------------------------------------------------------- the desk top

def desk(stage, work, lo, hi):
    """A walnut-veneer desk top in daily use: wiped streaks, a few fine scratches, two dried cup rings."""
    rng = np.random.default_rng(21)
    w, h = 4096, int(4096 * (hi[1] - lo[1]) / (hi[0] - lo[0]))
    px = 4096 / (hi[0] - lo[0])                                  # per m
    tile = int(1.05 * px)

    def tiled(name, mode):
        """The veneer's map over the top, its grain along y, the desk's width."""
        a = Image.open(WALNUT / f"walnut_veneer_{name}_2k.jpg").convert(mode).resize((tile, tile), Image.LANCZOS).rotate(90)
        a = np.asarray(a, np.float32) / 255.0
        return np.tile(a, (h // tile + 1, w // tile + 1) + (1,) * (a.ndim - 2))[:h, :w]

    wood = tiled("diff", "RGB")
    mean = wood.mean(axis=(0, 1))
    wood = mean + (wood - mean) * 1.4
    wood = (0.6 * wood + 0.4 * wood.mean(axis=2, keepdims=True)) * [0.70, 0.67, 0.64]
    wood = wood * (1 + 0.035 * blotches((h, w), 700, rng))[..., None]
    scratched = scratches((h, w), 160, rng, (60, 700), (40, 160))
    wood = mix(wood, 0.55, 0.25 * scratched)
    rough = 0.36 + 0.35 * (tiled("rough", "L") - 0.5) + 0.045 * blotches((h, w), 260, rng) + 0.2 * scratched
    wiped = gaussian_filter(rng.normal(size=(h // 4, w // 4)), (3, 90))
    rough += 0.035 * np.asarray(Image.fromarray((wiped / wiped.std()).astype(np.float32)).resize((w, h), Image.BICUBIC))
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) / px
    x, y = x + lo[0], hi[1] - y
    for cx, cy, gap in ((0.66, 0.34, 0.6), (0.60, 0.41, 2.4)):   # the rings are 39 mm in radius, open at the angle ``gap``
        ring = np.exp(-((np.hypot(x - cx, y - cy) - 0.039) / 0.0011) ** 2) * (np.cos(np.arctan2(y - cy, x - cx) - gap) > -0.75)
        rough += 0.22 * ring
        wood = wood * (1 - 0.16 * ring)[..., None]
    bumps = tiled("nor_gl", "RGB")
    bumps = np.dstack([1 - bumps[..., 1], bumps[..., 0], bumps[..., 2]])              # the tangent frame turns with the image
    walnut = _material(stage, "DeskWalnut", textures=dict(
        albedo=image(save_map(work / "desk_albedo.png", wood)), roughness=image(save_map(work / "desk_roughness.png", rough)),
        normal=relief(save_map(work / "desk_normal.png", bumps), 0.5)))
    box(stage, "/World/Desk/top", lo, hi, walnut, {"*": (0.0, 0.0, 0.03, 1.0), "+z": (0, 0, 1, 1)})


# ---------------------------------------------------------------- the carton

def _arrows_up(pen, x, y, s, ink):
    for dx in (0, 0.62 * s):
        pen.polygon([(x + dx, y + 0.42 * s), (x + dx + 0.24 * s, y), (x + dx + 0.48 * s, y + 0.42 * s)], fill=ink)
        pen.rectangle([x + dx + 0.15 * s, y + 0.4 * s, x + dx + 0.33 * s, y + 0.86 * s], fill=ink)
    pen.rectangle([x, y + 0.94 * s, x + 1.1 * s, y + s], fill=ink)


def _glass(pen, x, y, s, ink):
    pen.pieslice([x + 0.12 * s, y - 0.5 * s, x + 0.78 * s, y + 0.56 * s], 0, 180, fill=ink)
    pen.rectangle([x + 0.41 * s, y + 0.5 * s, x + 0.49 * s, y + 0.92 * s], fill=ink)
    pen.rectangle([x + 0.2 * s, y + 0.92 * s, x + 0.7 * s, y + s], fill=ink)


def _umbrella(pen, x, y, s, ink):
    pen.pieslice([x, y + 0.1 * s, x + s, y + 1.1 * s], 180, 360, fill=ink)
    pen.rectangle([x + 0.47 * s, y + 0.1 * s, x + 0.53 * s, y + 0.88 * s], fill=ink)
    pen.arc([x + 0.29 * s, y + 0.76 * s, x + 0.53 * s, y + s], 0, 180, fill=ink, width=max(2, int(0.06 * s)))


def _fold_end(w, h, mm):
    """A corrugated wall folded over on itself, seen end on: two boards joined over the top, the gap between them."""
    rng = np.random.default_rng(6)
    y, x = np.mgrid[0:h, 0:w] / mm
    deep = np.minimum(np.minimum(x, w / mm - x), 0.8 * y) + 0.35 * blotches((h, w), 2.5 * mm, rng)      # mm in from outside
    liner = (deep < 0.5) | (np.abs(deep - 4.8) < 0.3)
    a = np.where(liner[..., None], (0.64, 0.53, 0.40), np.where((deep < 4.8)[..., None], (0.43, 0.34, 0.25), (0.22, 0.17, 0.13)))
    a = a * (1 + 0.10 * blotches((h, w), 0.8 * mm, rng))[..., None]
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))


def _carton_print(shape, length, depth, high, mm, font):
    """The box's marks as an ink mask: handling icons, its size, the seam of the flaps on top. Sizes in px."""
    h, w = shape
    ink = Image.new("L", (w, h), 0)
    pen = ImageDraw.Draw(ink)
    face = lambda size: ImageFont.truetype(str(font), int(size * mm))
    for k, icon in enumerate((_arrows_up, _glass, _umbrella)):
        icon(pen, (24 + 34 * k) * mm, depth + 20 * mm, 24 * mm, 225)
    pen.text((24 * mm, depth + 52 * mm), "THIS SIDE UP", font=face(7), fill=215)
    sizes = " × ".join(f"{v / mm:.0f}" for v in (length, depth, high))
    pen.text((24 * mm, depth + high - 18 * mm), f"{sizes} mm    K=K  5 PLY", font=face(5), fill=200)
    return np.asarray(ink.filter(ImageFilter.GaussianBlur(0.8)), np.float32) / 255


def _carton_maps(work, name, size, waybill, font, *, seed, px, fold, blur):
    """A used, taped box: albedo, roughness and normal maps with the top in the first rows, then the long sides, then
    the short ones. Returns the maps and (w, h, top, side) in px."""
    rng = np.random.default_rng(seed)
    L, D, H = (int(round(v * px)) for v in size)
    h, w, mm = D + 2 * H, max(L, D), px / 1000
    # the liner's fibres, sunk unevenly between the flutes; no slow relief, which 8-bit mip levels turn into clouds
    fibres = gaussian_filter(rng.normal(size=(h, w)), (0.7, 2.2)).astype(np.float32)
    fibres /= fibres.std()
    flutes = np.sin(2 * np.pi * np.arange(w) / (6.4 * mm)) * np.clip(0.6 + 0.5 * blotches((h, w), 45 * mm, rng), 0, 1.6)
    cloud = blotches((h, w), 3.5 * mm, rng) + 0.6 * blotches((h, w), 1.2 * mm, rng)
    tone = 1 + 0.012 * fibres + 0.014 * cloud + 0.014 * blotches((h, w), 80 * mm, rng) + 0.024 * flutes
    specks = gaussian_filter((rng.random((h, w)) > 0.9993).astype(np.float32), 0.8) > 0.12
    board = np.array([0.66, 0.545, 0.415]) * np.where(specks, 0.72 * tone, tone)[..., None]
    rough = 0.82 + 0.03 * fibres
    height = 1.4 * flutes + 0.25 * fibres
    ink = _carton_print((h, w), L, D, H, mm, font) * np.clip(0.82 + 0.18 * blotches((h, w), 9, rng), 0.35, 1.0)
    ink[np.abs(np.arange(h) - D // 2) < 0.8 * mm, :L] = 1.0
    board = mix(board, (0.13, 0.115, 0.11), ink)
    # handled: pale scuffs, a few dark rubs, dents that crush the flutes; the folded edges rubbed pale, the corners more
    scuffs = gaussian_filter(scratches((h, w), int(h * w / (70 * mm) ** 2), rng, (6 * mm, 45 * mm), (90, 255)), 0.25 * mm)
    rubs = gaussian_filter(scratches((h, w), int(h * w / (120 * mm) ** 2), rng, (4 * mm, 25 * mm), (90, 255)), 0.4 * mm)
    board = mix(board, (0.78, 0.68, 0.55), (1.1 * scuffs).clip(0, 0.6))
    dents = np.clip(blotches((h, w), 9 * mm, rng) - 2.1, 0, 1)
    height -= 5.0 * mm * dents
    board = board * ((1 - (1.2 * rubs).clip(0, 0.4)) * (1 - 0.12 * dents))[..., None]
    rows, cols = np.arange(h)[:, None], np.arange(w)[None]
    side = np.where(rows < D, np.minimum(rows, D - rows), np.minimum((rows - D) % H, H - (rows - D) % H))
    ends = np.minimum(cols, np.where(rows < D + H, L, D) - cols).clip(0)
    worn = np.clip(0.4 + 0.6 * blotches((h, w), 12 * mm, rng), 0, 2)
    corner = np.exp(-np.hypot(side, ends) / (7 * mm))
    reach = mm * (0.35 + 0.5 * worn + 1.5 * corner)
    rubbed = np.exp(-(np.minimum(side, ends) / reach) ** 2) * np.clip(0.35 + 0.4 * worn + corner, 0, 1)
    board = mix(board, (0.80, 0.70, 0.57), 0.7 * rubbed)
    # parcel tape along the seam: brown film, shinier than the board, a few trapped bubbles and wrinkles
    tape = np.zeros((h, w), np.float32)
    band = slice(D // 2 - int(24 * mm), D // 2 + int(24 * mm))
    tape[band] = 1
    if fold:
        board[D + H:D + H + int(mm)] *= 0.55                     # the score the front wall folds along
        height[D + H:D + H + int(1.5 * mm)] -= 1.5
    else:
        tape[D + H:D + H + int(65 * mm), band] = 1               # its tails run down the short sides
    board = mix(board, board * [0.80, 0.66, 0.46] + 0.035, tape)
    rough = np.where(tape > 0, 0.16 + 0.10 * np.clip(blotches((h, w), 14, rng), 0, 2), rough)
    height = np.where(tape > 0, 1.2 * blotches((h, w), 26, rng), height)
    # the waybill, stuck on slightly askew
    sheet = Image.fromarray((np.clip(board, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
    label = waybill.convert("RGB").resize((int(60 * mm), int(102 * mm)), Image.LANCZOS).rotate(90, expand=True)
    label = label.filter(ImageFilter.GaussianBlur(blur * mm)).convert("RGBA").rotate(1.6, expand=True, resample=Image.BICUBIC)
    at = int(min(212, L / mm - 116) * mm), D + int(min(58, H / mm - 72) * mm)
    sheet.alpha_composite(label, at)
    paper = Image.new("L", (w, h))
    paper.paste(label.getchannel("A"), at)
    paper = np.asarray(paper, np.float32) / 255.0
    if fold:                                                     # the folded wall seen end on, in the spare corner
        sheet.paste(_fold_end(int(20 * mm), int(20 * mm), mm), (D, h - int(20 * mm)))
    albedo = work / f"{name}_albedo.png"
    sheet.convert("RGB").save(albedo)
    height = gaussian_filter(height + 2.0 * gaussian_filter(paper, 1.0), 0.8)
    maps = dict(diffuse_texture=albedo, normalmap_texture=save_normals(work / f"{name}_normal.png", height, 0.06),
                reflectionroughness_texture=save_map(work / f"{name}_roughness.png", rough + (0.5 - rough) * paper))
    return maps, (w, h, D, H)


def carton(stage, work, name, bounds, waybill, font, *, seed=11, px=4000.0, turn=0.0, fold=None, blur=0.6):
    """A taped corrugated parcel box filling ``bounds`` (x0, x1, y0, y1, top, height), turned by ``turn`` degrees about
    its own vertical axis. ``fold`` (x0, x1, y0, y1, top): its front wall folded over and standing proud of the top,
    flush with the front face. ``blur`` (mm) softens the waybill: its bars, out of focus in every take, speckle through
    the denoiser."""
    x0, x1, y0, y1, top, high = bounds
    size = np.array([x1 - x0, y1 - y0, high])
    maps, (w, h, D, H) = _carton_maps(work, name, size, waybill, font, seed=seed, px=px, fold=fold, blur=blur)
    board = omni_pbr(stage, name, reflection_roughness_texture_influence=1.0, bump_factor=0.8, specular_level=0.45,
                     flip_tangent_v=False, **maps)
    centre, half = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), top - 0.5 * high]), 0.5 * size
    prim = UsdGeom.Xform.Define(stage, f"/World/{name}")
    prim.AddTranslateOp().Set(Gf.Vec3d(*centre.tolist()))
    prim.AddRotateZOp().Set(float(turn))
    v = lambda row: 1.0 - row / h
    long, short = size[0] * px / w, D / w
    flat, wide, narrow = (0, v(D), long, 1.0), (0, v(D + H), long, v(D)), (0, v(h), short, v(D + H))
    box(stage, f"/World/{name}/box", -half, half, board,
        {"+z": flat, "-z": flat, "+y": wide, "-y": wide, "+x": narrow, "-x": narrow})
    if fold is None:
        return
    a0, a1, b0, b1, rise = fold                                  # its board is cut from the front face, next to the fold
    strip = lambda lo, hi: ((b0 - y0) * px / w, v(h - hi * px), (b1 - y0) * px / w, v(h - lo * px))       # m down the face
    end = 0.02 * px
    box(stage, f"/World/{name}/lip", [a0, b0, top] - centre, [a1, b1, rise] - centre, board,
        {"+x": strip(0, rise - top), "-x": strip(0.030, 0.030 + rise - top), "+z": strip(0.060, 0.060 + a1 - a0),
         "-z": strip(0.060, 0.080), "*": (short, 0.0, (D + int(end)) / w, int(end) / h)})


# ---------------------------------------------------------------- on the sideboard

def landscape(w, h):
    """A quiet printed landscape: ridges fading into mist over a lake."""
    rng = np.random.default_rng(14)
    x = np.arange(w)
    yy, xx = np.mgrid[0:h, 0:w]
    a = mix(np.full((h, w, 3), (0.80, 0.83, 0.81)), (0.90, 0.80, 0.67), np.clip(yy / (h - 1) / 0.55, 0, 1))
    sun = np.hypot(xx - 0.72 * w, yy - 0.27 * h)
    a = mix(a, (0.96, 0.89, 0.76), np.clip((0.055 * w - sun) / 3 + 0.5, 0, 1))
    for k, shade in enumerate(((0.60, 0.69, 0.70), (0.42, 0.55, 0.58), (0.26, 0.41, 0.46), (0.13, 0.27, 0.33))):
        rough = sum(np.interp(x, np.linspace(0, w, m), rng.normal(size=m)) / m ** 0.9 for m in (4, 7, 13, 29, 61, 127))
        below = yy - h * (0.36 + 0.095 * k + 0.16 * rough / np.abs(rough).max())
        ridge = mix(np.full((h, w, 3), shade), (0.80, 0.80, 0.76), 0.45 * np.clip(below / (0.22 * h), 0, 1))
        a = mix(a, ridge, np.clip(below / 1.5 + 0.5, 0, 1))
    streaks = gaussian_filter(rng.normal(size=(h, w)), (1.2, 26))
    lake = np.array([0.22, 0.37, 0.42]) * (1 + 0.7 * streaks / np.abs(streaks).max())[..., None]
    return Image.fromarray((np.clip(np.where((yy > 0.80 * h)[..., None], lake, a), 0, 1) * 255).astype(np.uint8))


def sideboard_things(stage, work, waybill, font):
    """Two parcels waiting on the sideboard of the room (data/runtime/sets/home_rooms/build_courier_desk.py) and a framed
    print leaning behind them."""
    top = -0.06
    for name, bounds, seed, turn in (("ParcelA", (-0.52, -0.22, -1.17, -0.93, top + 0.19, 0.19), 12, -97.0),
                                     ("ParcelB", (-0.49, -0.27, -1.13, -0.98, top + 0.295, 0.105), 13, -76.0)):
        carton(stage, work, name, bounds, waybill, font, seed=seed, px=1600.0, turn=turn, blur=1.2)
    sheet = Image.new("RGB", (1600, 1300), (236, 232, 222))      # the print in its mount
    sheet.paste(landscape(1200, 900), (200, 200))
    sheet.save(work / "print.png")
    frame = UsdGeom.Xform.Define(stage, "/World/Print")
    frame.AddTranslateOp().Set(Gf.Vec3d(-0.497, -1.42, top))
    frame.AddRotateYOp().Set(-8.0)                               # leaning back against the wall
    half, high, bar, deep = 0.20, 0.325, 0.016, 0.018
    wood = omni_pbr(stage, "PrintFrame", diffuse_color_constant=(0.13, 0.11, 0.10), reflection_roughness_constant=0.4)
    for k, (y0, y1, z0, z1) in enumerate(((-half, half, 0, bar), (-half, half, high - bar, high),
                                          (-half, bar - half, bar, high - bar), (half - bar, half, bar, high - bar))):
        box(stage, f"/World/Print/frame{k}", (-deep, y0, z0), (0, y1, z1), wood)
    glass = _material(stage, "PrintGlass", textures=dict(albedo=image(work / "print.png")), roughness=0.12)
    box(stage, "/World/Print/sheet", (-deep, bar - half, bar), (-0.005, half - bar, high - bar), glass)


# ---------------------------------------------------------------- the robot's paint

def shell_wear(work):
    """Tiling roughness and colour of handled painted plastic: hand grease, dust, hairline scratches, a few dark rubs."""
    rng = np.random.default_rng(3)
    n = 2048

    def clouds(scale):
        a = gaussian_filter(rng.normal(size=(n, n)), scale, mode="wrap")
        return a / a.std()

    grease = np.clip(clouds(60) * 0.6 + clouds(18) * 0.5, -2, 2)
    lines = scratches((n, n), 110, rng, (20, 360), (40, 190))
    scuffs = gaussian_filter(scratches((n, n), 26, rng, (15, 110), (120, 255)), 1.6, mode="wrap")
    rough = 0.24 + 0.09 * grease + 0.02 * clouds(1.0) + 0.20 * lines + 0.2 * scuffs
    dust = np.clip(clouds(90) - 0.6, 0, 2)
    tone = 1.0 - 0.030 * np.clip(clouds(40), 0, 3) - 0.22 * lines - 0.025 * dust - 0.55 * scuffs
    return (save_map(work / "shell_roughness.png", rough),
            save_map(work / "shell_color.png", tone[..., None] * [1.0, 0.996, 0.988]))


def _connected(corners):
    """The connected piece of every triangle, from the points its corners share."""
    links = np.ones(2 * len(corners)), (corners[:, :2].T.ravel(), corners[:, 1:].T.ravel())
    return connected_components(coo_matrix(links, shape=(corners.max() + 1,) * 2), directed=False)[1][corners[:, 0]]


def _welded(v, f, digits):
    """The triangles of ``f`` over points shared wherever ``v`` agrees to ``digits`` decimals."""
    return np.unique(np.round(v, digits), axis=0, return_inverse=True)[1].ravel()[f]


@wp.kernel
def _blocked(mesh: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), reach: float, out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = wp.where(wp.mesh_query_ray(mesh, o[i], d[i], reach).result, 1.0, 0.0)


def covered(v, f):
    """Faces of a hand part that sit inside its shell or down a seam: most of the outside is blocked within 9 mm."""
    rays = 48
    vec3 = lambda a: wp.array(a.reshape(-1, 3).astype(np.float32), dtype=wp.vec3, device="cpu")
    normal = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area, normal = np.linalg.norm(normal, axis=1), unit(normal * 1e9)
    d = np.random.default_rng(0).normal(size=(rays, 3))
    d = unit(normal[:, None] + 0.98 * unit(d))                   # cosine-weighted about each normal
    start = (v[f].mean(axis=1) + 5e-5 * normal)[:, None].repeat(rays, axis=1)
    mesh = wp.Mesh(vec3(v), wp.array(f.astype(np.int32).ravel(), dtype=wp.int32, device="cpu"))
    hit = wp.zeros(len(f) * rays, dtype=float, device="cpu")
    wp.launch(_blocked, len(hit), [mesh.id, vec3(start), vec3(d), 0.009, hit], device="cpu")
    free = 1.0 - hit.numpy().reshape(-1, rays).mean(axis=1)
    # a separate piece mostly under the shell is the frame: all of it
    piece = _connected(_welded(v, f, 6))
    size = np.bincount(piece, area)
    under = (np.bincount(piece, area * free) / np.maximum(size, 1e-18) < 0.62) & (size / area.sum() < 0.6)
    return (free < 0.42) | under[piece]


def unprinted(v, f, colour, size=0.0155):
    """Per-face colours without the lettering and small marks: a patch under ``size`` takes the largest one it touches."""
    points = _welded(v, f, 5)
    for _ in range(3):                                           # marks inside marks
        tone = np.unique(np.round(colour, 1), axis=0, return_inverse=True)[1].ravel()
        patch = _connected(np.unique(points.astype(np.int64) * 1000 + tone[:, None], return_inverse=True)[1].reshape(-1, 3))
        count = patch.max() + 1
        lo, hi = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
        np.minimum.at(lo, patch, v[f].min(axis=1))
        np.maximum.at(hi, patch, v[f].max(axis=1))
        extent = np.linalg.norm(hi - lo, axis=1)
        small = (extent < size) | (np.bincount(patch) <= 12)
        order = np.argsort(np.where(small, 0.0, extent))
        rank = np.argsort(order)
        at_point = np.zeros(points.max() + 1, np.int64)
        np.maximum.at(at_point, points.ravel(), rank[patch].repeat(3))
        largest = np.zeros(count, np.int64)
        np.maximum.at(largest, patch, at_point[points].max(axis=1))
        face = np.unique(patch, return_index=True)[1][order[largest]]        # of the patch to copy
        colour = np.where(small[patch][:, None], colour[face[patch]], colour)
    return colour
