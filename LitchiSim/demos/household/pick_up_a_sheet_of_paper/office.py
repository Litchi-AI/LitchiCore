"""The render-only office around the paper: daylight, furniture, desk things and the paper's own maps.

Nothing here reaches the simulation. Everything stands on the desk (z = 0) or on the sideboard, clear of the arms' path.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from pxr import Usd, UsdLux
from scipy.ndimage import gaussian_filter

from demos.household.courier_bag.export_replay import _material
from demos.household.courier_bag.props import blotches, landscape, scratches
from litchisim.render.finish import normal_map, save_map
from litchisim.render.ovrtx.film import area_light, omni_surface, write_mesh
from litchisim.render.ovrtx.solids import Part, height_field, lathe, merge, rounded_box, tube

TEXTURES = Path(__file__).resolve().parents[3] / "data/runtime/sets/home_rooms/textures"
FLOOR, SIDEBOARD = -0.75, -0.13                                 # heights of the floor and of the sideboard's top


def room_layer(path: Path, room: Path, fps: float) -> Path:
    """The shared room with its light set for white paper; ``render_usd`` honours only the lights of this layer."""
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths = [str(room)]
    stage.SetTimeCodesPerSecond(fps)
    for name in ("DeskLeg0", "DeskLeg1", "DeskLeg2", "DeskLeg3", "DeskRail"):     # this desk brings its own legs
        stage.OverridePrim(f"/Environment/{name}").SetActive(False)
    for name, intensity in (("Sky", 2000.0), ("WindowLight", 8000.0), ("Sun", 1500.0), ("CeilingPanel", 6500.0)):
        UsdLux.LightAPI(stage.GetPrimAtPath(f"/Environment/{name}")).GetIntensityAttr().Set(intensity)
    stage.GetPrimAtPath("/Environment/Sky").GetAttribute("xformOp:rotateZ").Set(330.0)      # the garden's tree outside
    UsdLux.DistantLight(stage.GetPrimAtPath("/Environment/Sun")).GetAngleAttr().Set(1.0)
    area_light(stage, "/Environment/Bounce", (1.4, 1.0), (1.7, -1.5, 1.1), (0.4, -0.5, 0.0), 4200.0, (1.0, 0.95, 0.88))
    stage.GetRootLayer().Save()
    return path


# ---------------------------------------------------------------- maps

def paper_back(front: Path) -> Path:
    """The page's blank back, the size of ``front``: faintly cloudy and fibrous (the print shows through it by itself)."""
    rng, shape = np.random.default_rng(8), Image.open(front).size[::-1]
    fibres = scratches(shape, 40000, rng, (12, 45), (30, 120)) - scratches(shape, 40000, rng, (12, 45), (30, 120))
    sheet = 1 + 0.006 * blotches(shape, 28, rng) + 0.035 * fibres
    return save_map(front.with_name("paper_back.png"), np.array([0.940, 0.940, 0.930]) * sheet[..., None])


def oak_maps(work: Path, size) -> dict[str, Path]:
    """Oak veneer over a whole desk top of ``size`` metres, its grain along y: open pores, fine scratches, a cup ring."""
    rng, px = np.random.default_rng(5), 4000                    # pixels per m
    w, h = (int(s * px) for s in size)

    def tiled(name, mode):
        a = Image.open(TEXTURES / f"oak_veneer_01/oak_veneer_01_{name}_2k.jpg").convert(mode)
        a = np.asarray(a.resize((int(0.9 * px),) * 2, Image.BICUBIC), np.float32) / 255
        return np.tile(a, (h // len(a) + 1, w // len(a) + 1) + (1,) * (a.ndim - 2))[:h, :w]

    pores = gaussian_filter((rng.random((h, w)) < 0.0016).astype(np.float32), (9, 0.6), truncate=2.5)
    pores = np.clip(pores / 0.02, 0, 1)
    worn = scratches((h, w), 90, rng, (60, 900), (40, 150))
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) / px
    x, y = x - 0.93, size[1] - y - 0.20
    radius, turn = np.hypot(x, y), np.arctan2(y, x)
    ring = np.exp(-((radius - 0.039) / 0.0012) ** 2) * np.clip(1.2 * np.cos(turn - 0.8) + 0.9, 0, 1)
    wood = tiled("diff", "RGB") * (1 + 0.03 * blotches((h, w), 900, rng))[..., None]
    wood = wood * (1 - 0.30 * pores - 0.13 * ring + 0.10 * worn)[..., None] * [0.97, 1.0, 1.10]     # not yellowed
    rough = 0.56 + 0.4 * (tiled("rough", "L") - 0.53) + 0.03 * blotches((h, w), 400, rng) + 0.12 * worn + 0.15 * ring
    bumps = tiled("nor_gl", "RGB") - 0.5
    pits = normal_map(-pores, 1.0, 0.35) - 0.5
    return dict(albedo=save_map(work / "oak_albedo.png", wood), roughness=save_map(work / "oak_roughness.png", rough),
                normal=save_map(work / "oak_normal.png", np.dstack([bumps[..., :2] + pits[..., :2], bumps[..., 2]]) + 0.5))


def _card(work: Path, name: str, lines, font: Path, size_mm) -> Path:
    """A small printed label."""
    px = 10
    card = Image.new("RGB", (size_mm[0] * px, size_mm[1] * px), (232, 226, 211))
    pen = ImageDraw.Draw(card)
    for k, (text, mm) in enumerate(lines):
        face = ImageFont.truetype(str(font), int(mm * px))
        pen.text((card.width / 2, (k + 0.5) * card.height / len(lines)), text, font=face, fill=(46, 48, 54), anchor="mm")
    path = work / f"label_{name}.png"
    card.save(path)
    return path


# ---------------------------------------------------------------- things

def _turn(axis: int, degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    a, b = (axis + 1) % 3, (axis + 2) % 3
    r = np.eye(3)
    r[a, a], r[a, b], r[b, a], r[b, b] = c, -s, s, c
    return r


def _facing_x(centre, width, height) -> Part:
    """An upright rectangle that faces +x and carries one whole image."""
    y, z = np.array([-0.5, 0.5, 0.5, -0.5]) * width, np.array([-0.5, -0.5, 0.5, 0.5]) * height
    return Part(np.c_[np.zeros(4), y, z] + centre, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([1.0, 0.0, 0.0], (4, 1)),
                np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]))


def _box(lo, hi, radius=0.002) -> Part:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return rounded_box(hi - lo, (lo + hi) / 2, radius)


def desk_top(stage, work: Path, lo, hi) -> None:
    """The simulated desk box with its edges eased by 1 mm, veneered on top, its edge band running along each side."""
    top = _box(lo, hi, 0.001)
    side = np.abs(top.n[:, 2]) < 0.7
    along = np.where(np.abs(top.n[:, 0]) > np.abs(top.n[:, 1]), top.v[:, 1] - hi[1], top.v[:, 0] - hi[0])
    uv = np.where(side[:, None], np.c_[0.31 + top.v[:, 2], along], top.v[:, :2] - lo[:2])
    oak = oak_maps(work, (hi - lo)[:2])
    # Oiled rather than lacquered: half the usual reflection, or the window burns the far end of the top out.
    material = omni_surface(stage, "/World/Looks/DeskOak", diffuse_reflection_weight=1.0,
                            diffuse_reflection_color_image=oak["albedo"], specular_reflection_weight=0.5,
                            specular_reflection_roughness_image=oak["roughness"], geometry_normal_image=oak["normal"])
    write_mesh(stage, "/World/Desk/top", top.v, top.f, top.n, uv, material, tile=(hi - lo)[:2])


def paper_material(stage, name: str, albedo: Path, through: float):
    """One face of 80 g/m2 copy paper: matt, passing the share ``through`` of the light, except where toner stops it."""
    return omni_surface(stage, f"/World/Looks/{name}", diffuse_reflection_weight=1.0, diffuse_reflection_color_image=albedo,
                        specular_reflection_weight=0.35, specular_reflection_roughness=0.62,
                        thin_walled=True, enable_diffuse_transmission=True, subsurface_weight=through,
                        subsurface_transmission_color_image=albedo, subsurface_scattering_color_image=albedo)


def furnish(stage, work: Path, font: Path, props: dict) -> None:
    """Sideboard, binders and archive boxes under the window; mug, pen, tray, pencils and notes on the desk."""
    def put(name, part, material, tile=1.0):
        write_mesh(stage, f"/World/Office/{name}", part.v, part.f, part.n, part.uv, material, tile=tile)

    def paint(name, color, roughness, **more):
        return _material(stage, name, color=color, roughness=roughness, **more)

    walnut = _material(stage, "Walnut", textures=dict(
        albedo=(TEXTURES / "walnut_veneer/walnut_veneer_diff_2k.jpg", (0.80, 0.85, 0.88, 1.0), (0.0, 0.0, 0.0, 0.0)),
        roughness=(TEXTURES / "walnut_veneer/walnut_veneer_rough_2k.jpg", (0.7, 0.7, 0.7, 1.0), (0.05, 0.05, 0.05, 0.0))))
    steel = paint("BlackSteel", (0.13, 0.13, 0.14), 0.42, metallic=0.6)
    chrome = paint("Chrome", (0.80, 0.80, 0.81), 0.22, metallic=1.0)
    brass = paint("Brass", (0.70, 0.55, 0.32), 0.34, metallic=1.0)
    paper = paint("StackedPaper", (0.90, 0.89, 0.85), 0.85)

    # the sideboard against the window wall
    x0, x1, y0, y1 = -1.14, -0.74, -1.42, -0.28
    put("sideboard_top", _box((x0, y0, SIDEBOARD - 0.024), (x1 + 0.006, y1, SIDEBOARD)), walnut)
    put("sideboard_body", _box((x0, y0 + 0.004, FLOOR + 0.07), (x1 - 0.022, y1 - 0.004, SIDEBOARD - 0.024)), walnut)
    put("sideboard_plinth", _box((x0, y0 + 0.03, FLOOR), (x1 - 0.06, y1 - 0.03, FLOOR + 0.07)), steel)
    width = (y1 - y0 - 0.008) / 3
    for k in range(3):
        y = y0 + 0.004 + k * width
        door = _box((x1 - 0.022, y + 0.0015, FLOOR + 0.075), (x1 - 0.003, y + width - 0.0015, SIDEBOARD - 0.028), 0.0015)
        put(f"sideboard_door{k}", door._replace(uv=door.uv + [0.0, 0.29 * k]), walnut)
        grip = [(x1 - 0.003, y + 0.05, SIDEBOARD - z) for z in (0.09, 0.21)]
        reach = np.array([0.022, 0.0, 0.0])
        put(f"sideboard_grip{k}", tube([grip[0], grip[0] + reach, grip[1] + reach, grip[1]], 0.004), brass)

    # lever-arch binders, the last one leaning on the others
    depth, thick, high = 0.285, 0.078, 0.318
    boards = [paint(f"Binder{k}", c, 0.62) for k, c in enumerate(((0.16, 0.22, 0.28), (0.42, 0.20, 0.16), (0.17, 0.24, 0.20)))]
    tilt = 7.0
    for k, title in enumerate(("INVOICES", "PAYROLL", "SUPPLIERS", "MINUTES")):
        label = _material(stage, f"BinderLabel{k}", roughness=0.7, textures=dict(albedo=(
            _card(work, f"binder{k}", ((title, 7), ("20" + str(22 + k), 10)), font, (52, 110)), None, None)))
        turn, foot = np.eye(3), np.array([x0 + 0.02, -1.395 + k * (thick + 0.001), SIDEBOARD])
        if k == 3:
            turn, foot = _turn(0, tilt), foot + [0.0, high * np.sin(np.radians(tilt)), 0.0]
        put(f"binder{k}", _box((0, 0, 0), (depth, thick, high), 0.003).moved(foot, turn), boards[k % 3])
        put(f"binder{k}_label", _facing_x((depth + 0.0004, thick / 2, 0.215), 0.052, 0.11).moved(foot, turn), label)
        ring = np.linspace(0, 2 * np.pi, 33)[:-1]
        hole = np.c_[np.full(32, depth), thick / 2 + 0.013 * np.cos(ring), 0.075 + 0.013 * np.sin(ring)]
        put(f"binder{k}_ring", tube(hole, 0.0022, closed=True).moved(foot, turn), chrome)

    # two archive boxes under the sill
    for k, (title, color, yaw) in enumerate((("CONTRACTS A-K", (0.30, 0.33, 0.30), 0.0),
                                             ("CONTRACTS L-Z", (0.36, 0.34, 0.29), -3.0))):
        board = paint(f"ArchiveBox{k}", color, 0.8)
        at, turn = np.array([-0.98, -0.72, SIDEBOARD + 0.112 * k]), _turn(2, yaw)
        put(f"archive{k}", _box((-0.125, -0.165, 0.0), (0.125, 0.165, 0.108)).moved(at, turn), board)
        put(f"archive{k}_lid", _box((-0.128, -0.168, 0.072), (0.128, 0.168, 0.112)).moved(at, turn), board)
        label = _material(stage, f"ArchiveLabel{k}", roughness=0.7, textures=dict(albedo=(
            _card(work, f"archive{k}", ((title, 6),), font, (70, 22)), None, None)))
        put(f"archive{k}_holder", _box((0.125, -0.038, 0.022), (0.127, 0.038, 0.050), 0.0008).moved(at, turn), brass)
        put(f"archive{k}_label", _facing_x((0.1274, 0.0, 0.036), 0.070, 0.022).moved(at, turn), label)

    # a sill-length linen curtain drawn to the side of the window
    y, z = np.linspace(-1.46, -1.03, 220), np.linspace(0.225, 1.60, 50)
    phase = 2 * np.pi * (y / 0.074 + 0.55 * np.sin(17 * y))[None] + 0.5 * np.sin(2.1 * z)[:, None]
    linen = height_field(y, z, (0.019 + 0.008 * np.sin(29 * y))[None] * np.sin(phase) + 0.005 * np.sin(2.3 * phase))
    put("curtain", linen.moved((-1.075, 0.0, 0.0), [[0, 0, 1], [1, 0, 0], [0, 1, 0]]),
        paint("Linen", (0.86, 0.83, 0.77), 0.95))
    view = work / "print.png"                                   # the picture in the room's empty frame
    ImageEnhance.Color(landscape(1080, 760)).enhance(0.55).save(view)
    put("print", _facing_x((-1.1135, 0.90, 0.80), 0.54, 0.38), _material(
        stage, "FramedPrint", roughness=0.6, textures=dict(albedo=(view, None, None))))
    put("curtain_rod", tube([(-1.075, -1.55, 1.61), (-1.075, 0.55, 1.61)], 0.010), steel)

    # the mug, with coffee
    x, y = props["mug"]
    glaze = paint("Mug", (0.80, 0.79, 0.75), 0.22, clearcoat=0.5)
    put("mug", lathe([(0, 0.003), (0.030, 0.003), (0.031, 0), (0.035, 0), (0.0385, 0.003), (0.0415, 0.009), (0.042, 0.016),
                      (0.042, 0.092), (0.0415, 0.0943), (0.0403, 0.095), (0.0391, 0.0943), (0.0386, 0.092), (0.0386, 0.014),
                      (0.034, 0.007), (0, 0.006)]).moved((x, y, 0)), glaze)
    bow = np.radians(np.linspace(-100, 100, 41))
    put("mug_handle", tube(np.c_[0.040 + 0.030 * np.cos(bow), 0 * bow, 0.050 + 0.027 * np.sin(bow)], 0.0052, 20)
        .moved((x, y, 0)), glaze)
    put("coffee", lathe([(0.0386, 0.078), (0, 0.078)]).moved((x, y, 0)), paint("Coffee", (0.12, 0.07, 0.04), 0.06))

    # a ballpoint pen
    x, y, yaw = props["pen"]
    lie = _turn(2, yaw) @ _turn(1, 90)
    put("pen", lathe([(0, -0.070), (0.0032, -0.070), (0.0044, -0.066), (0.0048, 0.030), (0.0046, 0.048), (0.0030, 0.058)])
        .moved((x, y, 0.0051), lie), paint("PenBody", (0.05, 0.07, 0.16), 0.3, clearcoat=0.5))
    metal = [lathe([(0.0030, 0.058), (0.0012, 0.0665), (0.0004, 0.070), (0, 0.070)]),
             lathe([(0.00485, -0.012), (0.0051, -0.0115), (0.0051, -0.0085), (0.00485, -0.008)]),
             lathe([(0, -0.077), (0.0022, -0.077), (0.0022, -0.070)]),
             _box((-0.0072, -0.0016, -0.066), (-0.0060, 0.0016, -0.026), 0.0005)]
    put("pen_metal", merge(metal).moved((x, y, 0.0051), lie), chrome)

    # a two-tier letter tray, open towards the chair, with the post in it
    lo, hi = np.array([-0.43, 0.29, 0.0]), np.array([-0.09, 0.54, 0.0])
    for k, sheets in enumerate(((0.014, 1.5), (0.006, -2.5))):
        z = 0.072 * k
        walls = [_box((lo[0], lo[1], z), (hi[0], hi[1], z + 0.002), 0.0008),
                 _box((lo[0], lo[1], z), (lo[0] + 0.002, hi[1], z + 0.05), 0.0008)]
        walls += [_box((lo[0], y, z), (hi[0], y + 0.002, z + 0.05), 0.0008) for y in (lo[1], hi[1] - 0.002)]
        put(f"tray{k}", merge(walls), steel)
        put(f"tray{k}_post", _box((-0.1485, -0.105, 0), (0.1485, 0.105, sheets[0]), 0.0004)
            .moved(((lo[0] + hi[0]) / 2 + 0.006, (lo[1] + hi[1]) / 2, z + 0.002), _turn(2, sheets[1])), paper)
    put("tray_legs", merge(_box((x, y, 0.048), (x + 0.012, y + 0.002, 0.074), 0.0008) for x in (lo[0] + 0.02, hi[0] - 0.032)
                           for y in (lo[1], hi[1] - 0.002)), steel)

    # pencils in a cup, and sticky notes
    at = np.array([0.0, 0.30, 0.0])
    put("cup", lathe([(0, 0), (0.036, 0), (0.0375, 0.002), (0.0375, 0.098), (0.0368, 0.100), (0.0350, 0.100), (0.0345, 0.098),
                      (0.0345, 0.004), (0, 0.004)]).moved(at), paint("CupGlaze", (0.27, 0.34, 0.35), 0.35, clearcoat=0.3))
    lead = paint("PencilLead", (0.10, 0.10, 0.10), 0.5)
    wood = paint("PencilWood", (0.72, 0.55, 0.38), 0.7)
    for k, (turn, color, length) in enumerate(((0.3, (0.66, 0.48, 0.13), 0.172), (1.7, (0.13, 0.24, 0.19), 0.160),
                                               (2.6, (0.52, 0.16, 0.12), 0.150), (4.0, (0.66, 0.48, 0.13), 0.165),
                                               (5.2, (0.12, 0.13, 0.15), 0.176))):
        out = np.array([np.cos(turn), np.sin(turn), 0.0])
        foot, rim = at - 0.022 * out + [0, 0, 0.0065], at + 0.0305 * out + [0, 0, 0.100]
        d = (rim - foot) / np.linalg.norm(rim - foot)
        put(f"pencil{k}", tube([foot, foot + length * d], 0.0036, 6), paint(f"Pencil{k}", color, 0.4))
        put(f"pencil{k}_wood", tube([foot + length * d, foot + (length + 0.011) * d], [0.0036, 0.0012]), wood)
        put(f"pencil{k}_lead", tube([foot + (length + 0.011) * d, foot + (length + 0.015) * d], [0.0012, 0.0003]), lead)
    put("notes", _box((-0.038, -0.038, 0.0), (0.038, 0.038, 0.011), 0.0004).moved((0.22, 0.13, 0.0), _turn(2, 14)),
        paint("StickyNotes", (0.88, 0.78, 0.42), 0.85))
