"""Procedural finishes laid over the solved meshes. Points, faces and transforms stay as captured."""

import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation

from demos.food.lemon_tea.maps import mix, step
from demos.industrial.wrap_and_solder_wire_leads.surfaces import strokes
from litchisim.render.finish import normal_map
from litchisim.render.ovrtx.film import omni_surface, vec3
from litchisim.render.ovrtx.solids import box_uv, crease_normals, unit

BENCH_SIZE = np.array([1.34, 0.948])  # metres covered by one bench map
CLOD_TILE = 0.032
SHELL_TILE = 0.24
SPILL = "surroundings_015"  # the crumbs already lying on the captured bench
PERLITE = 5  # palette row of the pale mineral aggregates in soil.py
# Outlines of the photographed blades in image fractions: petiole, tip, then (along, upper, lower) rows between them.
BLADES = {
    "broad": ((0.630, 0.529), (0.008, 0.486), [
        (0.00, 0.085, 0.970), (0.21, 0.090, 0.980), (0.36, 0.119, 0.964), (0.52, 0.179, 0.893), (0.65, 0.274, 0.786),
        (0.78, 0.350, 0.655), (0.90, 0.431, 0.536), (1.00, 0.482, 0.490)]),
    "young": ((0.375, 0.519), (0.984, 0.595), [
        (0.00, 0.092, 0.970), (0.21, 0.080, 0.945), (0.41, 0.107, 0.915), (0.59, 0.167, 0.880), (0.77, 0.286, 0.795),
        (0.87, 0.429, 0.667), (0.95, 0.536, 0.624), (1.00, 0.592, 0.598)]),
}


def noise(rng, shape, sigma):
    """Unit-variance tileable noise, drawn on the coarsest grid that resolves it and enlarged smoothly."""
    sigma = np.broadcast_to(np.asarray(sigma, float), 2)
    small = [max(8, int(np.ceil(n / max(1, s / 2.5)))) for n, s in zip(shape, sigma, strict=True)]
    field = gaussian_filter(rng.standard_normal(small, np.float32), sigma * small / np.array(shape), mode="wrap", truncate=3)
    if tuple(small) != tuple(shape):
        rows, cols = small
        field = Image.fromarray(np.pad(field, 3, mode="wrap"))
        field = np.asarray(field.resize(shape[::-1], Image.BICUBIC, box=(3, 3, cols + 3, rows + 3)))
    return (field - field.mean()) / field.std()


class Finishes:
    """OmniSurface looks and their maps, written next to the environment layer."""

    def __init__(self, stage, folder):
        self.stage, self.folder = stage, folder
        folder.mkdir(parents=True, exist_ok=True)

    def plain(self, name, color, roughness, metalness=0.0, **inputs):
        return omni_surface(self.stage, f"/World/Looks/{name}", **(dict(
            diffuse_reflection_weight=1.0, diffuse_reflection_color=color,
            specular_reflection_roughness=roughness, metalness=metalness) | inputs))

    def mapped(self, name, color, roughness, height=None, pitch=1.0, wrap=True, **inputs):
        """Colour (sRGB) and roughness images, with relief whose height and ``pitch`` share a unit."""
        def save(kind, image):
            path = self.folder / f"{name}_{kind}.png"
            Image.fromarray(np.uint8(np.clip(image, 0, 1) * 255 + 0.5)).save(path, compress_level=1)
            return path

        files = dict(diffuse_reflection_color_image=save("color", color),
                     specular_reflection_roughness_image=save("rough", roughness))
        if height is not None:
            files["geometry_normal_image"] = save("normal", normal_map(height, pitch, wrap=wrap))
        return omni_surface(self.stage, f"/World/Looks/{name}",
                            **(dict(diffuse_reflection_weight=1.0) | files | inputs))


def oak(shape, pitch, boards, seed, *, seams=True):
    """Weathered boards along the image columns: colour, roughness and height in millimetres."""
    rng = np.random.default_rng(seed)
    h, w = shape
    x, y = np.arange(w, dtype=np.float32) * pitch, np.arange(h, dtype=np.float32) * pitch
    width = h * pitch / boards
    row = np.minimum((y / width).astype(int), boards - 1)
    across = (y - row * width)[:, None].astype(np.float32)
    drift = noise(rng, shape, (22, 420)) * 0.0042 + noise(rng, shape, (7, 130)) * 0.0009
    heart = np.float32(rng.uniform(-0.35, 1.35, boards) * width)[row, None]
    crown = np.float32(rng.uniform(0.1, 0.9, boards) * w * pitch)[row, None]
    ring = np.hypot(across - heart, 0.010 + 0.055 * abs(x[None] - crown)) + drift
    phase = (ring / 0.0062) % 1.0
    late = step(phase, 0.35, 0.92) * (1 - step(phase, 0.93, 1.0))  # soft early wood, then a crisp dark line
    fibre, pores = noise(rng, shape, (0.7, 38)), noise(rng, shape, (0.8, 13))
    pores = step(pores, 1.5, 2.6)
    tone = np.float32(rng.uniform(-1, 1, boards))[row, None] + 0.35 * noise(rng, shape, (60, 500))
    color = mix([0.632, 0.548, 0.455], [0.462, 0.378, 0.305], 0.62 * late + 0.10 * fibre)
    color = color * (1 + 0.075 * tone[..., None] + 0.030 * fibre[..., None])
    color = mix(color, [0.27, 0.19, 0.13], 0.55 * pores)
    height = -0.045 * late - 0.07 * pores + 0.012 * fibre
    rough = 0.56 + 0.05 * fibre + 0.09 * pores - 0.05 * late
    if seams:
        gap = np.minimum(across, width - across)
        gap = gap + 0.00035 * noise(rng, shape, (2, 45))
        color = color * (0.72 + 0.28 * step(gap, 0.0008, 0.0050))[..., None]
        color = mix(color, [0.055, 0.041, 0.030], 1 - step(gap, 0.0006, 0.0013))
        height = height - 0.9 * (1 - step(gap, 0.0004, 0.0021))
    return color, rough, height


def bench_top(finishes):
    """Boards with soil worked into the grain, mineral rings from wet pots, and old cuts."""
    shape, pitch = (4346, 6144), BENCH_SIZE[0] / 6144
    color, rough, height = oak(shape, pitch, 7, 61)
    rng = np.random.default_rng(118)
    x = np.float32(np.arange(shape[1]) * pitch - BENCH_SIZE[0] / 2)[None]
    y = np.float32(BENCH_SIZE[1] / 2 - np.arange(shape[0]) * pitch + 0.024)[:, None]
    broad, mid, speck = noise(rng, shape, (70, 260)), noise(rng, shape, (9, 60)), noise(rng, shape, 1.5)
    work = np.exp(-((x / 0.36) ** 2 + ((y + 0.02) / 0.21) ** 2))
    dirt = step(0.55 * broad + 0.35 * mid + 1.3 * work, 0.45, 2.5) * (0.66 + 0.16 * speck)
    color = mix(color, [0.215, 0.160, 0.118], 0.66 * np.clip(dirt, 0, 1))
    grains = step(speck + 0.95 * work + 0.40 * broad, 2.7, 3.9)
    color = mix(color, [0.165, 0.115, 0.080], 0.8 * grains)
    for cx, cy, r in ((-0.262, -0.082, 0.047), (0.238, 0.108, 0.062), (0.030, -0.176, 0.054), (-0.05, 0.19, 0.062)):
        d = np.hypot(x - cx, y - cy) + 0.0009 * mid
        arc = np.clip(0.55 + 0.45 * np.roll(broad, int(cx * 9000), 1), 0, 1)
        color = mix(color, [0.70, 0.64, 0.54], 0.30 * arc * np.exp(-((d - r) / 0.0016) ** 2))
        color = color * (1 - 0.14 * arc * np.exp(-((d - r + 0.004) / 0.0045) ** 2))[..., None]
    cuts = strokes(7, shape, 330, (60, 900), 2, 0.05)
    color = mix(color, [0.67, 0.555, 0.42], 0.34 * cuts)
    return finishes.mapped("BenchTop", color, rough + 0.12 * dirt, height - 0.06 * cuts, pitch * 1e3, wrap=False,
                           specular_reflection_weight=0.55)


def _wall(rows, cols, levels):
    """Texture coordinates over a pot outline: turns around the axis, and millimetres along the profile."""
    v = 1 - (np.arange(rows) + 0.5) / rows
    return np.float32(np.arange(cols) / cols)[None], np.float32(v * levels[-1])[:, None]


def bisque(finishes, levels, name="Bisque", *, shape=(2048, 4608), seed=29, age=1.0):
    """Unglazed clay: throwing lines, a rubbed rim, lime bloom above the foot, and splashes of mix."""
    rng = np.random.default_rng(seed)
    u, s = _wall(*shape, levels)
    lip, foot = levels[2:6], levels[5:7]
    pitch = levels[-1] / shape[0]
    broad, mid, fine = noise(rng, shape, (150, 190)), noise(rng, shape, (21, 30)), noise(rng, shape, 2.6)
    pit = step(noise(rng, shape, 1.7), 2.0, 3.0)
    turning = noise(rng, shape, (3.2, 900))
    color = mix([0.625, 0.430, 0.340], [0.715, 0.535, 0.440], 0.5 + 0.30 * broad + 0.16 * mid)
    sand = noise(rng, shape, 1.2)
    color = color * (1 + 0.010 * turning + 0.024 * fine + 0.022 * sand)[..., None]
    outside = step(s, lip[0], lip[1])
    up = np.clip((foot[1] - s) / (foot[1] - foot[0]), 0, 1)  # 0 at the foot, 1 below the rim
    tide = 0.21 + 0.10 * noise(rng, (8, shape[1]), (1, 260))[:1]  # the drying line wanders around the pot
    bloom = step(0.45 * mid + 0.75 * broad + 0.22 * fine - 4.2 / age * abs(up - tide), -0.95, 1.25) * outside
    color = mix(color, [0.830, 0.770, 0.700], 0.68 * bloom)
    damp = (1 - step(up + 0.045 * mid + 0.03 * broad, 0.02, 0.15)) * outside
    color = mix(color, [0.445, 0.290, 0.215], 0.55 * damp)
    edge = np.exp(-((s - lip[1]) / 1.7) ** 2) + np.exp(-((s - lip[2]) / 1.5) ** 2)
    rub = step(edge + 0.26 * mid + 0.12 * fine, 0.56, 0.98)
    color = mix(color, [0.835, 0.680, 0.575], 0.72 * rub)
    chips = step(edge + 0.55 * noise(rng, shape, (8, 10)), 2.10, 2.45)
    color = mix(color, [0.605, 0.395, 0.300], 0.8 * chips)
    soil = step(noise(rng, shape, (9, 12)) + 0.5 * fine + 0.5 * np.exp(-((s - lip[0] + 9) / 7) ** 2) - 0.6 * edge, 2.0, 3.4)
    inner = (1 - outside) * step(0.3 * mid + 0.3 * broad + (24 - s) / 14, -0.6, 1.1)
    color = mix(color, [0.150, 0.100, 0.070], np.clip(0.78 * soil + 0.62 * inner, 0, 0.92))
    smear = step(0.8 * noise(rng, shape, (34, 90)) + 0.35 * mid + 0.12 * fine - 0.5 * abs(up - 0.75), 0.95, 2.6) * outside
    color = mix(color, [0.300, 0.215, 0.160], 0.55 * smear)
    cuts = strokes(3, shape, 120, (30, 420), 3, 0.25)
    color = mix(color, [0.80, 0.66, 0.57], 0.42 * cuts * outside)
    height = 0.012 * turning + 0.014 * fine + 0.010 * sand - 0.075 * pit - 0.16 * chips + 0.025 * bloom - 0.04 * cuts + 0.05 * soil
    rough = 0.80 + 0.05 * mid + 0.08 * bloom - 0.10 * rub - 0.12 * damp
    return finishes.mapped(name, color, rough, height, pitch, specular_reflection_weight=0.45)


def moulded(finishes, levels):
    """A reused nursery pot: satin polypropylene, scuffed proud edges, dried mix near the lip."""
    shape = (1536, 3072)
    rng = np.random.default_rng(87)
    u, s = _wall(*shape, levels)
    lip, foot = levels[2:6], levels[5:7]
    outside = step(s, lip[0], lip[1])
    up = np.clip((foot[1] - s) / (foot[1] - foot[0]), 0, 1)
    broad, mid, fine = noise(rng, shape, 120), noise(rng, shape, (14, 22)), noise(rng, shape, 1.5)
    color = np.ones((*shape, 3), np.float32) * [0.300, 0.355, 0.312] * (1 + 0.035 * broad + 0.018 * fine)[..., None]
    edge = np.exp(-((s - lip[1]) / 1.3) ** 2) + np.exp(-((s - lip[2]) / 1.3) ** 2) + 0.8 * np.exp(-(up / 0.035) ** 2)
    scuff = step(edge + 0.30 * mid + 0.12 * fine, 0.62, 1.12) * outside
    cuts = strokes(21, shape, 260, (12, 150), 1, 0.05) * outside
    color = mix(color, [0.56, 0.61, 0.57], np.clip(0.50 * scuff + 0.30 * cuts, 0, 0.8))
    dust = step(0.55 * mid + 0.6 * broad + 0.3 * fine + 1.1 * np.exp(-((up - 1) / 0.22) ** 2), 0.55, 2.4) * outside
    dust = np.maximum(dust, (1 - outside) * step(0.45 * mid + 0.4 * broad + (30 - s) / 26, -0.7, 1.0))
    color = mix(color, [0.330, 0.250, 0.180], 0.62 * dust)
    ribs = sum(np.exp(-((up - k) / 0.007) ** 2) for k in (0.30, 0.335, 0.80)) * outside
    seam = np.exp(-((((u * 2) % 1) - 0.31) / 0.0016) ** 2) * outside
    height = 0.10 * ribs + 0.05 * seam + 0.006 * fine - 0.02 * cuts + 0.02 * dust
    rough = 0.42 + 0.24 * dust + 0.14 * scuff + 0.10 * cuts + 0.025 * mid
    return finishes.mapped("Moulded", color, rough, height, levels[-1] / shape[0])


def aggregate(finishes, index, tint):
    """Coarse mix at grain scale: crumbs, bark fibre and mineral flecks, or pitted perlite."""
    shape, pitch = (1024, 1024), CLOD_TILE * 1e3 / 1024
    rng = np.random.default_rng(400 + index)
    lumps, crumbs, fine = noise(rng, shape, 44), noise(rng, shape, 13), noise(rng, shape, 3.0)
    if index == PERLITE:
        cells = step(noise(rng, shape, 5), 0.9, 1.9)
        color = mix([0.835, 0.815, 0.760], [0.70, 0.665, 0.590], 0.45 + 0.25 * lumps + 0.12 * fine)
        color = mix(color, [0.37, 0.30, 0.235], 0.55 * cells + 0.35 * step(lumps, 0.7, 1.9))
        return finishes.mapped("Perlite", color, 0.82 + 0.04 * fine, 0.16 * lumps - 0.16 * cells + 0.03 * fine, pitch,
                               specular_reflection_weight=0.4)
    base = np.sqrt(np.asarray(tint)) * [0.66, 0.68, 0.71]  # captured linear tint, taken towards damp peat
    fibre = noise(rng, shape, (2.0, 26))
    bark = 1.0 if index in (2, 6) else 0.0
    shade = 1 + 0.20 * lumps + 0.19 * crumbs + 0.17 * fine + 0.13 * bark * fibre
    color = base * np.clip(shade, 0.35, 1.8)[..., None]
    straw = step(noise(rng, shape, (2.2, 34)) + 0.25 * fine, 2.3, 2.9)
    color = mix(color, [0.50, 0.37, 0.235], 0.62 * straw)
    color = mix(color, [0.70, 0.66, 0.58], 0.75 * step(noise(rng, shape, 3.2), 3.0, 3.5))
    height = 0.34 * lumps + 0.19 * crumbs + 0.055 * fine + 0.06 * bark * fibre
    return finishes.mapped(f"Mix{index}", color, 0.87 - 0.05 * crumbs, height, pitch, specular_reflection_weight=0.35)


def root_bark(finishes):
    """Pale corky roots, striated along their length and stained where mix has clung."""
    shape = (1024, 512)
    rng = np.random.default_rng(16)
    along, mid, fine = noise(rng, shape, (60, 2.4)), noise(rng, shape, (30, 18)), noise(rng, shape, 1.4)
    stain = noise(rng, shape, (90, 40)) + 0.60 * mid + 0.20 * along + 0.15 * fine
    color = mix([0.810, 0.745, 0.625], [0.665, 0.570, 0.445], 0.42 + 0.09 * along + 0.20 * mid + 0.05 * fine)
    color = mix(color, [0.360, 0.265, 0.190], 0.60 * step(stain, 0.2, 2.6))
    color = mix(color, [0.200, 0.140, 0.100], 0.70 * step(noise(rng, shape, (7, 9)) + 0.5 * stain, 2.3, 3.2))
    return finishes.mapped("RootBark", color, 0.66 + 0.05 * mid, 0.009 * along + 0.010 * fine + 0.035 * mid, 0.024,
                           subsurface_weight=0.0, specular_reflection_weight=0.6)


def green_stem(finishes):
    """Young epidermis over a corky crown, with lenticels and faint ridges."""
    shape = (1536, 512)
    rng = np.random.default_rng(55)
    v = (1 - (np.arange(shape[0]) + 0.5) / shape[0])[:, None]
    along, mid, fine = noise(rng, shape, (90, 3.2)), noise(rng, shape, (26, 20)), noise(rng, shape, 1.6)
    color = mix([0.435, 0.475, 0.315], [0.535, 0.580, 0.400], 0.45 + 0.20 * along + 0.16 * mid)
    cork = 1 - step(v + 0.055 * mid + 0.03 * along, 0.16, 0.50)
    color = mix(color, [0.505, 0.400, 0.255], 0.85 * cork)
    pores = step(noise(rng, shape, (2.4, 5.5)), 2.5, 3.1)
    color = mix(color, [0.70, 0.66, 0.46], 0.65 * pores)
    node = np.exp(-((v - 0.60 - 0.020 * noise(rng, (8, shape[1]), (1, 60))[:1]) / 0.006) ** 2) * step(mid, -0.6, 0.9)
    color = color * (1 - 0.22 * node)[..., None]
    height = 0.022 * along + 0.035 * pores - 0.03 * node + 0.03 * cork * fine
    return finishes.mapped("Stem", color, 0.45 + 0.24 * cork + 0.03 * mid, height, 0.05)


def leaf(finishes, name, folder, photo):
    """One blade flattened from petiole (u = 0) to tip, so an oval mesh carries whole veins and no backdrop."""
    source = np.asarray(Image.open(folder / f"{photo}.png").convert("RGB"), np.float32) / 255
    (px, py), (tx, ty), rows = BLADES[photo]
    at, upper, lower = np.transpose(rows)
    along, across = np.linspace(0, 1, 2048), np.linspace(-1, 1, 1024)[:, None]
    middle, side = py + (ty - py) * along, across / np.sqrt(np.maximum(1 - (2 * along - 1) ** 2, 0.02))
    side = 0.93 * np.clip(side, -1, 1)
    y = middle - np.minimum(side, 0) * (np.interp(along, at, upper) - middle) + np.maximum(side, 0) * (
        np.interp(along, at, lower) - middle)
    x = np.broadcast_to(px + (tx - px) * along, y.shape)
    grid = [y * source.shape[0] - 0.5, x * source.shape[1] - 0.5]
    color = np.dstack([map_coordinates(source[..., k], grid, order=3, mode="nearest") for k in range(3)])
    rng = np.random.default_rng(12)
    veins = gaussian_filter(color @ np.array([0.35, 0.55, 0.10], np.float32), 1.5)
    cells = noise(rng, veins.shape, 2.2)
    color = color * (1.06 + 0.04 * noise(rng, veins.shape, 60) + 0.018 * cells)[..., None]
    return finishes.mapped(name, color, 0.42 + 0.03 * noise(rng, veins.shape, 9), 0.42 * veins + 0.003 * cells, 0.031,
                           wrap=False, coat_weight=0.12, coat_roughness=0.28)


def shell(finishes, name, color, roughness, *, wear=1.0, **inputs):
    """Handled robot covers: fine moulding grain, dull finger marks and hairline scratches."""
    shape = (2048, 2048)
    rng = np.random.default_rng(sum(map(ord, name)))
    smear, mid, grain = noise(rng, shape, (90, 60)), noise(rng, shape, (14, 24)), noise(rng, shape, 1.3)
    cuts = strokes(len(name), shape, int(130 * wear), (30, 340), 1, 0.12)
    marks = step(0.8 * smear + 0.35 * mid, 0.7, 2.2)
    image = np.ones((*shape, 3), np.float32) * color * (1 + 0.010 * smear + 0.005 * grain)[..., None]
    image = image * (1 - wear * (0.045 * marks + 0.10 * cuts))[..., None]
    return finishes.mapped(name, image, roughness + wear * (0.10 * marks + 0.10 * cuts) + 0.02 * mid,
                           0.004 * grain - 0.008 * cuts, SHELL_TILE * 1e3 / 2048, **inputs)


# ------------------------------------------------------------------------------------------------ captured meshes
class Captured:
    """Adds coordinates, crease normals and a binding above the captured mesh prims."""

    def __init__(self, stage, root, manifest, poses):
        self.stage, self.root, self.poses = stage, root, poses
        self.items = {o["name"]: o for o in manifest["objects"]}

    def read(self, name):
        source = Usd.Stage.Open(str(self.root / self.items[name]["asset"]))
        mesh = UsdGeom.Mesh(source.GetPrimAtPath("/Asset/Geometry"))
        tint = UsdShade.Shader(source.GetPrimAtPath("/Asset/Looks/Material/Surface")).GetInput("diffuseColor").Get()
        return (np.array(mesh.GetPointsAttr().Get(), float),
                np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3), tint)

    def placed(self, name, points):
        pose = self.poses[self.items[name]["index"]]
        return Rotation.from_quat(pose[3:]).apply(points) + pose[:3]

    def bind(self, name, look, normals=None, uv=None):
        prim = self.stage.OverridePrim(f"/World/{self.items[name]['prim_name']}/Geometry")
        corner = {"interpolation": UsdGeom.Tokens.faceVarying}
        if normals is not None:
            attr = prim.CreateAttribute("normals", Sdf.ValueTypeNames.Normal3fArray, custom=False)
            attr.Set(vec3(normals.reshape(-1, 3)))
            attr.SetMetadata("interpolation", corner["interpolation"])
        if uv is not None:
            attr = prim.CreateAttribute("primvars:st", Sdf.ValueTypeNames.TexCoord2fArray, custom=False)
            attr.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), np.float32)))
            attr.SetMetadata("interpolation", corner["interpolation"])
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(look)

    def hide(self, name):
        self.stage.OverridePrim(f"/World/{self.items[name]['prim_name']}").SetActive(False)


def _turns(angle):
    """Corner angles as turns, continuous across the seam within each triangle."""
    u = angle / (2 * np.pi) % 1.0
    return np.where(u - u.min(1, keepdims=True) > 0.5, u - 1.0, u)


def _outline(rings):
    """Millimetres along a pot outline, from the inner foot over the rim to the outer foot."""
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(rings, axis=0), axis=1))] * 1e3


def _pot(captured, name, look):
    v, f, _ = captured.read(name + "_outside")
    p = captured.placed(name + "_outside", v)
    p[:, :2] -= captured.poses[captured.items[name + "_bed"]["index"], :2]
    segments = 48
    first = p[::segments]
    levels = _outline(np.c_[np.linalg.norm(first[:, :2], axis=1), first[:, 2]])
    ring = f // segments
    uv = np.dstack([_turns(np.arctan2(p[f][..., 1], p[f][..., 0])), levels[ring] / levels[-1]])
    material = look(levels)
    captured.bind(name + "_outside", material, crease_normals(v, f, 50), uv)
    captured.bind(name + "_bed", material, uv=np.full((len(captured.read(name + "_bed")[1]), 3, 2), 0.03))


def _capsule(captured, name, look, turn=1.0):
    v, f, _ = captured.read(name)
    flip = np.sign((captured.placed(name, np.array([[0, 0, 1.0]])) - captured.placed(name, np.zeros((1, 3))))[0, 2]) or 1
    z = flip * v[:, 2]
    uv = np.dstack([_turns(np.arctan2(v[f][..., 1], v[f][..., 0])) * turn, ((z - z.min()) / np.ptp(z))[f]])
    captured.bind(name, look, crease_normals(v, f, 60), uv)


def _box(captured, name, look, tile, *, angle=32, facet=0.0, offset=(0.0, 0.0), scale=1.0):
    v, f, _ = captured.read(name)
    flat = unit(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]))[:, None].repeat(3, 1)
    normals = unit(crease_normals(v, f, angle) * (1 - facet) + flat * facet)
    uv = box_uv(v[f].reshape(-1, 3), flat.reshape(-1, 3)) * scale / np.asarray(tile) + offset
    captured.bind(name, look, normals, uv)


def dress(stage, folder, root, manifest, leaves):
    """Bind every captured mesh to a finish that moves with it."""
    import h5py

    with h5py.File(root / manifest["trajectory"]) as data:
        poses = data["world_from_object_xyzw"][0]
    finishes, captured = Finishes(stage, folder), Captured(stage, root, manifest, poses)
    _box(captured, "potting_bench", bench_top(finishes), BENCH_SIZE, offset=(0.5, 0.5))
    _pot(captured, "planter", lambda levels: bisque(finishes, levels))
    _pot(captured, "nursery", lambda levels: moulded(finishes, levels))

    stem, bark = green_stem(finishes), root_bark(finishes)
    for name in ("plant_crown", "stem", "stalk_l", "stalk_r"):
        _capsule(captured, name, stem)
    # The two left blades join their stalks at +x, the others at -x.
    for name, photo, end in (("near_leaf", "broad", 1), ("far_leaf", "broad", 1), ("right_leaf", "young", -1),
                             ("bud", "young", -1)):
        v, f, _ = captured.read(name)
        uv = 0.5 - 0.5 * v[:, :2] / abs(v[:, :2]).max(0) * [end, 1]
        captured.bind(name, leaf(finishes, name.title().replace("_", ""), leaves, photo), crease_normals(v, f, 80), uv[f])

    white = shell(finishes, "ArmCover", [0.845, 0.850, 0.835], 0.40, coat_weight=0.18, coat_roughness=0.22)
    cast = shell(finishes, "Casting", [0.245, 0.262, 0.275], 0.50, wear=1.6)
    hand = shell(finishes, "HandCover", [0.735, 0.738, 0.728], 0.46, wear=1.3)
    pad = shell(finishes, "TouchPad", [0.500, 0.572, 0.610], 0.62, specular_reflection_weight=0.6)
    ring = shell(finishes, "Coupler", [0.330, 0.425, 0.465], 0.36, metalness=0.55)
    mixes, rng = {}, np.random.default_rng(3)
    for name in captured.items:
        if name.startswith("aggregate"):
            tint = tuple(np.round(captured.read(name)[2], 3))
            if tint not in mixes:
                kind = PERLITE if min(tint) > 0.3 else len(mixes) + 10 * (len(mixes) == PERLITE)
                mixes[tint] = aggregate(finishes, kind, tint)
            _box(captured, name, mixes[tint], CLOD_TILE, angle=75, facet=0.40, offset=rng.uniform(0, 1, 2))
        elif name.startswith("root_"):
            _capsule(captured, name, bark)
        elif name.startswith(("l_", "r_")):
            look = (pad if "tip_sensor" in name else ring if "coupler" in name
                    else cast if "link0" in name or "link7" in name else white if "panda" in name else hand)
            _box(captured, name, look, SHELL_TILE, scale=1.0 if "panda" in name else 2.0)
        elif name.startswith("surroundings") and name != SPILL:
            captured.hide(name)
    captured.hide("garden_wall")
    _box(captured, SPILL, next(iter(mixes.values())), CLOD_TILE, angle=75)
    return finishes
