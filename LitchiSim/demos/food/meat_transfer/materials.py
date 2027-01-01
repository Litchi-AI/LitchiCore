"""Object-space grain, wet muscle and brushed tool finishes for offline replay."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Sdf, UsdShade
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from demos.food.lime_slicing.citrus import material
from litchisim.engine.backend.custom.stock_topology import SLOTS

from .meat import REST, field

ATLAS = 0.28  # metres of tissue across the square 4K meat atlas


def _noise(rng, shape, sy=1, sx=None):
    # Resize a small periodic lattice for broad features, even on the 4K maps.
    h, w = shape
    f = rng.standard_normal((round(h / sy), round(w / (sx or sy))), dtype="f")
    if f.shape != shape:
        rows, cols = f.shape
        tiled = Image.fromarray(np.pad(f, 3, mode="wrap"))
        f = np.asarray(
            tiled.resize((w, h), Image.Resampling.BICUBIC, (3, 3, cols + 3, rows + 3))
        )
    return f


def _bake(
    stage, folder, name, base, relief, rough, metal=0.0, coat=0.0, coat_rough=0.15
):
    def save(suffix, values):
        Image.fromarray(np.clip(values, 0, 255).astype("uint8")).save(
            folder / f"{name}{suffix}.png", compress_level=2
        )

    save("", base)
    gy, gx = np.gradient(relief)
    normal = np.stack([-gx, gy, np.ones_like(gx)], axis=-1)
    normal *= (1 + gx**2 + gy**2)[..., None] ** -0.5
    save("_n", 127.5 + 127.5 * normal)
    save("_r", 255 * rough)
    mat = material(stage, folder, name, 0.4)
    path = mat.GetPath()
    surf = UsdShade.Shader.Get(stage, path.AppendChild("surface"))
    ty = Sdf.ValueTypeNames
    surf.CreateInput("metallic", ty.Float).Set(metal)
    surf.CreateInput("clearcoat", ty.Float).Set(coat)
    surf.CreateInput("clearcoatRoughness", ty.Float).Set(coat_rough)
    uv = UsdShade.Shader.Get(stage, path.AppendChild("texcoord"))
    tex = UsdShade.Shader.Define(stage, path.AppendChild("rough"))
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", ty.Asset).Set(Sdf.AssetPath(f"./{folder.name}/{name}_r.png"))
    tex.CreateInput("sourceColorSpace", ty.Token).Set("raw")
    tex.CreateInput("st", ty.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    tex.CreateInput("wrapS", ty.Token).Set("repeat")
    tex.CreateInput("wrapT", ty.Token).Set("repeat")
    tex.CreateOutput("r", ty.Float)
    surf.GetInput("roughness").ConnectToSource(tex.ConnectableAPI(), "r")
    return mat


def _grid(h, w):
    return np.meshgrid(
        np.linspace(-1, 1, w, dtype="f"), np.linspace(1, -1, h, dtype="f")
    )


def _block(stage, folder):
    rng = np.random.default_rng(2175)
    size = 4096
    x, y = _grid(size, size)
    shape = x.shape
    drift = _noise(rng, shape, 328)
    stain = _noise(rng, shape, 76)
    dust = _noise(rng, shape, 3)
    u, v = 0.94 * x + 0.23, y + 0.12
    r = np.hypot(u, v)
    a = np.arctan2(v, u)
    path = r + 0.021 * drift + 0.0034 * stain + 0.011 * np.sin(3 * a + 5 * r)
    phase = 214 * path + 3.4 * np.sin(23 * path) + 0.2 * dust
    late = (0.5 + 0.5 * np.cos(phase)) ** 5 * np.clip(0.75 + 0.4 * drift, 0.15, 1.3)
    rays = np.sin(1100 * a + 2 * stain) * np.minimum(1, r)
    # Chops follow the blade heading. A few long ones are deep enough to hold
    # shadow, with a pale crushed lip on one side.
    scars = Image.new("L", (size, size))
    draw = ImageDraw.Draw(scars)
    for i in range(2600):
        angle = rng.normal(0.08, 0.15) if i % 5 else rng.normal(1.1, 0.3)
        cx, cy = rng.normal([2215, 1690], [760, 690])
        length = 60 + rng.gamma(2.0, 95)
        dx, dy = length * np.sin(angle), length * np.cos(angle)
        deep = rng.random() ** 3
        draw.line((cx - dx, cy - dy, cx + dx, cy + dy),
                  fill=int(60 + 195 * deep), width=int(2 + 6 * deep))
    cuts = gaussian_filter(np.asarray(scars, dtype="f") / 255, 0.8)
    lip = np.clip(np.roll(cuts, 5, axis=1) - cuts, 0, 1)
    checks = Image.new("L", (size, size))
    draw = ImageDraw.Draw(checks)
    for angle in rng.uniform(0, 2 * np.pi, 11):
        # Drying checks open at the rim and close towards the heart.
        t = np.linspace(rng.uniform(0.62, 0.9), 1.02, 30)
        bend = angle + 0.012 * np.sin(rng.uniform(9, 21) * t + angle)
        line = np.c_[(t * np.cos(bend) + 1) * 2048, (1 - t * np.sin(bend)) * 2048]
        for i in range(29):
            draw.line([tuple(line[i]), tuple(line[i + 1])], fill=235, width=2 + i // 4)
    checks = gaussian_filter(np.asarray(checks, dtype="f") / 255, 1.1)
    wear = np.exp(-3.1 * ((x - 0.10) ** 2 + (y - 0.20) ** 2)) * (1 + 0.13 * stain)
    shade = (-17 * late + 6 * drift + 4 * stain + 2 * rays + 5 * dust - 92 * cuts
             + 34 * lip - 96 * checks + 27 * wear - 27 * (x * x + y * y) ** 2)
    relief = 0.10 * dust + 0.03 * rays - 0.13 * late - 1.9 * cuts + 0.5 * lip - 2.4 * checks
    rough = np.clip(0.56 + 0.05 * stain + 0.16 * cuts - 0.08 * wear, 0.36, 0.86)
    # Reserve the lower fifth of the atlas for long grain on the cylinder.
    side = (size // 4, size)
    fibre = _noise(rng, side, 210, 4)
    pore = _noise(rng, side, 24, 1)
    band = _noise(rng, side, 590, 62)
    shade = np.vstack([shade, -26 + 8 * band + 8 * fibre + 5 * pore])
    relief = np.vstack([relief, 0.071 * fibre + 0.045 * pore])
    rough = np.vstack([rough, 0.52 + 0.06 * fibre])
    base = np.float32([176, 142, 106]) + shade[..., None] * np.float32([1, 0.98, 0.86])
    return _bake(stage, folder, "endgrain", base, relief, rough)


def _mix(a, b, w):
    return a + (np.float32(b) - a) * np.clip(w, 0, 1)[..., None]


def _outer(rng, shape):
    """Trimmed surface: fine strands along the strip, silverskin and fat."""
    h, w = shape
    broad = _noise(rng, shape, 260, 420)
    cloud = _noise(rng, shape, 64, 110)
    bend = (15 * _noise(rng, shape, 190, 260) + 4 * cloud).astype(int)
    rows = (np.arange(h)[:, None] + bend) % h
    cols = np.broadcast_to(np.arange(w), shape)
    strand = _noise(rng, shape, 5, 150)[rows, cols]
    bundle = _noise(rng, shape, 22, 380)[rows, cols]
    fine = _noise(rng, shape, 2, 26)[rows, cols]
    c = 9 * broad + 6 * cloud + 7 * bundle + 5 * strand + 3 * fine
    base = np.float32([163, 77, 73]) + c[..., None] * np.float32([1, 0.86, 0.84])
    # The film thins out between bundles. Fat only sits in separate islands.
    film = np.clip(0.55 * broad + 0.28 * cloud - 0.32, 0, 1) * (0.62 + 0.16 * strand)
    base = _mix(base, [206, 157, 150], 0.72 * film)
    thread = np.clip(0.9 * strand + 0.7 * bundle - 1.35, 0, 1)
    base = _mix(base, [226, 194, 180], thread * np.clip(0.45 + 0.4 * cloud, 0, 0.8))
    edge = _noise(rng, shape, 210, 300) + 0.24 * cloud + 0.08 * strand + 0.05 * fine
    fat = np.clip((edge - 1.08) * 4, 0, 1)
    base = _mix(base, np.float32([226, 200, 176]) + 5 * cloud[..., None], fat)
    relief = 0.34 * strand + 0.12 * fine + 0.8 * bundle + 1.7 * cloud + 2.2 * fat
    rough = 0.27 + 0.03 * cloud + 0.02 * fine + 0.05 * film + 0.10 * fat
    return base, relief, rough


def _section(rng, shape):
    """Fresh cut face: fascicles end-on between thin, broken septa."""
    h, w = shape
    half = (h // 2, w // 2)
    yy, xx = np.indices(half, dtype="f")
    warp = [9 * _noise(rng, half, 46), 9 * _noise(rng, half, 46)]
    grid = np.c_[(yy + warp[0]).ravel(), (xx + warp[1]).ravel()] % half

    def cells(count):
        seeds = rng.random((count, 2)) * half
        d, i = cKDTree(seeds, boxsize=half).query(grid, k=2, workers=-1)
        wall = Image.fromarray((d[:, 1] - d[:, 0]).reshape(half).astype("f"))
        tone = Image.fromarray(rng.standard_normal(count, dtype="f")[i[:, 0]].reshape(half))
        return [np.asarray(a.resize((w, h), Image.Resampling.BILINEAR)) for a in (wall, tone)]

    wall, tone = cells(9800)
    septum, group = cells(520)
    broad = _noise(rng, shape, 300)
    cloud = _noise(rng, shape, 58)
    fine = _noise(rng, shape, 3)
    c = 5 * tone + 7 * group + 7 * broad + 4 * cloud + 3 * fine
    base = np.float32([143, 47, 49]) + c[..., None] * np.float32([1, 0.8, 0.78])
    base = _mix(base, [193, 116, 111], 0.55 * np.exp(-((wall / 1.5) ** 2)))
    vein = np.exp(-((septum / (1.6 + 2.4 * np.clip(broad + 0.3 + 0.2 * fine, 0, 2))) ** 2))
    vein *= np.clip(0.42 + 0.55 * cloud + 0.3 * group, 0, 1)
    base = _mix(base, [229, 200, 182], 0.72 * vein)
    relief = 0.55 * np.minimum(wall, 5) + 1.3 * cloud + 0.18 * fine + 1.6 * vein
    rough = 0.20 + 0.02 * cloud + 0.02 * fine + 0.10 * vein
    return base, relief, rough


def _muscle(stage, folder):
    # Upper half of the atlas for outer surfaces, lower half for cut faces.
    rng = np.random.default_rng(2176)
    parts = [make(rng, (2048, 4096)) for make in (_outer, _section)]
    base, relief, rough = map(np.concatenate, zip(*parts, strict=True))
    rough = np.clip(rough, 0.12, 0.5)
    return _bake(stage, folder, "marble", base, relief, rough, coat=0.72, coat_rough=0.065)


def _blade(stage, folder):
    rng = np.random.default_rng(2177)
    x, y = _grid(1152, 2048)
    fine = _noise(rng, x.shape, 1, 44)
    grind = _noise(rng, x.shape, 25, 1)
    cloud = _noise(rng, x.shape, 117)
    # A whorl at the heel left by handling the steel.
    u, v = x - 0.76, y - 0.51
    d = np.hypot(1.45 * u + 0.29 * v, 0.69 * v + 1.8 * u**2)
    print_mark = np.exp(-41 * d**2) * (1 + np.sin(546 * d + cloud)) * 0.5
    bevel = np.clip((-0.70 - y) * 95, 0, 1)
    shade = 6 * fine + 2.5 * grind + 2 * cloud + 19 * bevel - 9 * print_mark
    base = np.float32([190, 199, 206]) + shade[..., None]
    rough = 0.253 + 0.021 * fine + 0.02 * cloud + 0.146 * print_mark - 0.056 * bevel
    relief = 0.03 * fine + (0.008 + 0.043 * bevel) * grind
    return _bake(stage, folder, "brushed", base, relief, rough, 0.89)


def _spun(stage, folder):
    rng = np.random.default_rng(2178)
    x, y = _grid(2048, 2048)
    radius = np.hypot(x, y)
    rub = _noise(rng, x.shape, 90)
    scuff = _noise(rng, x.shape, 4)
    ring = np.sin(2230 * radius + 0.6 * scuff) + 0.74 * np.sin(885 * radius)
    fine = _noise(rng, x.shape)
    spots = np.clip(_noise(rng, x.shape, 11) - 1.38, 0, 1)
    shade = 4 * ring + 2 * rub + 2 * fine - 9 * spots
    base = np.float32([198, 203, 202]) + shade[..., None]
    relief = 0.018 * ring + 0.009 * scuff + 0.008 * fine
    rough = 0.211 + 0.023 * ring + 0.013 * rub + 0.085 * spots
    return _bake(stage, folder, "spun", base, relief, rough, 0.81, 0.16)


def _glaze(stage, folder):
    """Vitreous enamel: settled pigment specks, orange peel and spoon marks."""
    rng = np.random.default_rng(2180)
    x, y = _grid(2048, 2048)
    radius = np.hypot(x, y)
    pool = _noise(rng, x.shape, 210)
    peel = _noise(rng, x.shape, 17)
    dust = _noise(rng, x.shape, 2)
    specks = np.clip(_noise(rng, x.shape, 7) - 2.75, 0, 0.5) * 2
    marks = Image.new("L", x.shape)
    draw = ImageDraw.Draw(marks)
    for _ in range(170):
        r, a = 1024 * rng.uniform(0.05, 0.62), rng.uniform(0, 360)
        draw.arc((1024 - r, 1024 - r, 1024 + r, 1024 + r), a, a + rng.uniform(4, 34),
                 fill=int(rng.uniform(40, 190)), width=int(rng.choice([1, 1, 2])))
    marks = gaussian_filter(np.asarray(marks, dtype="f") / 255, 0.6)
    # Knocks gather on a few stretches of the rim.
    worn = (radius > 0.965) * (0.75 + 0.85 * np.clip(pool, -1, 1))
    chips = np.clip((_noise(rng, x.shape, 19) - 2.9 + worn) * 9, 0, 1)
    shade = 3 * pool + dust - 34 * marks - 55 * specks - 5 * np.clip(radius - 0.5, 0, 1)
    base = np.float32([214, 209, 193]) + shade[..., None] * np.float32([1, 1, 0.93])
    base = _mix(base, [47, 51, 56], chips)
    relief = 0.07 * peel + 0.8 * pool - 0.5 * marks - 1.4 * chips
    rough = np.clip(0.16 + 0.012 * pool + 0.2 * marks + 0.45 * chips, 0.1, 0.7)
    return _bake(stage, folder, "glaze", base, relief, rough, coat=0.9, coat_rough=0.045)


def _worktop(stage, folder):
    # One 1.82 m sheet per map, so there is no repeat on the counter.
    rng = np.random.default_rng(2179)
    x, y = _grid(4096, 4096)
    shape = x.shape
    rub = _noise(rng, shape, 340, 520)
    haze = _noise(rng, shape, 70, 120)
    grain = _noise(rng, shape, 1, 64)
    grit = _noise(rng, shape, 2)
    rings = np.zeros_like(x)
    for u, v, r in ((-0.52, 0.18, 0.079), (-0.44, 0.27, 0.079), (0.34, -0.31, 0.062),
                    (0.02, -0.62, 0.071), (-0.71, -0.30, 0.09)):
        dist = np.hypot(x - u, y - v) - r + 0.0007 * grit
        rings += np.exp(-((dist / 0.0021) ** 2)) * np.clip(0.4 + 0.5 * haze, 0, 1)
    scratches = Image.new("L", shape)
    draw = ImageDraw.Draw(scratches)
    for _ in range(760):
        cx, cy = rng.uniform(0, 4096, 2)
        length, angle = rng.gamma(2.0, 45), rng.uniform(0, np.pi)
        dx, dy = length * np.cos(angle), length * np.sin(angle)
        draw.line((cx - dx, cy - dy, cx + dx, cy + dy), fill=int(rng.uniform(50, 200)))
    scratches = np.asarray(scratches, dtype="f") / 255
    shade = 3 * rub + 2 * haze + 2.5 * grain + grit - 11 * rings + 13 * scratches
    base = np.float32([158, 166, 168]) + shade[..., None]
    rough = np.clip(0.36 + 0.028 * rub + 0.03 * haze + 0.02 * grain + 0.12 * rings
                    - 0.07 * scratches, 0.24, 0.6)
    relief = 0.05 * grain + 0.012 * grit - 0.1 * scratches
    return _bake(stage, folder, "worktop", base, relief, rough, 0.8)


def maps(stage, source):
    source = Path(source)
    folder = source.with_name(source.stem + "_maps")
    folder.mkdir(exist_ok=True)
    _spun(stage, folder)
    _glaze(stage, folder)
    _worktop(stage, folder)
    return _block(stage, folder), _muscle(stage, folder), _blade(stage, folder)


def _outer_uv(rest, blob, phase):
    # Wrap around the strip axis, then carry on across its rounded ends.
    x, y = (rest[:, :2] - REST[blob]).T
    z = rest[:, 2]
    along = x + np.tanh(x / 0.008) * (0.021 - np.hypot(y, z))
    around = 0.019 * np.arctan2(y, z + 0.003)
    lane = 0.035 + 0.07 * ((blob + phase) % 2)
    return np.c_[(along + 0.067 * blob + 0.137 * phase) / ATLAS,
                 0.5 + (lane + around) / ATLAS]


def _base_uv(rest, blob, phase):
    x, y = (rest[:, :2] - REST[blob]).T
    return np.c_[(x + 0.05 * blob) / ATLAS, 0.75 + (y + 0.02 * phase) / ATLAS]


def _section_uv(rest, blob, phase):
    # The skew gives each cut its own patch; both sides of a cut still match.
    x, y, z = rest.T
    return np.c_[(y + 3.1 * x + 0.14 * phase) / ATLAS,
                 (0.02 + z + 0.9 * (x + 0.045)) / ATLAS]


def plating(pieces):
    """Merge the pieces and attach tissue coordinates in the rest shape.

    Faces well inside the uncut field were opened by the blade. They get the
    cross-grain half of the atlas and their own vertices, which keeps the
    normals crisp along the cut. Positions are the recorded ones.
    """
    vertices, faces, atlas = [], [], []
    count = 0
    for label, x, rest, tri, _ in pieces:
        middle = 0.5 * (rest.min(0) + rest.max(0))[:2]
        blob = 0
        if abs(middle[1]) > 0.02:
            blob = 1 + np.linalg.norm(REST[1:] - middle, axis=1).argmin()
        centroid = rest[tri].mean(1)
        group = np.where(field(centroid) > 0.0007, 2, (centroid[:, 2] < 0.0004) * 1)
        for kind, project in enumerate((_outer_uv, _base_uv, _section_uv)):
            ids, idx = np.unique(tri[group == kind], return_inverse=True)
            vertices.append(x[ids])
            faces.append(idx.reshape(-1, 3) + count)
            atlas.append(project(rest[ids], blob, label // SLOTS))
            count += len(ids)
    return np.vstack(vertices), np.vstack(faces), np.vstack(atlas)
