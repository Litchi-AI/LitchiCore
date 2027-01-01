"""Procedural maps of the film, baked beside its stage: glaze, biscuit, fresh break, walnut, coins and props."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
from scipy.spatial import cKDTree

from litchisim.render.finish import encoded, linear, normal_map
from litchisim.render.ovrtx.solids import smoothstep

from .vessel import AXES, FEATURES, unit

SOURCE = Path(__file__).resolve().parents[3] / "data/runtime/measure_board"
EDGE = 1.12  # each chart of the pig's atlas reaches a little past its cube face
WOOD = np.array([0.90, 0.56])  # metres covered by the walnut sheet
BOARDS = 4  # boards side by side on that sheet
BREAK = 0.010
COIN = 0.0208
EAR = np.array([11.0, 9.0, 16.7])  # half axes of a drawn ear, mm
EAR_TAPER = 0.43

GLAZE = np.array([0.76, 0.175, 0.230])
THIN = np.array([0.88, 0.37, 0.37])
DEEP = np.array([0.58, 0.075, 0.130])
BODY = np.array([0.80, 0.64, 0.49])  # fresh, dry break
BISCUIT = np.array([0.405, 0.272, 0.185])  # fired inside, never glazed
HAIR = np.array([0.17, 0.045, 0.045])  # shadow in a closed crack


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def save(path, values):
    image = np.round(np.clip(values, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(image).save(path, compress_level=1)


def noise(p, scale, seed):
    """Smooth unit-variance noise at 3D points; ``scale`` is the lattice pitch in the units of ``p``."""
    grid = np.random.default_rng(seed).standard_normal((40, 40, 40)).astype("f")
    q = np.moveaxis(np.asarray(p, "f") / scale + 11.3, -1, 0)
    return 2.2 * map_coordinates(grid, q, order=3, mode="grid-wrap", prefilter=False)


def sheet(shape, sigma, seed):
    """Tileable unit-variance noise with a blur of ``sigma`` pixels per axis."""
    sigma = np.broadcast_to(sigma, 2)
    # Broad blurs are computed on a coarser grid, in powers of two.
    step = 2 ** np.maximum(0, np.floor(np.log2(sigma / 3))).astype(int)
    x = np.random.default_rng(seed).standard_normal(shape // step).astype("f")
    x = gaussian_filter(x, sigma / step, mode="wrap")
    if step.max() > 1:
        x = zoom(x, step, order=1, mode="grid-wrap", grid_mode=True)
    return x / x.std()


def charts():
    """Tangent axes and outward direction of the six faces of a cube."""
    for axis in range(3):
        for sign in (1, -1):
            n, u = sign * np.eye(3)[axis], np.eye(3)[(axis + 1) % 3]
            yield u, np.cross(n, u), n


def atlas_uv(rays):
    """Coordinates of triangles of directions (m, 3, 3) in the 3 x 2 atlas, one chart per triangle."""
    frames = np.array(list(charts()))
    k = (rays.mean(1) @ frames[:, 2].T).argmax(1)
    local = np.einsum("mij,mkj->mki", frames[k], rays)
    a, b = (0.5 + 0.5 * local[..., i] / (EDGE * local[..., 2]) for i in (0, 1))
    return np.stack([(k[:, None] % 3 + a) / 3, (1 - k[:, None] // 3 + b) / 2], -1)


def atlas(size, paint):
    """Bake ``paint(position in mm, chart)`` into atlas images; it returns a dict of arrays."""
    t = EDGE * (2 * (np.arange(size, dtype="f") + 0.5) / size - 1)

    def tile(item):
        k, (u, v, n) = item
        ray = n + t[None, :, None] * u + -t[:, None, None] * v
        return paint(unit(ray).astype("f") * AXES.astype("f"), k)

    with ThreadPoolExecutor(6) as pool:
        tiles = list(pool.map(tile, enumerate(charts())))
    return {
        key: np.vstack([np.hstack([t[key] for t in tiles[r : r + 3]]) for r in (0, 3)])
        for key in tiles[0]
    }


def near(points, p, reach):
    """Distance to a point set, exact only below ``reach``."""
    tree = cKDTree(points)
    step = 8
    coarse = tree.query(p[step // 2 :: step, step // 2 :: step])[0]
    d = zoom(coarse, step, order=1, grid_mode=True, mode="nearest").astype("f")
    fine = d < reach + 2
    d[fine] = tree.query(p[fine])[0]
    return d


def flakes(points, p, seed):
    """The hairline of each crack and the small angular chips beside it, as (hairline, chip, depth in mm)."""
    rng = np.random.default_rng(seed)
    path = points[:-1:4]
    seeds = np.repeat(path, 2, 0) + rng.normal(0, 0.55, (2 * len(path), 3))
    seeds = seeds[rng.random(len(seeds)) < 0.22]
    # More glaze is lost towards the blow on the crown.
    blow = np.exp(-np.linalg.norm(seeds - [0, 0, AXES[2]], axis=1) / 45)
    patch = noise(seeds, 5.0, seed + 1)
    lost = rng.random(len(seeds)) < np.clip(0.10 + 0.30 * patch + 0.45 * blow, 0.03, 0.85)
    size = rng.uniform(0.25, 0.95, len(seeds)) * (0.75 + 0.35 * np.clip(patch, 0, 1.6) + 0.7 * blow)
    tilt = rng.normal(0, 0.10, (len(seeds), 3))
    d = near(points, p, 2.6)
    close = d < 2.2
    q = p[close]
    cell = cKDTree(seeds).query(q)[1]
    width = 0.12 + 0.04 * np.clip(noise(q, 1.4, seed + 2), -1, 2)
    chip = lost[cell] * smoothstep((size[cell] - d[close]) / 0.09 + 0.5)
    hair, cover, depth = np.zeros((3, *d.shape), "f")
    hair[close] = smoothstep((width - d[close]) / 0.09 + 0.5)
    cover[close] = chip
    depth[close] = chip * np.clip(0.13 + np.sum((q - seeds[cell]) * tilt[cell], 1), 0.05, 0.24)
    return (gaussian_filter(x, 0.6) for x in (hair, cover, depth))


def prints(p, seed, count=6):
    """Finger marks: ridges about half a millimetre apart inside soft oval patches."""
    rng = np.random.default_rng(seed)
    total = np.zeros(p.shape[:2], "f")
    for _ in range(count):
        n = unit(rng.normal(size=3) * [1, 1, 0.6])
        centre = n * AXES
        q = p - centre.astype("f")
        if np.min(np.sum(q * q, -1)) > 144:
            continue
        x = unit(np.cross(n, rng.normal(size=3)))
        a, b = q @ x, q @ np.cross(n, x)
        patch = 1 - smoothstep((np.hypot(a / 7, b / 9.5) - 0.55) / 0.45)
        bend = 0.8 * noise(q, 5, seed + 1)
        ridge = 0.5 + 0.5 * np.sin(2 * np.pi * (np.hypot(a, b + 6) + bend) / 0.52)
        total += patch * ridge * (np.abs(q @ n) < 6)
    return total


def ear_turn(centre):
    """The outward lean of an ear, as a rotation about y."""
    a = np.sign(centre[0]) * 0.24
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def pottery(folder, cracks, slot):
    """Outer glaze before and after each break, and the inside wall, in the coordinates of the whole pig.

    ``cracks`` holds the new cracks of each break under the name of its maps, in order.
    """
    size = 1536
    pitch = 2 * EDGE * AXES.mean() / size

    def outside(p, k):
        grain = sheet((size, size), 1.1, 60 + k)
        d_slot = near(slot, p, 6)
        joint = np.full(p.shape[:2], 9.0, "f")
        for kind, c, r, _ in FEATURES:
            q = p - np.array(c, "f")
            if kind == "ear":  # as drawn in glaze.py
                q = (q @ ear_turn(c)).astype("f") / EAR.astype("f")
                q[..., :2] /= np.clip(1 - EAR_TAPER * q[..., 2:], 0.3, 2)
            else:
                q = q / np.array(r, "f")
            level = np.linalg.norm(q, axis=-1)
            joint = np.minimum(joint, np.maximum(level - 1, 0) * min(r))
        # Glaze runs down, gathers against the mouldings and thins over the slot.
        thick = 0.50 + 0.10 * noise(p, 13, 1) + 0.055 * noise(p, 4.5, 2)
        thick -= 0.16 * p[..., 2] / AXES[2]
        thick += 0.42 * np.exp(-joint / 1.3) - 0.75 * np.exp(-((d_slot / 1.1) ** 2))
        color = np.where(
            (thick < 0.5)[..., None],
            mix(THIN, GLAZE, np.clip(2 * thick, 0, 1)),
            mix(GLAZE, DEEP, np.clip(2 * thick - 1, 0, 1)),
        )
        color *= 1 + 0.012 * grain[..., None]
        rng = np.random.default_rng(80 + k)
        speck, pit = np.zeros((2, size, size), "f")
        for image, count in ((speck, 26), (pit, 60)):
            image[tuple(rng.integers(0, size, (2, count)))] = rng.uniform(0.4, 1, count)
        speck = np.clip(gaussian_filter(speck, 1.5) * 13, 0, 1)
        pit = np.clip(gaussian_filter(pit, 1.1) * 8, 0, 1)
        color = mix(color, np.array([0.17, 0.06, 0.05]), 0.72 * speck)
        smear = smoothstep(0.35 + 0.45 * noise(p, 9, 3))
        rough = 0.045 + 0.075 * smear + 0.11 * prints(p, 5) + 0.004 * grain
        height = 0.42 * np.exp(-joint / 0.75) - 0.05 * pit
        coats = dict(glaze=dict(color=color, rough=rough, height=height))
        fresh = BODY * (1 + 0.05 * grain[..., None])
        # Small flakes are lost only along the recorded cracks. A later break leaves the earlier marks as they are.
        for i, (name, points) in enumerate(cracks.items()):
            hair, chip, depth = flakes(points, p, 7 + 10 * i)
            color = mix(color, mix(DEEP, fresh, smoothstep((depth - 0.03) / 0.05)), chip)
            color = mix(color, HAIR, 0.85 * hair)
            rough = rough + (0.80 - rough) * chip
            height = height - depth * (1 - 0.10 * grain) - 0.03 * chip - 0.05 * hair
            coats[name] = dict(color=color, rough=rough, height=height)
        return {f"{name}_{key}": value for name, maps in coats.items() for key, value in maps.items()}

    def inside(p, k):
        grain = sheet((size // 2,) * 2, 0.8, 90 + k)
        q = p * [1, 1, 0.28]
        color = BISCUIT * (
            1 + 0.07 * noise(p, 14, 11) + 0.05 * noise(q, 4, 12) + 0.045 * grain
        )[..., None]
        # Grey rubs left by the coins on the lower half.
        rub = smoothstep(noise(p * [0.5, 0.5, 1.6], 3.5, 15) - 0.7) * smoothstep(-p[..., 2] / 25)
        color = mix(color, np.array([0.20, 0.18, 0.165]), 0.45 * rub)
        # Broad finger rings from the wheel, uneven and half wiped away.
        ring = np.sin(2 * np.pi * (p[..., 2] / 7.0 + 0.45 * noise(p, 24, 17)))
        ring *= np.clip(0.45 + 0.45 * noise(p, 15, 18), 0, 1.2)
        color *= (1 + 0.012 * ring)[..., None]
        # A little glaze ran in through the coin slot.
        run = 2.4 + 2.6 * np.clip(noise(q, 3.2, 13), -0.6, 2)
        lip = smoothstep((run - near(slot, p, 9)) / 0.5 + 0.5)
        halo = smoothstep(1 - np.abs(run - near(slot, p, 9)) / 1.4)
        color = mix(color, BISCUIT * [1, 0.86, 0.80], 0.45 * halo)
        color = mix(color, mix(THIN, GLAZE, 0.5), 0.92 * lip)
        return dict(
            inside_color=color,
            inside_rough=0.74 + 0.05 * grain + (0.16 - 0.74) * lip,
            inside_height=0.05 * noise(q, 5, 14) + (0.045 * ring + 0.012 * grain) * (1 - lip),
        )

    write(folder, atlas(size, outside), pitch)
    write(folder, atlas(size // 2, inside), 2 * pitch)


def write(folder, maps, pitch, wrap=False):
    for name, values in maps.items():
        if name.endswith("_color"):
            save(folder / f"{name}.png", encoded(values))
        elif name.endswith("_height"):
            save(folder / f"{name[:-7]}_normal.png", normal_map(values, pitch, wrap=wrap))
        else:
            save(folder / f"{name}.png", values)


def fracture(folder):
    """Dry earthenware broken through: open grain, pale grog and a few voids."""
    n = 1024
    coarse, fine, grit = (sheet((n, n), s, i) for i, s in enumerate((26, 7, 1.6)))
    grog = smoothstep((sheet((n, n), 5.0, 5) - 1.75) / 0.35)
    void = smoothstep((sheet((n, n), 3.4, 6) - 2.2) / 0.3)
    color = BODY * (1 + 0.035 * coarse + 0.045 * fine + 0.05 * grit)[..., None]
    color = mix(color, np.array([0.93, 0.87, 0.77]), 0.6 * grog)
    color = mix(color, np.array([0.38, 0.25, 0.17]), 0.65 * void)
    height = 0.055 * coarse + 0.035 * fine + 0.007 * grit + 0.03 * grog - 0.06 * void
    maps = dict(break_color=color, break_height=height)
    write(folder, maps, 1e3 * BREAK / n, wrap=True)


def walnut(folder):
    """Four boards: growth rings cut lengthwise, over the pores and flecks of the bench photograph."""
    w, h = 8192, 5120
    pitch = WOOD[0] / w
    photo = linear(np.asarray(Image.open(SOURCE / "bench_albedo.jpg"), "f") / 255)
    detail = photo / gaussian_filter(photo, (70, 70, 0), mode="wrap")
    x = np.arange(w, dtype="f") / w
    rng = np.random.default_rng(12)
    rows = h // BOARDS
    y = (np.arange(rows, dtype="f") + 0.5)[:, None] * pitch
    color, rough, height = [], [], []
    for board in range(BOARDS):
        def sway(scale):
            k = np.arange(1, 5)
            a = rng.normal(size=4) / k**1.1
            return scale * np.sin(2 * np.pi * (k[:, None] * x + rng.random((4, 1)))).T @ a

        # The pith sits below the board, so the face shows arches along the grain.
        pith = rng.uniform(0.02, 0.12)
        depth = rng.uniform(0.022, 0.05) + sway(0.008).astype("f")
        r = np.hypot(y - pith - sway(0.004).astype("f"), depth)
        r += 0.00055 * sheet((rows, w), (9, 260), 20 + board)
        ring = r / rng.uniform(0.0028, 0.0046)
        ring = ring + 0.35 * np.sin(1.7 * ring) + 0.2 * np.sin(0.61 * ring + 1)
        t = ring % 1
        late = smoothstep((t - 0.25) / 0.65) * (1 - smoothstep((t - 0.93) / 0.07))
        fibre = sheet((rows, w), (0.9, 70), 30 + board)
        streak = sheet((rows, w), (16, 900), 40 + board)
        pore = smoothstep((sheet((rows, w), (0.75, 13), 50 + board) - 2.05) / 0.5)
        pore *= 0.35 + 0.65 * (1 - late)
        a = np.tile(np.roll(detail, 611 * board, 0)[:rows], (1, 4, 1))
        b = np.tile(np.roll(detail, (900 + 337 * board, 1024), (0, 1))[:rows, ::-1], (1, 4, 1))
        fleck = mix(a, b, smoothstep(0.5 + 0.7 * sheet((rows, w), (110, 260), 55 + board)))
        tone = (0.80, 1.16, 0.94, 1.30)[board] * (1 + 0.075 * streak + 0.045 * fibre)
        base = mix(np.array([0.205, 0.116, 0.068]), np.array([0.098, 0.050, 0.028]), 0.80 * late)
        base = base * tone[..., None] * np.clip(fleck, 0.45, 1.5) ** 0.75
        color.append(base * (1 - 0.5 * pore)[..., None])
        height.append(0.004 * fibre - 0.045 * pore - 0.012 * late)
        rough.append(0.36 + 0.03 * fibre + 0.10 * pore - 0.04 * late)
    color, rough, height = (np.concatenate(m).astype("f") for m in (color, rough, height))
    # Wear in the oil finish: wiping marks and hairline scratches.
    image = Image.new("L", (w, h))
    draw = ImageDraw.Draw(image)
    for _ in range(150):
        p, a = rng.random(2) * [w, h], rng.normal(0, 0.5)
        length = rng.uniform(60, 700)
        q = p + length * np.array([np.cos(a), np.sin(a)])
        draw.line([*p, *q], fill=int(rng.uniform(50, 200)), width=int(rng.integers(1, 3)))
    scratch = gaussian_filter(np.asarray(image, "f") / 255, 0.6)
    wipe = sheet((h // 8, w // 8), (14, 60), 70).repeat(8, 0).repeat(8, 1)
    rough += 0.035 * gaussian_filter(wipe, 6) + 0.14 * scratch
    color *= (1 + 0.22 * scratch)[..., None]
    write(
        folder,
        dict(walnut_color=color, walnut_rough=rough, walnut_height=height - 0.006 * scratch),
        1e3 * pitch,
    )


def coins(folder):
    """Struck relief shared by every token, with dirt in the low ground and wear on the high."""
    n = 1024
    y, x = (np.mgrid[:n, :n] + 0.5) / n * 2 - 1
    r, a = np.hypot(x, y), np.arctan2(y, x)
    image = Image.new("L", (n, n))
    draw = ImageDraw.Draw(image)
    draw.text((n / 2, n * 0.47), "5", 255, ImageFont.load_default(430), "mm")
    draw.text((n / 2, n * 0.735), "TOKEN", 255, ImageFont.load_default(80), "mm")
    figure = np.asarray(image, "f") / 255
    beads = smoothstep(1.6 - np.hypot((r - 0.865) * 40, ((a * 72 / (2 * np.pi)) % 1 - 0.5) * 2.6))
    leaf = (a * 9 / np.pi) % 1
    wreath = smoothstep(1.5 - np.abs(r - 0.70 - 0.05 * np.sin(np.pi * leaf)) * 34 - 1.1 * leaf)
    wreath *= np.abs(np.abs(a) - np.pi / 2) > 0.28
    rim = smoothstep((r - 0.905) / 0.03)
    height = np.maximum.reduce([figure, 0.8 * beads, 0.7 * wreath, 1.15 * rim])
    height = gaussian_filter(height, 3.2)
    dirt = np.clip(gaussian_filter(height, 14) - height, 0, 1) * 2.4
    scuff = np.abs(sheet((n, n), (1.0, 26), 3)) * sheet((n, n), 60, 4).clip(0, 2)
    tone = sheet((n, n), 70, 5)
    save(folder / "coin_normal.png", normal_map(0.16 * height, 1e3 * COIN / n))
    for name, clean, stain in (
        ("brass", (0.86, 0.60, 0.25), (0.20, 0.10, 0.035)),
        ("worn", (0.70, 0.42, 0.17), (0.12, 0.055, 0.025)),
        ("nickel", (0.70, 0.685, 0.64), (0.16, 0.14, 0.115)),
    ):
        grime = np.clip(0.16 + dirt + 0.10 * tone + (0.12 if name == "worn" else 0), 0, 0.9)
        save(folder / f"{name}_color.png", encoded(mix(np.array(clean), np.array(stain), grime)))
    save(folder / "coin_rough.png", 0.27 + 0.45 * dirt + 0.05 * scuff + 0.03 * tone)


def end_grain(folder):
    n = 512
    y, x = np.mgrid[:n, :n] / n
    r = np.hypot(x - 0.2, y + 0.9) + 0.004 * sheet((n, n), 40, 1)
    t = (r * 16) % 1
    late = smoothstep((t - 0.4) / 0.5) * (1 - smoothstep((t - 0.92) / 0.08))
    pore = smoothstep((sheet((n, n), 1.0, 2) - 1.7) / 0.4) * (1 - late)
    color = mix(np.array([0.50, 0.29, 0.13]), np.array([0.27, 0.13, 0.055]), late)
    save(folder / "end_color.png", encoded(color * (1 - 0.45 * pore)[..., None]))


def props(folder):
    """Linen, book pages and a small landscape for the back of the sideboard."""
    n = 1024
    u, v = np.meshgrid(np.arange(n), np.arange(n))
    slub = sheet((n, n), (0.8, 40), 1), sheet((n, n), (40, 0.8), 2)
    warp, weft = np.sin(2 * np.pi * u / 8), np.sin(2 * np.pi * v / 8)
    weave = 0.5 + 0.25 * (warp + weft) + 0.12 * (slub[0] + slub[1])
    glow = np.exp(-(((v / n - 0.52) / 0.42) ** 2))
    shade = np.array([1.0, 0.70, 0.40]) * ((0.35 + 0.65 * glow) * (0.80 + 0.20 * weave))[..., None]
    save(folder / "shade_color.png", encoded(shade))
    line = sheet((n, n), (0.8, 300), 3)
    save(folder / "pages_color.png", encoded(np.array([0.66, 0.59, 0.46]) * (1 + 0.13 * line)[..., None]))
    y, x = np.mgrid[:n, :n] / n
    ridge = [0.42 + 0.06 * np.sin(5 * x + 1), 0.55 + 0.05 * np.sin(8 * x + 3), 0.70 + 0.04 * np.sin(6 * x)]
    paint = mix(np.array([0.62, 0.60, 0.50]), np.array([0.72, 0.52, 0.36]), smoothstep(y / 0.45))
    for level, tint in zip(ridge, ([0.23, 0.29, 0.29], [0.13, 0.19, 0.15], [0.21, 0.16, 0.07]), strict=True):
        paint = mix(paint, np.array(tint), smoothstep((y - level + 0.008 * sheet((n, n), 14, 7)) / 0.012))
    save(folder / "painting_color.png", encoded(paint * (1 + 0.07 * sheet((n, n), (3, 14), 8))[..., None]))


def bake(folder, cracks, slot):
    folder.mkdir()
    pottery(folder, cracks, slot)
    fracture(folder)
    walnut(folder)
    coins(folder)
    end_grain(folder)
    props(folder)
    for name in ("oak_albedo.jpg", "oak_normal.jpg", "oak_rough.jpg", "shop.hdr"):
        shutil.copy(SOURCE / name, folder / name)
