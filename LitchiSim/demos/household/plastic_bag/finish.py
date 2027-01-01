"""Procedural colour, gloss and relief maps, no external image assets.

Colours are display sRGB in 0..1. Relief is height in metres. Image rows run down, texture v runs up.
"""

from pathlib import Path

import numpy as np
from litchisim.render.finish import normal_map, save_map
from litchisim.render.ovrtx.solids import smoothstep, unit
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import sparse
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

INK = (11, 97, 73)
# Origins of the carrier's flat panels in one metric atlas.
ATLAS = (0.640, 0.500)
PANELS = dict(front=(0.006, 0.006), back=(0.254, 0.006), left=(0.504, 0.006), right=(0.504, 0.234), base=(0.006, 0.362))
BODY, MOUTH, STRAP, DEPTH = 0.216, 0.344, 0.048, 0.128
COUNTER, CRATE = (2.4, 1.28), (0.9, 0.45)


def font(size):
    for path in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def draw_print(draw, scale=1.0, origin=(512, 923)):
    """Two oranges on a twig over the shop name, centred on ``origin``."""

    def at(*points):
        return [(origin[0] + scale * (x - 512), origin[1] + scale * (y - 923)) for x, y in points]

    ink, width = (*INK, 237), round(6 * scale)
    draw.ellipse(at((423, 869), (526, 972)), fill=ink)
    draw.ellipse(at((508, 885), (596, 973)), fill=ink, outline=(237, 253, 247, 185), width=width)
    draw.polygon(at((481, 881), (486, 842), (499, 845), (490, 884)), fill=ink)
    draw.polygon(at((489, 855), (514, 832), (552, 824), (582, 829), (561, 852), (528, 862), (502, 861)), fill=ink)
    draw.polygon(at((481, 853), (466, 821), (441, 806), (416, 803), (423, 825), (448, 848)), fill=ink)
    draw.arc(at((443, 888), (502, 952)), 180, 254, fill=(244, 255, 251, 202), width=width)
    draw.text(*at((512, 1019)), "LITCHI", font=font(round(72 * scale)), anchor="mm", fill=ink)
    draw.text(*at((512, 1074)), "M A R K E T", font=font(round(30 * scale)), anchor="mm", fill=ink)


def carrier_print():
    """RGBA film print for the interactive frontends."""
    # Front panel on the left. The remaining panels see plain film on the right.
    rng = np.random.default_rng(218)
    h, w = 1536, 2048
    rgba = np.empty((h, w, 4), np.uint8)
    rgba[:, :, :3] = (236, 247, 242)
    y, x = np.mgrid[:h, :w].astype(np.float32)
    fold = np.sin(0.19 * x + 0.002 * y + 1.2 * np.sin(0.043 * x + 0.006 * y))
    alpha = (
        53
        - 15 * np.clip((y - 1100) / 240, 0.0, 1.0)
        + 7 * fold
        + 5 * np.cos(0.66 * x - 0.023 * y)
        + rng.normal(0, 2, x.shape)
    )
    rgba[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
    image = Image.fromarray(rgba)
    draw = ImageDraw.Draw(image)
    # All ink lives in the material coordinates.
    draw_print(draw)
    for yy, width in ((1408, 9), (1427, 4)):
        draw.line((0, yy, w, yy), fill=(*INK, 166), width=width)
    return np.asarray(image)


def film_uv(chart):
    x, y, z = chart.T
    u = 0.015 + 0.47 * x + 0.5 * np.clip(y * 80, 0, 1)
    return np.column_stack((u, 0.03 + 0.58 * z))


def panel_uv(chart, tris, smooth, fine):
    """Atlas coordinates (triangles, 3, 2) of a subdivided film.

    ``smooth`` maps film particles to render points and ``fine`` holds the triangles between those points.
    Each panel is unfolded across its seams and then smoothed with the same weights as the surface, so straight
    print stays straight. The crown weld belongs to the front and the back panel.
    """
    x, y, z = chart.T
    front, back, left, right, base = y == 0, y == 1, x == 0, x == 1, z == 0
    x, y, z, w = 0.24 * x, DEPTH * y, BODY * z, 0.24 - 0.24 * x
    crown = z > MOUTH - 1e-6
    over = 2 * MOUTH - z
    unfolded = dict(
        front=((front, x, z), (back, x, over), (base, x, -y), (left, -y, z), (right, 0.24 + y, z)),
        back=((back | crown, x, z), (front & (z > BODY), x, over), (base, x, y - DEPTH), (left, y - DEPTH, z), (right, 0.24 + DEPTH - y, z)),
        left=((left, y, z), (front, -x, z), (back, DEPTH + x, z), (base, y, -x)),
        right=((right, y, z), (front, -w, z), (back, DEPTH + w, z), (base, y, -w)),
        base=((base, x, y), (front, x, -z), (back, x, DEPTH + z), (left, -z, y), (right, 0.24 + z, y)),
    )
    members = dict(front=front, back=back | crown, left=left, right=right, base=base)
    uv = np.zeros((len(fine), 3, 2))
    for name in ("back", "front", "left", "right", "base"):
        flat = np.zeros((len(chart), 2))
        for on, a, b in unfolded[name][::-1]:
            flat[on] = np.column_stack([a, b])[on]
        pick = np.tile(members[name][tris].all(1), len(fine) // len(tris))
        uv[pick] = (smooth @ flat)[fine[pick]] + PANELS[name]
    return uv / ATLAS


def sphere_uv(directions, tris, pole):
    """Longitude and latitude (triangles, 3, 2) about ``pole``, continuous across the date line."""
    z = unit(np.asarray(pole, float))
    x = unit(np.cross([0.0, 1.0, 0.0] if abs(z[1]) < 0.9 else [1.0, 0.0, 0.0], z))
    d = unit(directions) @ np.column_stack([x, np.cross(z, x), z])
    u, v = np.arctan2(d[:, 1], d[:, 0]) / (2 * np.pi) + 0.5, 0.5 + np.arcsin(np.clip(d[:, 2], -1, 1)) / np.pi
    u, v = u[tris], v[tris]
    u = u + ((u.max(1, keepdims=True) - u) > 0.5)
    at_pole = np.minimum(v, 1 - v) < 1e-3
    mean = np.where(at_pole, 0, u).sum(1, keepdims=True) / np.maximum((~at_pole).sum(1, keepdims=True), 1)
    return np.stack([np.where(at_pole, mean, u), v], 2)


def spline(n, step):
    """Uniform cubic B-spline weights of ``n`` pixels on knots ``step`` pixels apart."""
    at = np.arange(n) / step
    k, t = at.astype(int), at % 1
    weights = np.stack([(1 - t) ** 3, 3 * t**3 - 6 * t**2 + 4, -3 * t**3 + 3 * t**2 + 3 * t + 1, t**3]) / 6
    return sparse.csr_matrix((weights.ravel(), (np.tile(np.arange(n), 4), (k + np.arange(4)[:, None]).ravel())))


def fbm(shape, cell, rng, octaves=5, gain=0.5):
    """Smooth noise with zero mean and unit deviation. ``cell`` is the coarsest feature in pixels (rows, columns)."""
    total = np.zeros(shape, np.float32)
    for k in range(octaves):
        a, b = (spline(n, max(c / 2**k, 1.0)) for n, c in zip(shape, cell, strict=True))
        total += (gain**k * (a @ rng.normal(size=(a.shape[1], b.shape[1])) @ b.T)).astype(np.float32)
    return (total - total.mean()) / total.std()


def mix(a, b, t):
    return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * np.asarray(t)[..., None]


def scratches(shape, count, length, rng, width=1):
    """Fine straight marks, 0..1."""
    image = Image.new("L", shape[::-1])
    draw = ImageDraw.Draw(image)
    for x, y, a, s, tone in rng.uniform((0, 0, 0, 0.2, 60), (shape[1], shape[0], np.pi, 1, 255), (count, 5)):
        dx, dy = s * length * np.cos(a), s * length * np.sin(a)
        draw.line((x, y, x + dx, y + dy), fill=int(tone), width=width)
    return np.asarray(image, np.float32) / 255


def film_maps(folder, cuts):
    """Colour, clarity and creases of the welded film, laid out flat in metres. ``cuts`` are its open edges (n, 2, 2)."""
    rng = np.random.default_rng(218)
    w, h = 4096, 3200
    px = w / ATLAS[0]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    x, z = xx / px, (h - 1 - yy) / px

    ink = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ink)
    ox, oz = PANELS["front"]
    draw_print(draw, px / 4090, ((ox + 0.120) * px, h - (oz + 0.140) * px))
    for name, width in (("front", 0.24), ("back", 0.24), ("left", DEPTH), ("right", DEPTH)):
        ox, oz = PANELS[name]
        for height, thick in ((0.0200, 0.0021), (0.0155, 0.0010)):
            row = h - (oz + height) * px
            draw.rectangle((ox * px - 9, row - thick * px / 2, (ox + width) * px + 9, row + thick * px / 2), fill=(*INK, 215))
    ink = np.asarray(ink, np.float32) / 255
    # Flexographic ink leaves pinholes and a slightly uneven lay-down.
    cover = ink[..., 3] * np.clip(0.94 + 0.05 * fbm((h, w), (60, 60), rng, 3), 0, 1)
    cover *= 1 - 0.7 * (fbm((h, w), (3, 3), rng, 1) > 2.9)

    # Extrusion streaks run up the tube. Cut and heat-sealed edges are thicker and scatter more light.
    haze = 0.20 + 0.018 * fbm((h, w), (900, 7), rng, 3) + 0.014 * fbm((h, w), (240, 240), rng, 3)
    outline = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(outline)
    for a, b in cuts * (w, -h) + (0, h):
        draw.line((*a, *b), fill=0)
    edge = 0.62 * np.exp(-((distance_transform_edt(np.asarray(outline)) / px / 0.0010) ** 2))
    for name, width, height in (("front", 0.24, BODY), ("back", 0.24, BODY), ("left", DEPTH, BODY), ("right", DEPTH, BODY)):
        a, b = x - PANELS[name][0], z - PANELS[name][1]
        inside = (a > -0.004) & (a < width + 0.004) & (b > -0.004) & (b < height + 0.002)
        fold = np.minimum(abs(a), abs(a - width))
        if width == DEPTH:
            fold = np.minimum(fold, abs(a - DEPTH / 2))
        lines = np.maximum(0.30 * np.exp(-((fold / 0.0007) ** 2)), 0.45 * np.exp(-((b / 0.0014) ** 2)))
        edge = np.maximum(edge, inside * lines)
    haze = np.clip(np.maximum(haze, edge), 0, 1)

    # Creases: families of folded planes that come and go, with long tension pleats in the straps and upper body.
    height = np.zeros((h, w), np.float32)
    warp = [0.0035 * fbm((h, w), (260, 260), rng, 4) for _ in range(3)]
    for k in range(13):
        angle, pitch = rng.uniform(0, np.pi), rng.uniform(0.007, 0.024)
        t = (x * np.cos(angle) + z * np.sin(angle) + warp[k % 3]) / pitch + rng.uniform()
        fold = abs(2 * (t % 1) - 1)
        height += pitch * 0.009 * fold * smoothstep(0.5 + 0.7 * fbm((h, w), (330, 330), rng, 2))
    # Tension irons the crumples out of the straps and leaves pleats along them.
    height *= 1 - 0.75 * (x < 0.5) * smoothstep((z - PANELS["front"][1] - BODY) / 0.03) * (z < 0.36)
    top = np.where(z < 0.36, smoothstep((z - 0.10) / 0.12), 0.35)
    for pitch in (0.0047, 0.0083, 0.0131):
        t = (x + 0.0022 * fbm((h, w), (1300, 220), rng, 2)) / pitch
        height += pitch * 0.020 * top * abs(2 * (t % 1) - 1) * smoothstep(0.55 + 0.6 * fbm((h, w), (1200, 120), rng, 2))
    height = gaussian_filter(height, 4) + 1.1e-6 * fbm((h, w), (10, 10), rng, 3)

    colour = mix((0.93, 0.955, 0.945), np.array(INK) / 255, cover)
    clear = (1 - haze) * (1 - 0.97 * cover)
    return dict(
        colour=save_map(folder / "film_colour.png", colour),
        clear=save_map(folder / "film_clear.png", clear),
        normal=save_map(folder / "film_normal.png", normal_map(height, 1 / px, 1.0)),
    )


def sphere_directions(h, w):
    """Unit vectors through the pixels of a longitude and latitude map."""
    lat = (0.5 - (np.arange(h) + 0.5) / h)[:, None] * np.pi
    lon = ((np.arange(w) + 0.5) / w - 0.5)[None] * 2 * np.pi
    return np.stack(np.broadcast_arrays(np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), 2)


def sphere_noise(d, frequency, rng, octaves=4):
    """Noise on the sphere without a seam, from random plane waves."""
    total = 0.0
    for k in range(octaves):
        for wave in unit(rng.normal(size=(9, 3))) * frequency * 2**k:
            total = total + 0.55**k * np.sin(d @ wave + rng.uniform(0, 2 * np.pi))
    return total / total.std()


def peel_maps(folder, name, ripe, blush, seed, *, pores=5200, radius=0.033, width=2048):
    """Citrus rind: oil glands in the relief, uneven ripening and a dry calyx at the stem pole."""
    rng = np.random.default_rng(seed)
    d = sphere_directions(width // 2, width).astype(np.float32)
    k = np.arange(pores) + 0.5
    lon, up = k * np.pi * (3 - 5**0.5), 1 - 2 * k / pores
    glands = np.c_[np.sqrt(1 - up**2) * np.cos(lon), np.sqrt(1 - up**2) * np.sin(lon), up]
    glands = unit(glands + rng.normal(0, 0.30 / np.sqrt(pores), glands.shape))
    near, which = cKDTree(glands).query(d.reshape(-1, 3))
    spacing = np.sqrt(4 * np.pi / pores)
    size = rng.uniform(0.26, 0.46, pores)[which] * spacing
    pit = np.exp(-((near / size) ** 2)).reshape(d.shape[:2])
    lump = sphere_noise(d, 5.0, rng)
    angle, off = np.arctan2(d[..., 1], d[..., 0]), np.arccos(np.clip(d[..., 2], -1, 1))
    # Puckers run into the calyx.
    pucker = np.exp(-((off / 0.42) ** 2)) * np.cos(9 * angle + 1.3 * np.sin(2 * angle + seed))
    star = 0.115 + 0.035 * np.cos(5 * angle + seed)
    button = smoothstep((star - off) / 0.03)
    scar = smoothstep((0.05 - (np.pi - off)) / 0.02)

    ripeness = np.clip(0.5 + 0.30 * sphere_noise(d, 1.7, rng, 3) + 0.10 * lump, 0, 1)
    colour = mix(ripe, blush, ripeness)
    colour = mix(colour, np.array(ripe) * (0.86, 1.02, 0.7), 0.55 * np.exp(-((off / 0.5) ** 2)))
    colour = colour * (1 - 0.13 * pit[..., None]) * (1 + 0.022 * lump[..., None])
    marks = smoothstep(2.2 * (sphere_noise(d, 9.0, rng, 3) - 2.0))
    colour = mix(colour, (0.62, 0.40, 0.20), 0.45 * marks)
    colour = mix(colour, (0.27, 0.27, 0.11), button)
    colour = mix(colour, (0.50, 0.36, 0.20), scar)
    height = -1.1e-4 * pit + 8e-5 * lump + 2.2e-4 * pucker + 1.5e-4 * button
    pitch = np.pi * radius / (width // 2)
    slope = normal_map(height, pitch, 1.0) - 0.5
    # Longitude lines converge, so the same height step is steeper toward the poles.
    slope[..., 0] /= np.maximum(np.sin(off), 0.12)
    rough = 0.36 + 0.10 * pit + 0.05 * lump + 0.25 * button
    return dict(
        diffuse_reflection_color_image=save_map(folder / f"{name}_colour.png", colour),
        geometry_normal_image=save_map(folder / f"{name}_normal.png", 0.5 + 0.5 * unit(slope)),
        specular_reflection_roughness_image=save_map(folder / f"{name}_rough.png", rough),
    )


def timber(size, width, stave, pale, dark, rng, *, joints=(0.35, 0.95), ring=(0.0022, 0.0042)):
    """Sawn boards along x: rings cut at each board's own angle, pores, glue lines and staggered butt joints."""
    px = width / size[0]
    shape = (round(size[1] * px), width)
    y, x = (np.mgrid[: shape[0], : shape[1]] / px).astype(np.float32)
    row = np.minimum((y / stave).astype(int), int(size[1] / stave))
    piece, joint = np.zeros(shape, int), np.full(shape, 1.0, np.float32)
    count = 0
    for r in range(row.max() + 1):
        band = np.flatnonzero(row[:, 0] == r)
        if not len(band):
            continue
        cuts = np.cumsum(np.r_[rng.uniform(0.0, joints[1]), rng.uniform(*joints, int(size[0] / joints[0]) + 2)])
        piece[band] = count + np.searchsorted(cuts, x[0])
        joint[band] = abs(x[0][:, None] - cuts).min(1)
        count = piece[band].max() + 1
    tone, warm, pitch = rng.normal(0, 1, count), rng.normal(0, 1, count), rng.uniform(*ring, count)
    middle, deep, lean = rng.uniform(-1.5, 2.5, count) * stave, rng.uniform(0.004, 0.05, count), rng.normal(0, 0.012, count)
    local = y - row * stave
    wave = 0.0022 * fbm(shape, (90, 1300), rng, 4)
    radius = np.hypot(local - middle[piece] + lean[piece] * x + wave, deep[piece] + 0.4 * wave)
    phase = radius / pitch[piece] % 1
    late = phase**3 * smoothstep((1 - phase) / 0.10)
    fibre = fbm(shape, (2.2, 170), rng, 3)
    pore = smoothstep(1.6 * (fbm(shape, (1.4, 34), rng, 2) - 1.5))
    cloud = fbm(shape, (240, 700), rng, 4)
    grain = 0.42 * late + 0.055 * fibre + 0.10 * tone[piece] + 0.05 * cloud + 0.18 * pore
    colour = mix(pale, dark, np.clip(0.12 + grain, 0, 1)) * (1 + 0.012 * warm[piece][..., None] * (1.0, 0.0, -1.6))
    seam = np.exp(-((np.minimum(np.minimum(local, stave - local), joint) / 0.00055) ** 2))
    height = -2.2e-5 * late + 9e-6 * fibre - 4e-5 * pore - 1.4e-4 * seam
    return colour, seam, height, fibre, px


def counter_maps(folder):
    """An oiled maple counter after years of crates, wet produce and knives."""
    rng = np.random.default_rng(172)
    colour, seam, height, fibre, px = timber(COUNTER, 4096, 0.043, (0.650, 0.490, 0.335), (0.370, 0.240, 0.145), rng, joints=(0.7, 1.9))
    shape = seam.shape
    wear = smoothstep(0.45 + 0.42 * fbm(shape, (420, 620), rng, 5))
    marks = scratches(shape, 420, 0.13 * px, rng)
    ring = np.zeros(shape, np.float32)
    yy, xx = np.mgrid[: shape[0], : shape[1]] / px
    broken = np.clip(0.55 + 0.5 * fbm(shape, (70, 70), rng, 3), 0, 1)
    # Damp rings left by tubs, and juice marks in front of the crate.
    for x, y, r in ((0.42, 0.02, 0.052), (0.47, 0.055, 0.052), (-0.38, 0.52, 0.075), (0.80, 0.33, 0.06)):
        off = np.hypot(xx - x - COUNTER[0] / 2, yy - (0.74 - y))
        ring += 0.55 * np.exp(-(((off - r) / 0.0016) ** 2)) * broken + 0.10 * smoothstep((r - off) / 0.006)
    drops = smoothstep(3 * (fbm(shape, (26, 26), rng, 2) - 2.75)) * smoothstep(0.2 + 0.8 * fbm(shape, (500, 500), rng, 2))
    colour = colour * (1 - 0.40 * seam[..., None]) * (1 - 0.16 * ring[..., None]) * (1 - 0.13 * drops[..., None])
    colour = mix(colour, (0.70, 0.575, 0.435), 0.26 * wear)
    colour = colour * (1 - 0.20 * marks[..., None])
    rough = 0.38 + 0.13 * wear + 0.028 * fibre + 0.10 * marks - 0.05 * ring + 0.25 * seam
    return dict(
        diffuse_reflection_color_image=save_map(folder / "counter_colour.png", colour),
        specular_reflection_roughness_image=save_map(folder / "counter_rough.png", rough),
        geometry_normal_image=save_map(folder / "counter_normal.png", normal_map(height - 5e-5 * marks, 1 / px, 1.0)),
    )


def crate_maps(folder, name="crate", stain=(1.0, 1.0, 1.0)):
    """Rough poplar slats. The top strip of the map holds end grain for the sawn ends."""
    rng = np.random.default_rng(31)
    colour, seam, height, fibre, px = timber(
        CRATE, 2048, CRATE[1] / 6, (0.80, 0.68, 0.50), (0.52, 0.37, 0.23), rng, joints=(3.0, 3.1), ring=(0.003, 0.007)
    )
    shape = seam.shape
    grime = np.clip(0.5 + 0.5 * fbm(shape, (300, 420), rng, 5), 0, 1.4)
    fuzz = fbm(shape, (2.5, 46), rng, 3)
    colour = colour * (1 - 0.17 * grime[..., None]) * (1 + 0.035 * fuzz[..., None])
    height = height + 2.4e-5 * fuzz
    ends = slice(0, shape[0] // 6)
    yy, xx = np.mgrid[ends, : shape[1]] / px
    arcs = np.hypot(xx % 0.11 - 0.05, yy + 0.02 + 0.0012 * fbm(xx.shape, (30, 30), rng, 3)) / 0.0032 % 1
    colour[ends] = mix((0.62, 0.48, 0.32), (0.40, 0.27, 0.16), arcs**2) * (1 + 0.05 * fbm(xx.shape, (2, 2), rng, 1)[..., None])
    height[ends] = 2e-5 * fbm(xx.shape, (2, 2), rng, 1)
    return dict(
        diffuse_reflection_color_image=save_map(folder / f"{name}_colour.png", colour * stain),
        geometry_normal_image=save_map(folder / f"{name}_normal.png", normal_map(height, 1 / px, 1.0)),
    )


def metal_maps(folder):
    """Brushed alloy with rubbed patches, fingerprints and fine handling scratches. One tile is 80 mm."""
    rng = np.random.default_rng(64)
    shape = (1024, 1024)
    brush = fbm(shape, (420, 1.6), rng, 2)
    smear = smoothstep(0.4 + 0.5 * fbm(shape, (190, 190), rng, 4))
    yy, xx = np.mgrid[:1024, :1024].astype(np.float32)
    prints = np.zeros(shape, np.float32)
    for x, y, a in rng.uniform((90, 90, 0), (930, 930, 3.1), (7, 3)):
        u, v = (xx - x) * np.cos(a) + (yy - y) * np.sin(a), (yy - y) * np.cos(a) - (xx - x) * np.sin(a)
        ridges = 0.5 + 0.5 * np.sin(0.75 * np.hypot(u, v * 0.8 + 45) + 0.6 * np.sin(u / 21))
        prints += ridges * np.exp(-((u / 62) ** 4) - (v / 88) ** 4)
    marks = scratches(shape, 90, 260, rng)
    rough = 0.27 + 0.035 * brush + 0.10 * smear + 0.13 * prints + 0.12 * marks
    return dict(
        specular_reflection_roughness_image=save_map(folder / "metal_rough.png", rough),
        geometry_normal_image=save_map(folder / "metal_normal.png", normal_map(0.010 * brush - 0.05 * marks, 1.0, 1.0)),
    )


def housing_maps(folder):
    """Moulded shell with a spark-eroded texture, a parting line and rubbed grey patches. One tile is 80 mm."""
    rng = np.random.default_rng(65)
    shape = (1024, 1024)
    grit = fbm(shape, (5, 5), rng, 2)
    rub = smoothstep(1.3 * (fbm(shape, (150, 150), rng, 5) - 0.75))
    marks = scratches(shape, 70, 150, rng)
    colour = mix((0.225, 0.275, 0.295), (0.36, 0.40, 0.41), np.clip(0.45 * rub + 0.55 * marks, 0, 1))
    return dict(
        diffuse_reflection_color_image=save_map(folder / "housing_colour.png", colour * (1 + 0.02 * grit[..., None])),
        specular_reflection_roughness_image=save_map(folder / "housing_rough.png", 0.47 + 0.05 * grit - 0.12 * rub),
        geometry_normal_image=save_map(folder / "housing_normal.png", normal_map(0.12 * grit, 1.0, 1.0)),
    )


def tile_maps(folder):
    """Hand-glazed ceramic: slow ripples in the glaze, crazing dust and wipe marks. One map tile is 0.6 m."""
    rng = np.random.default_rng(147)
    shape = (1024, 1024)
    ripple = fbm(shape, (70, 90), rng, 3)
    wipe = fbm(shape, (60, 500), rng, 4)
    return dict(
        specular_reflection_roughness_image=save_map(folder / "tile_rough.png", 0.16 + 0.05 * abs(wipe)),
        geometry_normal_image=save_map(folder / "tile_normal.png", normal_map(1.3 * ripple, 1.0, 1.0)),
    )


def skin_maps(folder, name, base, second, seed, *, stretch=(120, 120), speck=0.0, rough=0.35, relief=0.4):
    """Produce skin for the display behind the counter. One tile is 0.12 m."""
    rng = np.random.default_rng(seed)
    shape = (512, 512)
    blend = np.clip(0.4 + 0.33 * fbm(shape, stretch, rng, 4), 0, 1)
    colour = mix(base, second, blend)
    dots = smoothstep(2 * (fbm(shape, (7, 7), rng, 1) - 1.7))
    colour = mix(colour, np.clip(np.array(base) * 1.5 + 0.12, 0, 1), speck * dots)
    return dict(
        diffuse_reflection_color_image=save_map(folder / f"{name}_colour.png", colour),
        geometry_normal_image=save_map(folder / f"{name}_normal.png", normal_map(relief * fbm(shape, (12, 12), rng, 3))),
        specular_reflection_roughness=rough,
    )


def slate_maps(folder, name, lines, seed, soft=1.1):
    """A wiped chalkboard price card. ``soft`` blurs lettering that is far out of focus, which would render as noise."""
    rng = np.random.default_rng(seed)
    w, h = 720, 440
    text = Image.new("L", (w, h))
    draw = ImageDraw.Draw(text)
    for words, size, row in lines:
        draw.text((w / 2, row), words, font=font(size), anchor="mm", fill=255)
    text = np.asarray(text.rotate(rng.uniform(-2, 2), Image.BICUBIC).filter(ImageFilter.GaussianBlur(soft)), np.float32) / 255
    chalk = text * np.clip(0.82 + 0.12 * fbm((h, w), (14, 14), rng, 3), 0, 1)
    dust = np.clip(0.055 + 0.035 * fbm((h, w), (60, 160), rng, 4), 0, 1)
    colour = mix((0.115, 0.125, 0.12), (0.93, 0.92, 0.87), np.clip(chalk + dust, 0, 1))
    return dict(diffuse_reflection_color_image=save_map(folder / f"{name}.png", colour), specular_reflection_roughness=0.8)


def room_map(folder):
    """The shop in every direction the set does not cover: ceiling panels, a bright street front, dim shelves."""
    h, w = 512, 1024
    d = sphere_directions(h, w)
    rng = np.random.default_rng(5)
    x, y, z = np.moveaxis(d, 2, 0)
    colour = mix((0.30, 0.27, 0.235), (0.52, 0.52, 0.50), smoothstep((z + 0.25) / 0.9))
    colour = mix(colour, (0.17, 0.145, 0.12), smoothstep((-z - 0.05) / 0.4))
    clutter = fbm((h, w), (40, 26), rng, 4)
    band = np.exp(-(((z - 0.06) / 0.20) ** 2))
    colour = colour * (1 + 0.20 * band * clutter)[..., None]
    street = smoothstep((-y - 0.62) / 0.08) * smoothstep((0.46 - abs(z - 0.16)) / 0.05) * smoothstep((0.35 - x) / 0.05)
    bars = np.minimum(abs((x + 0.55) % 0.36 - 0.18), abs(z - 0.24)) > 0.018
    colour = mix(colour, (0.93, 0.97, 1.0), 0.85 * street * bars)
    for a, b in ((0.0, -0.5), (0.0, 0.5), (-0.9, 0.0), (0.9, 0.0)):
        up = np.maximum(z, 1e-3)
        panel = smoothstep((0.16 - abs(x / up - a)) / 0.02) * smoothstep((0.34 - abs(y / up - b)) / 0.02) * (z > 0.2)
        colour = mix(colour, (1.0, 0.965, 0.90), panel)
    return save_map(folder / "room.png", gaussian_filter(colour, (1.0, 1.0, 0)))


def maps_folder(output):
    folder = Path(output) / "maps"
    folder.mkdir()
    return folder


def leaf_maps(folder):
    """A citrus leaf: pale midrib and side veins over glossy dark green. u runs from stalk to tip."""
    rng = np.random.default_rng(23)
    h, w = 256, 512
    s, t = (np.arange(w) + 0.5) / w, 2 * (np.arange(h) + 0.5) / h - 1
    s, t = s[None], t[:, None]
    rib = np.exp(-((t / 0.045) ** 2)) * (1 - 0.6 * s)
    side = (s * 9 - 1.7 * abs(t) ** 1.2 + 0.18 * np.sign(t)) % 1
    vein = np.exp(-(((side - 0.5) / 0.075) ** 2)) * (1 - 0.6 * abs(t))
    tone = np.clip(0.45 + 0.25 * fbm((h, w), (70, 90), rng, 4), 0, 1)
    colour = mix((0.10, 0.25, 0.07), (0.23, 0.40, 0.11), tone)
    colour = mix(colour, (0.50, 0.60, 0.27), np.clip(0.75 * rib + 0.22 * vein, 0, 1))
    height = 5.0 * rib + 2.2 * vein + 0.4 * fbm((h, w), (9, 9), rng, 2)
    return dict(
        diffuse_reflection_color_image=save_map(folder / "leaf_colour.png", colour),
        geometry_normal_image=save_map(folder / "leaf_normal.png", normal_map(height, 1.0, 0.35)),
        specular_reflection_roughness=0.34,
    )


def display_map(folder):
    """An unlit seven-segment display that reads zero."""
    w, h = 848, 192
    image = Image.new("RGB", (w, h), (24, 30, 26))
    draw = ImageDraw.Draw(image)
    for x in range(4):
        left, top, wide, tall = 250 + 120 * x, 34, 70, 122
        for part in ((0, 0, wide, 0), (0, tall, wide, tall), (0, 0, 0, tall), (wide, 0, wide, tall)):
            box = left + part[0], top + part[1], left + part[2], top + part[3]
            draw.line(box, fill=(150, 214, 160), width=13)
    draw.ellipse((342, 148, 358, 164), fill=(150, 214, 160))
    image = image.filter(ImageFilter.GaussianBlur(1.0))
    return dict(
        diffuse_reflection_color_image=save_map(folder / "display.png", np.asarray(image, np.float32) / 255),
        specular_reflection_roughness=0.12,
    )
