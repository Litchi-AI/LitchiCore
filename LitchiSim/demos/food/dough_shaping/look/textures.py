"""Deterministic maps for the pastry counter. Every map is drawn here; there are no photo textures.

Colours are linear light. Flat maps cover a stated size in metres, with u along x and v along y.
"""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from litchisim.render.finish import encoded, normal_map, save_map
from litchisim.render.ovrtx.solids import smoothstep

from ..rolling import BOARD, CX, CY

PITCH = 2 * BOARD[0] / 4096  # metres per pixel of the board maps
FLOUR = np.array([0.80, 0.765, 0.69], np.float32)


def save(folder, name, **maps):
    """Write the maps of one finish and return their paths."""
    return {
        kind: save_map(
            folder / f"{name}_{kind}.png", encoded(x) if kind == "color" else x
        )
        for kind, x in maps.items()
    }


def cloud(shape, cells, rng, octaves=5, gain=0.5):
    """Tileable value noise in [0, 1]. ``cells`` is the coarsest grid (rows, columns)."""
    total, weight = np.zeros(shape, np.float32), 1.0
    for octave in range(octaves):
        rows, cols = (max(1, round(c * 2**octave)) for c in cells)
        if min(shape[0] / rows, shape[1] / cols) < 1.5:
            break
        grid = np.pad(rng.random((rows, cols), dtype=np.float32), 3, mode="wrap")
        total += weight * np.asarray(
            Image.fromarray(grid).resize(
                shape[::-1], Image.BICUBIC, box=(3, 3, 3 + cols, 3 + rows)
            )
        )
        weight *= gain
    low, high = np.percentile(total[::4, ::4], (1, 99))
    return np.clip((total - low) / (high - low), 0, 1)


def streaks(shape, sigma, rng):
    """Tileable noise smeared by ``sigma`` pixels (rows, columns), with unit deviation."""
    x = rng.standard_normal(shape).astype(np.float32)
    x = gaussian_filter(x, sigma, mode="wrap")
    return x / x.std()


def settle(depth, rng, clump):
    """Break a smooth flour depth into single grains and clumps of about ``clump`` pixels, keeping its mean."""
    grain = rng.poisson(1.6 * depth).astype(np.float32) / 1.6
    heavy = rng.poisson(0.035 * depth) * rng.gamma(1.5, 1.0, depth.shape)
    heavy = gaussian_filter(heavy.astype(np.float32), clump) / 0.0525
    return 0.25 * depth + 0.40 * gaussian_filter(grain, 0.7) + 0.35 * heavy


def step(a, b, x):
    return smoothstep((x - a) / (b - a))


def mix(a, b, w):
    return a * (1 - w) + b * w


def rgb(*values):
    return np.array(values, np.float32)


def board_grid():
    """World x and y of every board pixel. The first row is the edge near the wall."""
    rows = round(2 * BOARD[1] / PITCH)
    x = CX - BOARD[0] + (np.arange(4096, dtype=np.float32) + 0.5) * PITCH
    y = CY + BOARD[1] - (np.arange(rows, dtype=np.float32) + 0.5) * PITCH
    return np.meshgrid(x, y)


def staves(xx, yy, rng):
    """Edge-glued beech: rings cut by each stave's face, fibres, ray flecks, cuts and wear.

    Returns linear colour, height (m), roughness and a mask of hollows that hold flour.
    """
    shape = h, w = xx.shape
    tone, shade, seam = (np.zeros(shape, np.float32) for _ in range(3))
    wave = cloud(shape, (3, 4), rng, 4, 0.45) - 0.5
    top = 0
    while top < h:
        rows = slice(top, min(top + int(rng.uniform(0.043, 0.071) / PITCH), h))
        x, y = xx[rows], yy[rows]
        # Distance from the pith of the tree this stave was sawn from.
        across = (
            y - y.mean() + rng.uniform(-0.05, 0.05) + rng.normal(0, 0.02) * x
        ) + 0.011 * wave[rows]
        depth = (
            rng.uniform(0.02, 0.10)
            + rng.normal(0, 0.03) * x
            + 0.014 * np.roll(wave, 811, 1)[rows]
        )
        ring = np.hypot(across, depth) / rng.uniform(0.0022, 0.0036)
        phase = ring - np.floor(ring)
        tone[rows] = (
            phase**1.6 * (1 - step(0.82, 1, phase)) * rng.uniform(0.45, 0.85)
        )
        shade[rows] = rng.normal(0, 0.16)
        rim = np.minimum(np.arange(len(x)), np.arange(len(x))[::-1])[:, None]
        seam[rows] = np.exp(-(((rim + 0.5) / 1.2) ** 2))
        top = rows.stop
    fibre = streaks(shape, (0.7, 46), rng)
    figure = streaks(shape, (5, 260), rng)
    fleck = step(1.9, 3.1, streaks(shape, (0.9, 7), rng))
    pore = step(2.0, 3.3, streaks(shape, (0.6, 5), rng))
    cuts = np.zeros(shape, np.float32)
    for _ in range(330):
        x, y = rng.normal(0.62 * w, 0.2 * w), rng.normal(0.38 * h, 0.2 * h)
        s = np.arange(0, rng.gamma(3.0, 75.0), 0.5)
        a, bend = rng.normal(np.deg2rad(72), 0.33), rng.normal(0, 2e-4)
        u, v = x + s * np.cos(a), y + s * np.sin(a) + bend * s * s
        keep = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        ends = np.minimum(s, s[-1] - s)[keep] / 40
        cuts[v[keep].astype(int), u[keep].astype(int)] = rng.uniform(
            0.2, 1
        ) * np.minimum(ends, 1)
    cuts = 1.4 * gaussian_filter(cuts, 0.6)
    worn = cloud(shape, (3, 4), rng, 6, 0.55)
    blotch = cloud(shape, (7, 11), rng, 6, 0.6)
    grey = np.clip(
        0.16 + 0.5 * tone + shade + 0.05 * fibre + 0.05 * figure + 0.26 * (blotch - 0.5),
        0,
        1,
    )
    color = mix(rgb(0.43, 0.255, 0.122), rgb(0.200, 0.098, 0.040), grey[..., None])
    color *= (1 - 0.22 * fleck - 0.32 * pore - 0.62 * seam)[..., None]
    # Scrubbing bleaches the middle; hands and oil darken the rim.
    edge = np.minimum(BOARD[0] - abs(xx - CX), BOARD[1] - abs(yy - CY))
    oil = step(0.085, 0.0, edge + 0.05 * (worn - 0.5))
    bleach = step(0.35, 0.85, worn) * (1 - oil)
    color = mix(color, rgb(0.50, 0.375, 0.24), 0.20 * bleach[..., None])
    color *= (1 - 0.30 * oil * (0.6 + 0.4 * blotch))[..., None]
    for cx, cy, r in ((0.27, 0.285, 0.046), (-0.245, 0.215, 0.058), (0.10, 0.33, 0.036)):
        gap = np.hypot(xx - cx, yy - cy) - r + 0.004 * (blotch - 0.5)
        ring = np.exp(-((gap / 0.0016) ** 2)) * step(0.3, 0.7, np.roll(worn, 901, 1))
        color *= (1 - 0.30 * ring - 0.05 * step(0, 0.003, -gap))[..., None]
    height = (
        1.3e-5 * tone + 5e-6 * fibre - 4e-5 * pore - 1.4e-4 * seam - 7e-5 * cuts
    ) + 1.6e-4 * (worn - 0.5)
    rough = 0.50 + 0.10 * bleach - 0.13 * oil + 0.03 * fibre
    return color, height, rough, np.clip(pore + cuts + 0.8 * seam, 0, 1)


def flour_depth(xx, yy, rng):
    """Flour on the board in units of the depth that hides the wood.

    A thrown handful, a film worked in by the pin along y, and marks of a wiping hand.
    """
    shape = h, w = xx.shape
    grains = np.zeros(shape, np.float32)

    def throw(x, y, weight):
        i, j = ((yy[0, 0] - y) / PITCH).astype(int), ((x - xx[0, 0]) / PITCH).astype(int)
        keep = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        np.add.at(grains, (i[keep], j[keep]), weight[keep].astype(np.float32))

    # Each throw leaves the hand as a few streams that open into a fan.
    for px, py, heading, spread, reach, count in (
        (0.17, 0.31, 214, 26, 0.30, 260000),
        (-0.14, 0.30, -42, 24, 0.26, 190000),
        (0.02, 0.20, -90, 60, 0.20, 150000),
        (0.22, 0.02, 160, 30, 0.22, 70000),
        (-0.24, 0.05, 20, 34, 0.20, 60000),
    ):
        stream = rng.normal(0, 0.6 * np.deg2rad(spread), 34)[rng.integers(34, size=count)]
        a = np.deg2rad(heading) + stream + rng.normal(0, 0.10, count)
        r = 1.5 * reach * rng.beta(1.5, 2.2, count)
        throw(
            px + r * np.cos(a) + rng.normal(0, 0.010, count),
            py + r * np.sin(a) + rng.normal(0, 0.010, count),
            rng.gamma(0.6, 1.0, count),
        )
    n = 5200
    throw(rng.normal(0.02, 0.15, n), rng.normal(0.15, 0.10, n), rng.gamma(1.0, 3.0, n))
    depth = 1.5 * (0.4 * grains + 0.6 * gaussian_filter(grains, 1.3))

    # The working film is thickest around the dough. Fibres hold it; the pin leaves faint lanes along y.
    patch = cloud(shape, (4, 6), rng, 5, 0.55)
    fine = cloud(shape, (170, 270), rng, 3, 0.7)
    pull = cloud(shape, (3, 90), rng, 3, 0.6)
    film = np.zeros(shape, np.float32)
    for px, py, sx, sy, load in (
        (0.00, 0.02, 0.095, 0.080, 0.42),
        (-0.05, 0.12, 0.070, 0.055, 0.26),
        (0.09, 0.11, 0.060, 0.075, 0.24),
        (0.12, -0.04, 0.050, 0.040, 0.20),
        (-0.11, -0.05, 0.045, 0.035, 0.18),
    ):
        film += load * np.exp(-0.5 * (((xx - px) / sx) ** 2 + ((yy - py) / sy) ** 2))
    film *= (0.06 + 2.1 * patch**1.7) * (0.60 + 0.80 * pull)
    # Lifting and turning the sheet has left the cleaner print of where it lay.
    rim = np.hypot(xx - 0.034, (yy - 0.098) * 1.08) - 0.074 - 0.006 * (patch - 0.5)
    film = film * (1 - 0.72 * step(0.007, -0.004, rim)) + 0.14 * np.exp(-(((rim - 0.004) / 0.004) ** 2)) * pull
    # Both ends of the barrel plough a thin line of flour.
    for px, lean, load in ((-0.083, 0.02, 0.9), (0.081, -0.03, 1.1), (0.088, 0.05, 0.5)):
        gap = xx - px - lean * (yy - 0.03) - 0.004 * (patch - 0.5)
        run = np.exp(-(((yy - 0.03) / 0.085) ** 4)) * step(0.35, 0.8, pull)
        film += load * run * np.exp(-((gap / 0.0011) ** 2))
    depth += settle(film, rng, 1.6)

    # Palm and finger wipes behind the dough thin the flour and pile it at the far side.
    soft = gaussian_filter(depth, 9)
    lines = cloud((700, 500), (230, 3), rng, 2, 0.6)
    for cx, cy, radius, a0, a1, width in (
        (0.10, -0.10, 0.355, 62, 116, 0.034),
        (-0.13, 0.03, 0.225, 48, 128, 0.030),
        (0.30, 0.13, 0.150, 92, 176, 0.026),
    ):
        r = np.hypot(xx - cx, yy - cy) - radius + 0.008 * (patch - 0.5)
        a = np.rad2deg(np.arctan2(yy - cy, xx - cx))
        box = (abs(r) < 1.5 * width) & (a > a0) & (a < a1)
        u, d = (a[box] - a0) / (a1 - a0), r[box] / width
        line = map_coordinates(lines, ((d + 1.5) * 233, u * 499), order=1)
        along = step(0, 0.25, u + 0.2 * (line - 0.5)) * (
            1 - step(0.68, 1, u + 0.35 * (line - 0.5))
        )
        band = step(-1.1, -0.7, d) * (1 - step(0.75, 1.1, d + 0.2 * (line - 0.5)))
        depth[box] *= 1 - 0.94 * along * band * (0.45 + 0.55 * step(0.2, 0.75, line))
        ridge = np.exp(-(((d - 1.08) / 0.13) ** 2))
        depth[box] += along * ridge * soft[box] * 1.3 * fine[box]
    return np.maximum(depth, 0), fine


def board_maps(folder):
    """The top of the pastry board under its flour."""
    rng = np.random.default_rng(31)
    xx, yy = board_grid()
    wood, height, rough, hollow = staves(xx, yy, rng)
    depth, fine = flour_depth(xx, yy, rng)
    near = step(0.02, 0.30, gaussian_filter(depth, 14))
    cover = 1 - np.exp(-(depth + 0.8 * near * hollow))
    white = FLOUR * (0.93 + 0.07 * fine[..., None])
    relief = height * (1 - cover) + 7e-5 * gaussian_filter(np.minimum(depth, 4), 0.8)
    return save(
        folder,
        "board",
        color=mix(wood, white, cover[..., None]),
        normal=normal_map(relief, PITCH),
        rough=mix(rough, 0.94, np.sqrt(cover)),
    )


def end_grain_maps(folder):
    """End grain of the glued staves: arcs of growth rings and open pores. One tile is 0.12 m by 0.03 m."""
    rng = np.random.default_rng(37)
    shape = 512, 2048
    pitch = 0.12 / shape[1]
    y, x = np.mgrid[: shape[0], : shape[1]] * pitch
    tone = np.zeros(shape, np.float32)
    for left in np.arange(0, 0.12, 0.06):
        column = (x >= left) & (x < left + 0.06)
        ring = np.hypot(x - left - rng.uniform(0, 0.06), y + rng.uniform(0.02, 0.05))
        phase = np.modf(ring / 0.0026)[0]
        tone[column] = (phase * (1 - step(0.8, 1, phase)))[column]
        tone += 0.8 * np.exp(-(((x - left) / 0.0002) ** 2))
    pores = step(1.5, 2.6, streaks(shape, 0.9, rng))
    color = mix(rgb(0.36, 0.205, 0.098), rgb(0.165, 0.08, 0.034), tone[..., None])
    return save(
        folder,
        "end_grain",
        color=color * (1 - 0.4 * pores[..., None]),
        normal=normal_map(-3e-5 * pores - 1e-5 * tone, pitch),
    )


def pin_maps(folder):
    """The barrel of the pin: grain along the axis (u), flour rolled into the pores around it (v)."""
    rng = np.random.default_rng(41)
    shape = 2048, 2560
    v = np.arange(shape[0])[:, None] / shape[0]
    wave = cloud(shape, (3, 2), rng, 4, 0.4) - 0.5
    ring = 9 * np.sin(2 * np.pi * (v + 0.02 * wave)) + 5 * wave
    phase = ring - np.floor(ring)
    tone = phase**1.5 * (1 - step(0.8, 1, phase))
    fibre, figure = streaks(shape, (0.8, 60), rng), streaks(shape, (9, 300), rng)
    pore = step(1.5, 2.7, streaks(shape, (0.9, 16), rng))
    grey = np.clip(0.18 + 0.42 * tone + 0.06 * fibre + 0.09 * figure, 0, 1)
    color = mix(rgb(0.50, 0.30, 0.145), rgb(0.235, 0.115, 0.045), grey[..., None])
    color *= (1 - 0.42 * pore)[..., None]
    # Flour sticks where the pin meets the dough and thins towards both ends.
    u = abs((np.arange(shape[1]) + 0.5) / shape[1] - 0.5)[None]
    patch, drag = cloud(shape, (5, 6), rng, 6, 0.6), cloud(shape, (5, 46), rng, 3)
    load = 1 - step(0.30, 0.48, u + 0.10 * (patch - 0.5))
    dust = settle(load * (0.08 + 0.72 * patch**2) * (0.74 + 0.52 * drag), rng, 3.0)
    cover = 1 - np.exp(-(dust + 1.3 * pore * load))
    color = mix(color, FLOUR, cover[..., None])
    relief = 3e-5 * gaussian_filter(dust, 0.8) - 3e-5 * pore * (1 - cover) + 3e-6 * fibre
    return save(
        folder,
        "pin",
        color=color,
        rough=0.38 + 0.5 * np.sqrt(cover) + 0.02 * fibre,
        normal=normal_map(relief, 0.138 / shape[0]),
    )


def wood_maps(folder):
    """Handled beech for grips and tools. Grain runs along u; one tile is 0.3 m."""
    rng = np.random.default_rng(43)
    shape = 1024, 2048
    fibre, figure = streaks(shape, (0.8, 60), rng), streaks(shape, (14, 240), rng)
    pore = step(1.6, 2.8, streaks(shape, (0.8, 9), rng))
    hand = cloud(shape, (4, 5), rng, 5)
    grey = np.clip(0.35 + 0.10 * fibre + 0.20 * figure + 0.25 * (hand - 0.5), 0, 1)
    color = mix(rgb(0.43, 0.25, 0.118), rgb(0.19, 0.092, 0.037), grey[..., None])
    return save(
        folder,
        "wood",
        color=color * (1 - 0.4 * pore[..., None]),
        rough=0.36 + 0.16 * hand + 0.02 * fibre,
        normal=normal_map(4e-6 * fibre - 3e-5 * pore, 0.3 / shape[1]),
    )


def dough_maps(folder):
    """Dough skin in material coordinates: moist, floured and pitted. One tile is 0.3 m."""
    rng = np.random.default_rng(47)
    shape = 3072, 3072
    pitch = 0.3 / shape[0]
    broad, patch = cloud(shape, (7, 7), rng, 4), cloud(shape, (22, 22), rng, 6, 0.6)
    fine, grain = cloud(shape, (300, 300), rng, 3, 0.7), streaks(shape, 0.9, rng)
    pull = cloud(shape, (14, 120), rng, 4)  # faint stretch lines along the strokes
    dust = step(0.32, 1.0, 0.38 * broad + 0.28 * patch + 0.18 * pull + 0.16 * fine)
    film = 1 - np.exp(-1.1 * settle(dust, rng, 2.2))
    speck = step(2.5, 3.6, streaks(shape, 1.5, rng))
    pits = np.zeros(shape, np.float32)
    n = 5200
    pits[rng.integers(shape[0], size=n), rng.integers(shape[1], size=n)] = rng.gamma(
        2.0, 1.0, n
    )
    pits = sum(
        gaussian_filter(np.where(low, pits, 0), s, mode="wrap") * s * s * 6
        for low, s in ((pits < 2.2, 2.0), (pits >= 2.2, 4.5))
    )
    pits = np.clip(pits / 3, 0, 1)
    color = mix(rgb(0.775, 0.635, 0.425), rgb(0.88, 0.84, 0.75), film[..., None])
    color *= (1 - 0.15 * pits - 0.05 * (1 - patch) * (1 - dust))[..., None]
    color = mix(color, FLOUR * 1.05, 0.7 * speck[..., None])
    height = (
        1.6e-4 * patch
        + 1.0e-4 * pull
        + 2.0e-5 * film
        + 4e-6 * grain
        + 6e-5 * speck
        - 1.8e-4 * pits
    )
    return save(
        folder,
        "dough",
        color=color,
        rough=0.48 + 0.40 * film,
        normal=normal_map(gaussian_filter(height, 0.8, mode="wrap"), pitch, wrap=True),
    )


def stone_maps(folder):
    """Honed grey-green counter stone with dried flour smears. One tile is 0.8 m."""
    rng = np.random.default_rng(53)
    shape = 4096, 4096
    base, vein = cloud(shape, (9, 9), rng, 7, 0.7), cloud(shape, (3, 4), rng, 7, 0.55)
    crystal, mica, spar = (streaks(shape, s, rng) for s in (4.5, 2.6, 3.4))
    crystal = np.clip(0.5 + 0.25 * crystal, 0, 1)
    line = np.exp(-(((vein - 0.5) / 0.006) ** 2)) * step(0.45, 0.9, base)
    color = mix(rgb(0.088, 0.098, 0.094), rgb(0.128, 0.138, 0.130), base[..., None])
    color *= (0.86 + 0.28 * crystal)[..., None]
    color *= (1 - 0.60 * step(1.05, 1.45, mica) + 0.70 * step(1.25, 1.65, spar))[..., None]
    color = mix(color, rgb(0.30, 0.30, 0.28), 0.30 * line[..., None])
    wipe = cloud(shape, (5, 4), rng, 5, 0.5)
    dust = 0.10 * step(0.50, 1.0, wipe) * (0.5 + crystal)
    cover = 1 - np.exp(-0.8 * dust)
    return save(
        folder,
        "stone",
        color=mix(color, FLOUR, cover[..., None]),
        rough=0.20 + 0.10 * base + 0.45 * cover,
        normal=normal_map(9e-6 * crystal + 1e-5 * base, 0.8 / shape[0], wrap=True),
    )


def steel_maps(folder):
    """Kitchen steel ground along u, with fine scratches and dull smears. One tile is 0.4 m."""
    rng = np.random.default_rng(59)
    shape = 2048, 2048
    brush = streaks(shape, (0.6, 70), rng)
    smear = cloud(shape, (6, 6), rng, 6, 0.6)
    print_ = step(0.60, 0.95, cloud(shape, (13, 13), rng, 5, 0.6))
    color = rgb(0.50, 0.505, 0.50) * (1 + 0.05 * brush - 0.10 * smear)[..., None]
    return save(
        folder,
        "steel",
        color=mix(color, FLOUR, 0.02 * print_[..., None]),
        rough=0.24 + 0.03 * brush + 0.10 * smear + 0.05 * print_,
        normal=normal_map(2.5e-7 * brush, 0.4 / shape[0], wrap=True),
    )


def shell_maps(folder):
    """Moulded robot covers: a fine texture, handling smudges and settled flour. One tile is 0.3 m."""
    rng = np.random.default_rng(61)
    shape = 2048, 2048
    grain, smudge = streaks(shape, 1.6, rng), cloud(shape, (6, 6), rng, 6, 0.55)
    settled = step(0.60, 1.0, cloud(shape, (10, 10), rng, 7, 0.65))
    return save(
        folder,
        "shell",
        rough=0.34 + 0.12 * smudge + 0.22 * settled,
        normal=normal_map(2.2e-6 * grain, 0.3 / shape[0], wrap=True),
    )


def cloth_maps(folder):
    """Plain-woven linen with two blue stripes per tile; one tile is 0.16 m."""
    rng = np.random.default_rng(67)
    shape = 2048, 2048
    threads = 160
    y, x = np.mgrid[: shape[0], : shape[1]] / shape[0] * threads
    warp, weft = abs(np.sin(np.pi * x)), abs(np.sin(np.pi * y))
    over = (np.floor(x) + np.floor(y)) % 2
    slub = cloud(shape, (4, 80), rng, 3) + cloud(shape, (80, 4), rng, 3)
    height = np.where(over, warp, weft) * (0.8 + 0.2 * slub)
    stripe = sum((abs(x / threads - at) < half) for at, half in ((0.10, 0.018), (0.16, 0.006)))
    color = mix(rgb(0.52, 0.47, 0.385), rgb(0.055, 0.095, 0.150), 0.85 * stripe[..., None])
    return save(
        folder,
        "cloth",
        color=color * (0.62 + 0.30 * height + 0.10 * slub)[..., None],
        normal=normal_map(1.6e-4 * height, 0.16 / shape[0], wrap=True),
    )


def bamboo_maps(folder):
    """Split bamboo with nodes and dark joints. The grain runs along u; one tile is 0.2 m."""
    rng = np.random.default_rng(71)
    shape = 1024, 1024
    grain = np.clip(0.5 + 0.2 * streaks(shape, (1.0, 70), rng), 0, 1)
    worn = cloud(shape, (4, 4), rng, 5)
    color = mix(rgb(0.24, 0.135, 0.052), rgb(0.50, 0.34, 0.165), grain[..., None])
    return save(
        folder,
        "bamboo",
        color=color * (0.72 + 0.28 * worn[..., None]),
        rough=0.42 + 0.15 * worn,
        normal=normal_map(2e-5 * grain, 0.2 / shape[1], wrap=True),
    )


def crumb_maps(folder):
    """Loose flour in clumps. One tile is 0.08 m."""
    rng = np.random.default_rng(73)
    shape = 1024, 1024
    crumb = np.clip(0.5 + 0.16 * streaks(shape, 9, rng) + 0.12 * streaks(shape, 2.5, rng), 0, 1)
    return save(
        folder,
        "flour",
        color=FLOUR * (0.92 + 0.12 * crumb[..., None]),
        normal=normal_map(1.6e-4 * crumb, 0.08 / shape[0], wrap=True),
    )
