"""Reproducible procedural maps for the freezer counter, written next to each exported stage."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.fft import irfft2, rfft2
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

STEEL_TILE = 0.60  # metres covered by one repeat of each map
FROST_TILE = 0.30
PAPER_TILE = 0.12
SHELL_TILE = 0.08
BOARD_CANVAS = 0.40
ICE_TILE = 0.10


def grain(shape, sigma, seed):
    """Tileable Gaussian noise with zero mean and unit variance; ``sigma`` is (rows, columns) in pixels."""
    x = rfft2(np.random.default_rng(seed).standard_normal(shape, dtype=np.float32), workers=4)
    fy, fx = np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None]
    x *= np.exp(-2 * np.pi**2 * ((fy * sigma[0]) ** 2 + (fx * sigma[1]) ** 2)).astype(np.float32)
    x = irfft2(x, s=shape, workers=4)
    return (x - x.mean()) / x.std()


def step(x, low, high):
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def save(path, x):
    x = np.clip(np.asarray(x) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(x[::-1]).save(path, compress_level=1)  # texture v grows upwards


def save_normal(path, height, pixel, tilt=(0.0, 0.0)):
    """Tangent-space normals of a height map in metres, plus an extra slope along rows and columns."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * pixel) + tilt[1]
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2 * pixel) + tilt[0]
    n = np.dstack([-dx, -dy, np.ones_like(dx)])
    save(path, 0.5 + 0.5 * n / np.linalg.norm(n, axis=2, keepdims=True))


def scratches(size, count, seed, length, slant=np.pi):
    """Fine curved scratches as a 0..1 mask that wraps at the border."""
    rng = np.random.default_rng(seed)
    image = Image.new("L", (size, size))
    draw = ImageDraw.Draw(image)
    for _ in range(count):
        a = rng.uniform(-slant, slant)
        s = np.linspace(0, rng.uniform(*length), 14)
        bend = rng.normal(0, 0.0016) * 2048 / size
        p = rng.uniform(0, size, 2) + np.c_[np.cos(a + bend * s), np.sin(a + bend * s)] * s[:, None]
        for ox in (-size, 0, size):
            for oy in (-size, 0, size):
                q = p + (ox, oy)
                if q.max(0).min() > 0 and q.min(0).max() < size:
                    draw.line([tuple(x) for x in q], fill=int(rng.uniform(60, 220)))
    return gaussian_filter(np.asarray(image, np.float32) / 255.0, 0.5, mode="wrap")


def brushed_steel(folder, size=4096):
    """Linear brushing along u with cross scratches, wiped haze and dried drops."""
    streak = grain((size, size), (0.7, 260), 1) + 0.45 * grain((size, size), (1.9, 520), 2)
    fine = grain((size, size), (0.45, 46), 3)
    cuts = scratches(size, 260, 4, (90, 900))
    haze = step(grain((size, size), (150, 260), 5) + 0.35 * grain((size, size), (18, 60), 6), 0.1, 2.1)
    y, x = np.mgrid[:size, :size].astype(np.float32)
    drops = np.zeros((size, size), np.float32)
    rng = np.random.default_rng(7)
    for _ in range(70):
        r = rng.uniform(9, 26)
        cx, cy = rng.uniform(60, size - 60, 2)
        box = np.s_[int(cy - 60) : int(cy + 60), int(cx - 60) : int(cx + 60)]
        d = np.hypot(x[box] - cx, y[box] - cy) - r
        drops[box] = np.maximum(drops[box], np.exp(-((d / 1.8) ** 2)) + 0.25 * (d < 0))
    rough = 0.31 + 0.026 * streak + 0.014 * fine + 0.09 * haze + 0.10 * drops + 0.10 * cuts
    save(folder / "steel_roughness.png", np.clip(rough, 0.12, 0.62))
    height = 3.0e-6 * streak + 1.1e-6 * fine - 7e-6 * cuts
    save_normal(folder / "steel_normal.png", height, STEEL_TILE / size)
    tone = 0.63 + 0.014 * streak - 0.02 * haze - 0.05 * drops
    save(folder / "steel_color.png", np.dstack([tone, tone * 1.004, tone * 1.006]))


def frost(folder, size=4096):
    """Rime over satin steel. The second coordinate follows the tray's profile up from its floor.

    The lower half of the tile is the inside and the rim, where rime thins out towards the top. The upper half
    is the outside. Hairlines are a few centimetres long and stay as wide as the film view can resolve.
    """
    v = (np.arange(size) + 0.5)[:, None] / size * FROST_TILE
    outside = v > FROST_TILE / 2
    height = np.where(outside, v - FROST_TILE / 2, v)
    clumps = grain((size, size), (26, 26), 11) + 0.7 * grain((size, size), (8, 8), 12)
    crystal = grain((size, size), (1.8, 1.8), 13)
    hair = grain((size, size), (0.9, 90), 14) + 0.9 * grain((size, size), (2.0, 170), 15)
    hair = (hair + 0.9 * np.maximum(grain((size, size), (1.5, 60), 16) - 1.2, 0)) / 1.4
    # Long lines would read as turned grooves around the rim corners, so the rim only has a short satin nap.
    rim = step(v, 0.054, 0.058) * ~outside
    hair += (0.45 * grain((size, size), (1.0, 26), 18) - hair) * rim
    # The outer wall stands in front of the focus, so only broader brushing survives there.
    hair += (0.6 * hair + 1.0 * grain((size, size), (3.0, 330), 19)) * outside
    smudge = grain((size, size), (70, 190), 17)
    inner = np.clip(1.12 - height / 0.050, 0, 1) * (0.80 + 0.07 * clumps + 0.09 * crystal)
    outer = np.clip(0.45 - height / 0.040, 0, 1) * (0.62 + 0.05 * clumps + 0.10 * crystal)
    cover = np.clip(np.where(outside, outer, inner), 0, 0.93)
    bare = 1 - cover
    save(folder / "frost_metalness.png", bare)
    rough = 0.27 + (0.045 * hair + 0.020 * smudge) * bare + 0.42 * cover + 0.02 * crystal * cover
    save(folder / "frost_roughness.png", np.clip(rough, 0.12, 0.8))
    steel, ice = 0.74 + (0.030 * hair)[..., None] * np.ones(3), np.array([0.90, 0.93, 0.955])
    save(folder / "frost_color.png", steel + (ice - steel) * cover[..., None])
    relief = cover * (1.0e-5 * crystal + 4.5e-5 * clumps) + 4.5e-6 * hair * bare
    save_normal(folder / "frost_normal.png", relief, FROST_TILE / size)


def maple(p, noise):
    """Colour and pore depth of an edge-glued maple board at points (x, y, z); staves run along y."""
    x, y, z = np.moveaxis(p, -1, 0)
    width = 0.0432
    k = np.floor(x / width).astype(int)
    rng = np.random.default_rng(21)
    centre = np.c_[rng.uniform(-0.03, 0.03, 9), rng.choice([-1, 1], 9) * rng.uniform(0.035, 0.11, 9)]
    pitch, tone, drift = rng.uniform(0.0024, 0.0040, 9), rng.uniform(-0.055, 0.05, 9), rng.uniform(-0.05, 0.05, 9)
    k = k % 9
    wander = 0.0030 * np.sin(9.0 * y + 2.1 * k) + 0.0011 * np.sin(31.0 * y + 1.3 * k)
    r = np.hypot((x % width) - width / 2 - centre[k, 0] + wander, z - centre[k, 1] + drift[k] * y)
    phase = (r / pitch[k] + 0.35 * np.sin(3.0 * r / pitch[k] * 0.21)) % 1.0
    late = step(phase, 0.45, 0.93) * (1.0 - step(phase, 0.95, 1.0))
    seam = np.exp(-(((x + width / 2) % width - width / 2) / 0.00016) ** 2)
    base = np.array([0.735, 0.585, 0.430])
    shade = 1.0 + tone[k] - 0.085 * late + 0.026 * noise - 0.42 * seam
    warm = np.array([1.0, 1.0 - 0.05, 1.0 - 0.11])
    return base * shade[..., None] * (1 + (warm - 1) * late[..., None]), late + 0.35 * noise


def board(folder, size=4096):
    """One solid wood function sampled on the top, edge and end faces of the board, in one atlas.

    ``counter.board_uv`` places the faces: top at the origin, long edges right of it, one end above it
    and the other end, turned by a quarter, at u = 0.290.
    """
    pixel = BOARD_CANVAS / size
    v, u = (np.mgrid[:size, :size].astype(np.float32) + 0.5) * pixel
    along_v = grain((size, size), (110, 0.7), 22) + 0.5 * grain((size, size), (26, 0.5), 23)
    speckle = grain((size, size), (1.0, 1.0), 24)
    zero = np.zeros_like(u)
    top, edge, end = v < 0.368, u > 0.216, v >= 0.368
    p = np.stack([u, v, zero + 0.022], -1)
    near = u < 0.246
    sides = np.stack([np.where(near, 0.0, 0.212), v, np.where(near, u - 0.218, u - 0.248)], -1)
    p[edge & ~end] = sides[edge & ~end]
    p[end] = np.stack([u, zero, v - 0.371], -1)[end]
    far = (u > 0.285) & (v < 0.216)  # the other end, turned by a quarter
    p[far] = np.stack([v, zero + 0.365, u - 0.290], -1)[far]
    end |= far
    fibre = np.where(end, speckle, along_v)
    colour, pores = maple(p, fibre)
    cuts = np.where(top & ~edge, scratches(size, 190, 25, (80, 620), 0.5), 0.0)
    damp = step(grain((size, size), (190, 150), 26), 0.5, 2.0) * (top & ~edge)
    colour = colour * (1 - 0.13 * cuts[..., None] - 0.12 * damp[..., None])
    colour = np.where(end[..., None], colour * 0.80, colour)
    save(folder / "board_color.png", colour)
    save(folder / "board_roughness.png", np.clip(0.52 + 0.035 * fibre - 0.12 * damp + 0.08 * cuts, 0.3, 0.8))
    save_normal(folder / "board_normal.png", -3.2e-6 * pores - 2.6e-5 * cuts, pixel)


def paper(folder, size=1024):
    """Matte cup board with short fibres."""
    fibres = scratches(size, 5200, 31, (12, 52))
    mottle = grain((size, size), (14, 14), 32)
    tone = 1.0 - 0.020 * fibres + 0.008 * mottle
    save(folder / "paper_color.png", np.array([0.955, 0.935, 0.885]) * tone[..., None])
    save_normal(folder / "paper_normal.png", 5e-6 * fibres + 5e-6 * mottle, PAPER_TILE / size)


def shell(folder, size=1024):
    """Lacquer orange peel with handling marks."""
    peel = grain((size, size), (7, 7), 41)
    wipe = step(grain((size, size), (60, 90), 42), 0.3, 2.2)
    save_normal(folder / "shell_normal.png", 1.7e-6 * peel, SHELL_TILE / size)
    rough = 0.27 + 0.10 * wipe + 0.015 * peel + 0.12 * scratches(size, 40, 43, (30, 260))
    save(folder / "shell_roughness.png", rough)


def cells(size, pitch, seed):
    """Tileable Voronoi crystals: owner index of every pixel, and the crystal count."""
    count = int((size / pitch) ** 2)
    centre = np.random.default_rng(seed).uniform(0, size, (count, 2))
    y, x = np.mgrid[:size, :size] + 0.5
    p = np.c_[y.ravel(), x.ravel()]
    return cKDTree(centre, boxsize=size).query(p, workers=-1)[1].reshape(size, size), count


def ice_cream(folder, size=2048):
    """Creamy ice cream for particle-carried coordinates: shallow relief, glossy crystals and air pits.

    The relief stays low, because dense small bumps read as wool in low light. Crystals and pits are 1 to 3 mm wide,
    which is 3 to 10 pixels in the film view and close to a particle spacing, so borders of carried patches hide.
    """
    pixel = ICE_TILE / size
    rng = np.random.default_rng(58)
    patch = step(grain((size, size), (60, 60), 54), -1.0, 1.0)
    height = np.zeros((size, size), np.float32)
    for seed, width, slope in ((60, 0.0013, 0.04), (61, 0.0024, 0.09), (62, 0.0050, 0.08)):
        sigma = width / pixel / 4.44  # the width is one wavelength at the spectral peak
        height += (0.55 + 0.75 * patch) * grain((size, size), (sigma, sigma), seed) * slope * sigma * pixel
    # A third of the crystals show a flat face with its own tilt and gloss, and catch the lamps one by one.
    # The tilt goes into the normals alone: as height it would leave steps that draw hairlines between crystals.
    owner, count = cells(size, 0.0013 / pixel, 57)
    shown = (rng.uniform(0, 1, count)[owner] < 0.32).astype(np.float32)
    tilt = [gaussian_filter(t[owner] * shown, 1.5, mode="wrap") for t in rng.normal(0, 0.28, (2, count))]
    gloss = rng.choice([0.12, 0.20, 0.30], count, p=[0.30, 0.35, 0.35])[owner]
    rough = 0.35 + 0.10 * patch + 0.03 * grain((size, size), (4, 4), 51)
    rough += (gloss - rough) * gaussian_filter(shown, 1.0, mode="wrap") * 0.8
    pits = np.zeros((size, size), np.float32)
    for seed, width, low in ((85, 0.0015, 1.70), (96, 0.0027, 1.95)):
        sigma = width / pixel / 4.44
        pits = np.maximum(pits, step(-grain((size, size), (sigma, sigma), seed), low, low + 0.7))
    height -= 2.0e-4 * pits
    white = 0.15 + 0.05 * height / height.std() + 0.6 * shown * rng.uniform(0, 1, count)[owner]
    cream, ice, deep = np.array([[0.980, 0.925, 0.810], [0.995, 0.975, 0.925], [0.930, 0.830, 0.670]])
    colour = cream + (ice - cream) * np.clip(white, 0, 1)[..., None]
    colour = colour + (deep - colour) * (0.7 * pits)[..., None]
    save(folder / "ice_color.png", colour)
    save(folder / "ice_roughness.png", np.clip(rough + 0.1 * pits, 0.12, 0.8))
    save_normal(folder / "ice_normal.png", height, pixel, tilt)


def flavours(folder, colours, size=1024):
    """Churned colour for the display tubs, with a syrup ripple or chopped pieces."""
    for k, (name, colour) in enumerate(colours.items()):
        colour = np.array(colour)
        churn = grain((size, size), (14, 60), 60 + k) + 0.6 * grain((size, size), (4, 4), 80 + k)
        image = colour * (1 + 0.10 * churn[..., None]) + 0.022 * np.maximum(churn, 0)[..., None]
        band = np.abs(grain((size, size), (60, 190), 100 + k) + 0.10 * churn)
        chips = step(grain((size, size), (6, 6), 120 + k), 1.9, 2.15)
        ripple = 0.6 * (1 - step(band, 0.05, 0.65))
        mask, tint = (chips, 0.45) if name in ("Pistachio", "Hazelnut", "Chocolate") else (ripple, 0.72)
        image = image + (colour * tint - image) * (0.85 * mask)[..., None]
        save(folder / f"{name.lower()}_color.png", np.clip(image, 0, 1) ** (1 / 2.2))


def labels(folder, names):
    """Flavour cards; the font ships with Pillow."""
    for name in names:
        card = Image.new("RGB", (900, 520), (246, 243, 234))
        draw = ImageDraw.Draw(card)
        draw.rectangle((26, 26, 873, 493), outline=(60, 64, 62), width=5)
        font = ImageFont.load_default(size=min(118, int(1200 / len(name))))
        draw.text((450, 215), name, font=font, fill=(38, 42, 42), anchor="mm")
        draw.text((450, 370), "gelato", font=ImageFont.load_default(size=64), fill=(130, 124, 112), anchor="mm")
        card.save(folder / f"label_{name.lower()}_color.png")


def write_all(folder: Path, colours):
    folder.mkdir(parents=True, exist_ok=True)
    for make in (brushed_steel, frost, board, paper, shell, ice_cream):
        make(folder)
    flavours(folder, colours)
    labels(folder, colours)
