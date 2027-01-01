"""Procedural maps of the playroom film, drawn from fixed seeds. There are no photo textures."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

from litchisim.render.finish import encoded, normal_map, save_map
from litchisim.render.ovrtx.solids import smoothstep

TABLE_X, TABLE_Y = (-0.50, 0.70), (-0.30, 0.60)     # part of the tabletop that one map covers, metres
TABLE_SHAPE = 3072, 4096
PAINT_SPAN = 0.14                                   # car paint maps: seen from above in the top half, from the side below
TAPE_Y, TAPE_WIDTH = 0.068, 0.014
GO_X, FINISH_X = -0.034, (0.133, 0.149)


def step(a, b, x):
    return smoothstep((x - a) / (b - a))


def over(base, colour, alpha):
    return base + (np.asarray(colour, np.float32) - base) * alpha[..., None]


def noise(shape, cell, rng, octaves=5, gain=0.55):
    """Tileable value noise in [0, 1]; ``cell`` is the coarsest feature in pixels (rows, columns)."""
    total, weight = np.zeros(shape, np.float32), 1.0
    for octave in range(octaves):
        count = [max(2, round(n / c * 2**octave)) for n, c in zip(shape, np.broadcast_to(cell, 2))]
        if min(n / c for n, c in zip(shape, count)) < 1.5:
            break
        grid = np.pad(rng.random(count, np.float32), 3, mode="wrap")
        rows, cols = ((np.arange(n) + 0.5) / n * c + 2.5 for n, c in zip(shape, count))
        wide = map_coordinates(grid, np.meshgrid(np.arange(len(grid)), cols, indexing="ij"), order=3)
        i, t = np.floor(rows).astype(int), (rows % 1)[:, None].astype(np.float32)
        t = t * t * (3 - 2 * t)
        total += weight * (wide[i] * (1 - t) + wide[i + 1] * t)
        weight *= gain
    low, high = np.percentile(total[::7, ::7], (1, 99))
    return np.clip((total - low) / (high - low), 0, 1)


def streaks(shape, sigma, rng):
    """Tileable noise smeared by ``sigma`` pixels (rows, columns), with unit deviation."""
    x = gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma, mode="wrap")
    return x / x.std()


def fingerprints(shape, pitch, rng, count, radius=0.0075):
    """Ridge marks of fingertips, 0..1; ``pitch`` is metres per pixel."""
    marks = np.zeros(shape, np.float32)
    y, x = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32) * pitch
    for _ in range(count):
        cx, cy, turn = rng.uniform(0, shape[1] * pitch), rng.uniform(0, shape[0] * pitch), rng.uniform(0, np.pi)
        u = (x - cx) * np.cos(turn) + (y - cy) * np.sin(turn)
        v = (y - cy) * np.cos(turn) - (x - cx) * np.sin(turn)
        r = np.hypot(u, v * 1.4)
        ridges = 0.5 + 0.5 * np.sin(2 * np.pi * (np.hypot(u, v * 1.2 + 0.0015) + 0.0006 * np.sin(300 * u)) / 0.00055)
        marks = np.maximum(marks, step(radius, radius * 0.55, r) * (0.35 + 0.65 * ridges) * rng.uniform(0.4, 1))
    return marks


class Ink:
    """Marks drawn in metres on a map whose first row is its far edge."""

    def __init__(self, shape, left, top, pitch):
        self.image = Image.new("L", shape[::-1])
        self.draw = ImageDraw.Draw(self.image)
        self.at = lambda p: [((x - left) / pitch, (top - y) / pitch) for x, y in p]
        self.pitch = pitch

    def line(self, points, width):
        self.draw.line(self.at(points), fill=255, width=max(1, round(width / self.pitch)), joint="curve")

    def fill(self, points):
        self.draw.polygon(self.at(points), fill=255)

    def text(self, x, y, text, size, anchor="mm"):
        font = ImageFont.load_default(size / self.pitch)
        self.draw.text(self.at([(x, y)])[0], text, fill=255, font=font, anchor=anchor, stroke_width=round(size / self.pitch / 26))

    def mask(self, soft=0.6):
        return gaussian_filter(np.asarray(self.image, np.float32) / 255, soft)


def wobbly(points, rng, amount, steps=24):
    """A hand-drawn version of a polyline."""
    points = np.asarray(points, float)
    s = np.linspace(0, len(points) - 1, steps * (len(points) - 1) + 1)
    path = np.stack([np.interp(s, np.arange(len(points)), points[:, k]) for k in (0, 1)], 1)
    return path + amount * np.stack([gaussian_filter(rng.standard_normal(len(s)), steps / 5) for _ in (0, 1)], 1) * 3


def beech(shape, pitch, rng, board=0.095):
    """Edge-glued pale boards with the grain along the columns: linear colour, height in metres."""
    h, w = shape
    y = (np.arange(h) * pitch)[:, None]
    wave = noise(shape, (0.10 / pitch, 0.55 / pitch), rng, 3) - 0.5
    index = np.floor(y / board).astype(int)
    boards = index.max() + 1
    centre, spacing, shade = rng.uniform(-0.03, 0.03, boards), rng.uniform(0.0030, 0.0052, boards), rng.normal(0, 1, boards)
    across = y - (index + 0.5) * board - centre[index] + 0.034 * wave
    rings = np.hypot(across, 0.016 + 0.020 * np.roll(wave, h // 3, 0)) / spacing[index]
    phase = rings % 1
    late = phase**2.2 * step(1.0, 0.86, phase)
    fibre = streaks(shape, (0.7, 60), rng)
    flecks = step(1.9, 2.8, streaks(shape, (0.8, 5), rng))
    tone = 0.60 * late + 0.060 * fibre + 0.17 * shade[index] + 0.24 * (noise(shape, 0.22 / pitch, rng, 3) - 0.5)
    colour = np.array([0.47, 0.325, 0.195]) * np.exp(-tone[..., None] * np.array([0.72, 1.0, 1.32]))
    colour = over(colour, (0.27, 0.150, 0.075), 0.50 * flecks)
    seam = np.exp(-((y - np.round(y / board) * board) / 0.00035) ** 2) * (np.round(y / board) > 0)
    colour *= 1 - 0.42 * np.broadcast_to(seam, shape)[..., None]
    return colour.astype(np.float32), (-9e-6 * flecks - 3e-6 * late + 1.6e-6 * fibre - 3.5e-5 * seam).astype(np.float32)


def table(folder):
    """The activity table: lacquered beech with a taped track, a paper ruler and the marks of earlier play."""
    rng = np.random.default_rng(11)
    pitch = (TABLE_X[1] - TABLE_X[0]) / TABLE_SHAPE[1]
    ink = lambda: Ink(TABLE_SHAPE, TABLE_X[0], TABLE_Y[1], pitch)
    x = (TABLE_X[0] + (np.arange(TABLE_SHAPE[1]) + 0.5) * pitch)[None].astype(np.float32)
    y = (TABLE_Y[1] - (np.arange(TABLE_SHAPE[0]) + 0.5) * pitch)[:, None].astype(np.float32)
    colour, height = beech(TABLE_SHAPE, pitch, rng)
    cloud = noise(TABLE_SHAPE, 0.16 / pitch, rng, 6)
    grit = noise(TABLE_SHAPE, 4, rng, 2)
    rough = 0.30 + 0.13 * cloud + 0.05 * grit

    # Tyres have dulled the lacquer where the car runs.
    for side in (-0.033, 0.033):
        lane = np.exp(-((y - side - 0.0016 * np.sin(17 * x)) / 0.0046) ** 4) * step(-0.24, -0.14, x) * step(0.40, 0.27, x)
        lane = lane * step(0.25, 0.85, 0.6 * noise(TABLE_SHAPE, (9, 260), rng, 3) + 0.4 * cloud)
        colour *= 1 - 0.20 * lane[..., None]
        rough += 0.16 * lane

    scratches = ink()
    for _ in range(150):
        start, turn, length = rng.uniform((-0.5, -0.3), (0.7, 0.6)), rng.normal(0, 0.9), rng.gamma(2, 0.016)
        end = start + length * np.array([np.cos(turn), np.sin(turn)])
        scratches.line([start, (start + end) / 2 + rng.normal(0, 0.02 * length, 2), end], pitch)
    worn = scratches.mask(0.5) * step(0.25, 0.6, cloud)
    colour = over(colour, (0.60, 0.45, 0.30), 0.34 * worn)
    rough += 0.22 * worn
    height -= 1.2e-5 * worn

    # A mug ring, a dried glue spot and small dents.
    ring = np.hypot(x + 0.095, y - 0.268)
    stain = np.exp(-((ring - 0.036) / 0.0011) ** 2) * step(0.30, 0.62, cloud + 0.25 * np.sin(np.arctan2(y - 0.268, x + 0.095)))
    colour *= 1 - 0.30 * stain[..., None] * np.array([0.7, 1.0, 1.3])
    rough += 0.12 * stain
    glue = step(0.011, 0.0095, np.hypot(x - 0.505, 1.3 * (y - 0.035)) + 0.005 * (cloud - 0.5))
    rough, height = rough - 0.20 * glue, height + 1.2e-4 * gaussian_filter(glue, 6)
    dents = step(2.9, 3.5, streaks(TABLE_SHAPE, (2.6, 2.6), rng))
    colour, height = colour * (1 - 0.22 * dents[..., None]), height - 6e-5 * dents

    # Crayon and marker: the start line, the word beside it and a chequered finish.
    wax = step(0.30, 0.62, 0.75 * grit + 0.25 * noise(TABLE_SHAPE, 9, rng, 2))
    go = ink()
    go.line(wobbly([(GO_X, -0.056), (GO_X + 0.001, 0.057)], rng, 0.0006), 0.0042)
    go.text(GO_X - 0.052, 0.122, "GO!", 0.046)
    go = go.mask(0.8) * (0.55 + 0.45 * wax)
    colour, rough = over(colour, (0.030, 0.105, 0.33), go), rough + 0.20 * go
    scribble = ink()
    for cx, cy, size in ((-0.29, -0.155, 0.030), (0.47, -0.10, 0.026)):
        a = np.linspace(0, 9 * np.pi, 130)
        scribble.line(np.stack([cx + size * np.sin(a) + 0.003 * a, cy + 0.4 * size * np.cos(1.07 * a)], 1), 0.0024)
    scribble = scribble.mask() * wax
    colour, rough = over(colour, (0.10, 0.30, 0.09), 0.62 * scribble), rough + 0.16 * scribble
    chequer = ink()
    square = (FINISH_X[1] - FINISH_X[0]) / 2
    for i in range(2):
        for k in range(int(2 * 0.058 / square)):
            if (i + k) % 2:
                left, low = FINISH_X[0] + i * square, -0.058 + k * square
                chequer.fill([(left, low), (left + square, low), (left + square, low + square), (left, low + square)])
    chequer = chequer.mask() * (0.80 + 0.20 * wax)
    colour, rough = over(colour, (0.022, 0.022, 0.026), 0.90 * chequer), rough + 0.10 * chequer

    # Paper tape is 0.1 mm thick, so it lives in the maps. It lies outside the wheel tracks.
    tear = 0.0005 * streaks((TABLE_SHAPE[0], 1), (2.5, 0), rng)
    crepe = streaks(TABLE_SHAPE, (5, 0.9), rng)
    for side, left, right in ((-TAPE_Y, -0.245, 0.402), (TAPE_Y, -0.232, 0.415)):
        inside = step(TAPE_WIDTH / 2, TAPE_WIDTH / 2 - 2 * pitch, abs(y - side - 0.0009 * np.sin(5 * x) - 0.004 * np.sign(side) * x))
        inside = inside * step(left, left + 0.0008, x + tear) * step(right, right - 0.0008, x + tear)
        stripe = step(0.46, 0.50, abs(((x + side + 0.9 * y) / 0.030) % 1 - 0.5) * 2)
        paper = np.array([0.72, 0.70, 0.64]) + (np.array([0.020, 0.215, 0.285]) - np.array([0.72, 0.70, 0.64])) * stripe[..., None]
        folds = step(1.9, 2.6, streaks(TABLE_SHAPE, (14, 1.6), rng))
        paper = paper * (1 + 0.030 * crepe - 0.16 * (cloud - 0.5) - 0.16 * folds)[..., None]
        colour = colour + (paper - colour) * (0.94 * inside)[..., None]
        rough = rough + (0.60 - rough) * inside
        height = height * (1 - inside) + inside * (1.0e-4 + 4e-6 * crepe + 7e-5 * folds)

    # A paper ruler in true centimetres shows how far the car is wound back and how far it runs.
    low, high, left, right = -0.121, -0.093, -0.262, 0.408
    inside = step(low, low + 2 * pitch, y) * step(high, high - 2 * pitch, y) * step(left, left + 0.0006, x + tear) * step(right, right - 0.0006, x)
    marks, tens = ink(), ink()
    for mm in range(-250, 401, 5):
        long = 0.0095 if mm % 50 == 0 else 0.0065 if mm % 10 == 0 else 0.0038
        marks.line([(mm / 1000, high), (mm / 1000, high - long)], 0.0009 if mm % 10 == 0 else 0.0005)
        if mm % 50 == 0 and mm < 400:
            (tens if mm % 100 == 0 else marks).text(mm / 1000, low + 0.0085, str(mm // 10 + 25), 0.0125)
    paper = np.broadcast_to(np.array([0.74, 0.70, 0.60], np.float32), colour.shape) * (1 - 0.10 * cloud - 0.03 * grit)[..., None]
    paper = over(over(paper, (0.030, 0.030, 0.035), 0.92 * marks.mask()), (0.50, 0.035, 0.025), 0.92 * tens.mask())
    colour = colour + (paper - colour) * inside[..., None]
    rough = rough + (0.52 - rough) * inside
    height = height * (1 - inside) + 1.3e-4 * inside
    return dict(diffuse_reflection_color_image=save_map(folder / "table_color.png", encoded(colour)),
                specular_reflection_roughness_image=save_map(folder / "table_roughness.png", rough),
                geometry_normal_image=save_map(folder / "table_normal.png", normal_map(height, pitch)))


def paint(folder, name, seed, base, size, roundel=None):
    """Gloss toy paint on an ellipsoid of half axes ``size``: stripes, a door number, a mould line, chips and prints."""
    rng, n = np.random.default_rng(seed), 2048
    pitch = PAINT_SPAN / n
    ink = lambda: Ink((n, n), -PAINT_SPAN / 2, PAINT_SPAN / 2, pitch)
    x = (-PAINT_SPAN / 2 + (np.arange(n) + 0.5) * pitch)[None]
    v = (PAINT_SPAN / 2 - (np.arange(n) + 0.5) * pitch)[:, None]
    above, y, z = v > 0, v - PAINT_SPAN / 4, v + PAINT_SPAN / 4
    colour = np.broadcast_to(np.asarray(base, np.float32), (n, n, 3)) * (0.97 + 0.06 * noise((n, n), 500, rng, 3))[..., None]
    white = above * step(0.0022, 0.0020, abs(abs(y) - 0.0052)) * np.ones_like(x)
    if roundel:
        cx, cz, radius = roundel
        white = np.maximum(white, ~above * step(radius, radius - 0.0002, np.hypot(x - cx, z - cz)))
        number = ink()
        number.text(cx, cz - PAINT_SPAN / 4, "7", 1.55 * radius)
    speck = noise((n, n), 34, rng, 5, 0.65)
    white = white * (0.93 + 0.07 * step(0.10, 0.22, speck))
    colour = over(colour, (0.78, 0.74, 0.64), white)
    if roundel:
        colour = over(colour, (0.020, 0.020, 0.024), number.mask())
    # Paint chips sit on the widest line of the shell and near its nose and tail, where toys get knocked.
    rim = np.where(above, (x / size[0]) ** 2 + (y / size[1]) ** 2, 1 - (z / size[2]) ** 2 * 2.5)
    chip = step(0.955, 0.975, speck + 0.08 * step(0.80, 1.0, rim) - 0.06)
    colour = over(colour, (0.42, 0.40, 0.37), chip)
    seam = ~above * np.exp(-((z + 0.0006) / 0.00016) ** 2) * np.ones_like(x)
    prints = fingerprints((n, n), pitch, rng, 16)
    hair = np.maximum(0, streaks((n, n), (0.6, 40), rng) - 2.1)
    coat = 0.045 + 0.05 * noise((n, n), 260, rng, 4) + 0.13 * prints + 0.05 * np.clip(hair, 0, 2) + 0.4 * chip
    height = 1.4e-6 * noise((n, n), 26, rng, 2) - 5e-5 * chip + 6e-5 * seam
    return dict(diffuse_reflection_color_image=save_map(folder / f"{name}_color.png", encoded(colour)),
                coat_roughness_image=save_map(folder / f"{name}_coat_roughness.png", coat),
                coat_normal_image=save_map(folder / f"{name}_normal.png", normal_map(height, pitch)))


def tread(folder, length, width):
    """The running surface of a tyre: siped blocks, dusty on top."""
    rng, shape = np.random.default_rng(31), (256, 2048)
    x = ((np.arange(shape[1]) + 0.5) / shape[1])[None]
    y = ((np.arange(shape[0]) + 0.5) / shape[0] - 0.5)[:, None] * width
    row = (x * 22 + np.where(y > 0, 0.5, 0) + 55 * abs(y)) % 1
    groove = np.maximum(step(0.19, 0.15, np.minimum(row, 1 - row)),
                        step(0.0008, 0.0005, abs(y)) * np.ones_like(x))
    dust = noise(shape, (60, 60), rng, 5)
    colour = over(np.full((*shape, 3), 0.010, np.float32), (0.150, 0.138, 0.122), (1 - groove) * (0.18 + 0.42 * dust))
    height = -8e-4 * gaussian_filter(groove, 2, mode="wrap") + 2e-5 * noise(shape, 5, rng, 2)
    return dict(diffuse_reflection_color_image=save_map(folder / "tread_color.png", encoded(colour)),
                specular_reflection_roughness_image=save_map(folder / "tread_roughness.png", 0.70 + 0.20 * dust),
                geometry_normal_image=save_map(folder / "tread_normal.png", normal_map(height, length / shape[1])))


def sidewall(folder, radius):
    """The flat face of a tyre: a bead, fine ribs, raised letters and a scuffed shoulder."""
    rng, n = np.random.default_rng(32), 1024
    pitch = 2 * radius / n
    y, x = (np.mgrid[0:n, 0:n] + 0.5) * pitch - radius
    r, a = np.hypot(x, y), np.arctan2(y, x)
    ribs = 0.5 + 0.5 * np.cos(2 * np.pi * r / 0.00085)
    ribs = ribs * (step(0.0160, 0.0162, r) + step(0.0130, 0.0128, r))
    strip = Image.new("L", (2400, 100))
    font = ImageFont.load_default(92)
    for k, word in enumerate(("PULL BACK", "RACER 7", "PULL BACK", "RACER 7")):
        ImageDraw.Draw(strip).text((600 * k + 300, 50), word, fill=255, font=font, anchor="mm")
    letters = map_coordinates(np.asarray(strip, np.float32) / 255, ((0.0157 - r) / 0.0024 * 100, (a / (2 * np.pi) % 1) * 2400), order=1)
    raised = np.maximum(0.45 * ribs, gaussian_filter(letters, 1))
    dust = noise((n, n), 120, rng, 5)
    shoulder = step(0.0172, 0.0188, r)
    colour = over(np.full((n, n, 3), 0.020, np.float32), (0.165, 0.152, 0.135),
                  0.10 * dust + raised * (0.16 + 0.40 * dust) + 0.30 * shoulder * dust)
    height = 2.0e-4 * raised + 1.2e-5 * noise((n, n), 5, rng, 2)
    return dict(diffuse_reflection_color_image=save_map(folder / "sidewall_color.png", encoded(colour)),
                specular_reflection_roughness_image=save_map(folder / "sidewall_roughness.png", 0.58 + 0.26 * dust),
                geometry_normal_image=save_map(folder / "sidewall_normal.png", normal_map(height, pitch)))


def hub(folder, radius):
    """A dished wheel cover: bright rim, dark well, centre cap and one painted dot that shows the rotation."""
    rng, n = np.random.default_rng(33), 512
    y, x = (np.mgrid[0:n, 0:n] + 0.5) * 2 * radius / n - radius
    r = np.hypot(x, y)
    bright = np.maximum(step(0.0086, 0.0090, r), step(0.0030, 0.0027, r))
    colour = over(np.full((n, n, 3), 0.030, np.float32), (0.74, 0.73, 0.71), bright)
    colour = over(colour, (0.62, 0.065, 0.025), step(0.0012, 0.0010, r))
    height = 2.5e-4 * gaussian_filter(bright, 5)
    grime = noise((n, n), 90, rng, 5)
    return dict(diffuse_reflection_color_image=save_map(folder / "hub_color.png", encoded(colour)),
                specular_reflection_roughness_image=save_map(folder / "hub_roughness.png", 0.20 + 0.22 * grime),
                geometry_normal_image=save_map(folder / "hub_normal.png", normal_map(height, 2 * radius / n)))


def shell(folder, name, seed, grain, prints):
    """Roughness and grain of a moulded or blasted part, 80 mm a tile."""
    rng, n = np.random.default_rng(seed), 1024
    pitch = 0.08 / n
    smudge = noise((n, n), 330, rng, 6)
    rough = 0.36 + 0.16 * smudge + 0.10 * fingerprints((n, n), pitch, rng, prints, 0.008)
    return dict(specular_reflection_roughness_image=save_map(folder / f"{name}_roughness.png", rough),
                geometry_normal_image=save_map(folder / f"{name}_normal.png",
                                               normal_map(grain * noise((n, n), 5, rng, 2), pitch, wrap=True)))


def wood(folder, name, seed, tint):
    """Plain beech for furniture and blocks, 0.4 m a tile, grain along the first texture axis."""
    rng, n = np.random.default_rng(seed), 1024
    colour, height = beech((n, n), 0.4 / n, rng, board=0.4)
    return dict(diffuse_reflection_color_image=save_map(folder / f"{name}_color.png", encoded(colour * np.asarray(tint, np.float32))),
                specular_reflection_roughness_image=save_map(folder / f"{name}_roughness.png", 0.42 + 0.16 * noise((n, n), 200, rng, 5)),
                geometry_normal_image=save_map(folder / f"{name}_normal.png", normal_map(height, 0.4 / n)))


def wall(folder, name, seed, colour, groove=None):
    """Roller-painted wall, 0.6 m a tile; ``groove`` spaces vertical board joints."""
    rng, n = np.random.default_rng(seed), 1536
    pitch = 0.6 / n
    height = 7e-5 * noise((n, n), 9, rng, 3)
    tone = 0.93 + 0.10 * noise((n, n), 500, rng, 4)
    if groove:
        x = ((np.arange(n) + 0.5) * pitch)[None]
        joint = step(0.0020, 0.0008, abs((x + groove / 2) % groove - groove / 2)) * np.ones((n, 1))
        height, tone = height * 0.5 - 1.1e-3 * gaussian_filter(joint, 1.5, mode="wrap"), tone * (1 - 0.45 * joint)
    knocks = step(0.80, 0.90, noise((n, n), 70, rng, 5, 0.7)) * step(0.62, 0.8, noise((n, n), 420, rng, 2))
    tone = tone * (1 - 0.13 * knocks)
    return dict(diffuse_reflection_color_image=save_map(folder / f"{name}_color.png", encoded(np.asarray(colour) * tone[..., None])),
                specular_reflection_roughness_image=save_map(folder / f"{name}_roughness.png", 0.50 + 0.18 * noise((n, n), 300, rng, 4)),
                geometry_normal_image=save_map(folder / f"{name}_normal.png", normal_map(height, pitch, wrap=True)))


def letters(folder):
    """A 4 x 4 atlas of printed block faces."""
    rng, n = np.random.default_rng(51), 2048
    colour, height = beech((n, n), 0.14 / n, rng, board=0.14)
    grain = noise((n, n), 7, rng, 3)
    red, blue, green = (0.50, 0.030, 0.022), (0.022, 0.085, 0.36), (0.030, 0.23, 0.070)
    for k, char in enumerate("ABC7RDOGPL3SEKTN"):
        cell = np.s_[k // 4 * 512:(k // 4 + 1) * 512, k % 4 * 512:(k % 4 + 1) * 512]
        face = Ink((512, 512), 0, 512, 1)
        face.text(256, 256, char, 330)
        face.line([(46, 46), (466, 46), (466, 466), (46, 466), (46, 41)], 11)
        colour[cell] = over(colour[cell], (red, blue, green)[k % 3], face.mask(1) * (0.70 + 0.30 * step(0.15, 0.40, grain[cell])))
    return dict(diffuse_reflection_color_image=save_map(folder / "letters_color.png", encoded(colour)),
                geometry_normal_image=save_map(folder / "letters_normal.png", normal_map(height, 0.14 / n)))


def drawings(folder):
    """Two crayon drawings side by side: a house under the sun, and the car on its road."""
    rng, h, w = np.random.default_rng(52), 1024, 2944
    tooth = noise((h, w), 6, rng, 3)
    page = np.broadcast_to(np.array([0.80, 0.78, 0.72], np.float32), (h, w, 3)) * (0.96 + 0.05 * noise((h, w), 400, rng, 4))[..., None]

    def crayon(paths, colour, width, wobble=5):
        nonlocal page
        ink = Ink((h, w), 0, h, 1)
        for path in paths:
            ink.line(wobbly(path, rng, wobble), width)
        page = over(page, colour, ink.mask(1.4) * (0.25 + 0.75 * step(0.22, 0.55, tooth)) * 0.92)

    def hatch(left, low, right, high, gap, lean=30):
        xs = np.arange(left, right, gap)
        return [[p for x in xs for p in ((x, low), (min(x + lean, right), high))]]

    ring = lambda cx, cy, r: [[(cx + r * np.cos(a), cy + r * np.sin(a)) for a in np.linspace(0, 6.6, 20)]]
    red, blue, green, yellow, brown = (0.55, 0.05, 0.03), (0.04, 0.16, 0.50), (0.05, 0.28, 0.07), (0.80, 0.50, 0.03), (0.17, 0.075, 0.03)
    crayon(hatch(60, 60, 1410, 190, 26), green, 20)
    crayon(hatch(470, 215, 910, 560, 30), red, 19)
    crayon([[(455, 205), (455, 570), (690, 800), (925, 570), (925, 205), (455, 205)]], brown, 22)
    crayon(hatch(640, 215, 740, 400, 18, 6), blue, 17)
    crayon(ring(1190, 800, 92) + [[(1190 + 120 * np.cos(a), 800 + 120 * np.sin(a)), (1190 + 185 * np.cos(a), 800 + 185 * np.sin(a))]
                                 for a in np.linspace(0, 5.7, 11)], yellow, 22)
    crayon(ring(1190, 800, 45), yellow, 40)
    crayon([[(220, 190), (225, 480)]], brown, 34)
    crayon(ring(222, 590, 110) + ring(222, 590, 62), green, 44, 9)
    x0 = 1472
    crayon(hatch(x0 + 60, 120, x0 + 1420, 250, 30), (0.10, 0.10, 0.11), 22)
    crayon(hatch(x0 + 380, 390, x0 + 1100, 540, 28), red, 24)
    crayon([[(x0 + 520, 550), (x0 + 600, 700), (x0 + 850, 700), (x0 + 960, 550)]], yellow, 34)
    crayon(ring(x0 + 530, 350, 72) + ring(x0 + 950, 350, 72) + ring(x0 + 530, 350, 34) + ring(x0 + 950, 350, 34), (0.03, 0.03, 0.03), 30)
    crayon([[(x0 + 90, y), (x0 + 310, y + 6)] for y in (420, 490, 560)], blue, 20)
    crayon([[(x0 + 200, 850), (x0 + 330, 900), (x0 + 450, 850), (x0 + 590, 905), (x0 + 700, 855)]], blue, 26)
    return dict(diffuse_reflection_color_image=save_map(folder / "drawings_color.png", encoded(page)))


def room_light(folder):
    """A soft surround for the dome light: pale ceiling, mid walls, dark floor."""
    up = np.linspace(1, -1, 128)[:, None]
    level = 0.30 + 0.45 * step(0.15, 0.75, up) - 0.22 * step(0.05, -0.5, up)
    return save_map(folder / "surround.png", encoded(level[..., None] * np.ones((1, 256, 1)) * np.array([1.0, 0.97, 0.92])))
