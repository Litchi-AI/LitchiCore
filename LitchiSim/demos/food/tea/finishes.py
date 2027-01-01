"""Deterministic print, fibre, ceramic and leaf maps in material coordinates."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def save(path, data):
    Image.fromarray(np.clip(data, 0, 255).astype(np.uint8)).save(path, compress_level=2)
    return path


def noise(rng, shape, grain):
    h, w = shape
    gh, gw = np.broadcast_to(grain, 2)
    field = rng.standard_normal((max(2, h // gh), max(2, w // gw)), dtype=np.float32)
    if field.shape == shape:
        return field
    return np.asarray(Image.fromarray(field).resize((w, h), Image.Resampling.BICUBIC))


def relief(path, height):
    dy, dx = np.gradient(height)
    v = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    return save(path, 127.5 + v * (127.5 / np.linalg.norm(v, axis=-1, keepdims=True)))


def cotton(folder):
    """A 770 mm circumference, alternating over-under yarn and two selvedge picks."""
    rng = np.random.default_rng(52)
    shape = (2048, 4096)
    y = np.arange(shape[0], dtype=np.float32)[:, None]
    x = np.arange(shape[1], dtype=np.float32)[None, :]
    u = x * (912 / shape[1]) + noise(rng, shape, (90, 17)) * .082
    v = y * (450 / shape[0]) + noise(rng, shape, (16, 105)) * .084
    warp = np.cos(2 * np.pi * u)
    weft = np.cos(2 * np.pi * v)
    cross = np.cos(np.pi * u) * np.cos(np.pi * v)
    yarn = (warp + weft) * .48 + (warp - weft) * cross * .42
    lint = noise(rng, shape, 1)
    slub = noise(rng, shape, (85, 2)) + noise(rng, shape, (2, 126))
    tone = 17 * yarn + 5 * lint + 5 * slub + 3 * noise(rng, shape, 78)
    d = y - shape[0] * .42 + .35 * weft
    border = ((d >= 16) & (d < 22)) | ((d >= 31) & (d < 44))
    gold = ((d >= 7) & (d < 11)) | ((d >= 25) & (d < 28))
    stitch = np.exp(-((d - 51) / 2.2)**2) * np.clip(3 * (np.cos(x * np.pi / 10) + .55), 0, 1)
    rgb = np.broadcast_to(np.array([213, 199, 174], np.float32), shape + (3,)).copy()
    rgb[border] = [38, 79, 75]
    rgb[gold] = [150, 102, 54]
    rgb += (tone - 57 * stitch)[..., None]
    height = .32 * yarn + .064 * lint + .075 * slub + .56 * stitch
    return save(folder / "muslin.png", rgb), relief(folder / "yarn.png", height)


def packet(folder):
    """Printed kraft with dry, broken ink and a broad paper seam at its base."""
    shape = (1024, 2048)
    rng = np.random.default_rng(146)
    paper = noise(rng, shape, 1)
    fibre = noise(rng, shape, (2, 8))
    tone = 10 * paper + 5 * fibre + 4 * noise(rng, shape, 45) + 2 * noise(rng, shape, 8)
    base = tone[..., None] + np.array([180, 135, 89], np.float32)
    print_map = Image.new("L", shape[::-1])
    draw = ImageDraw.Draw(print_map)
    for y, h in [(828, 5), (842, 37), (888, 3), (904, 3), (131, 4), (141, 3)]:
        draw.rectangle((0, y, 2048, y+h), fill=228)
    for x in range(256, 2048, 1024):
        # A woodblock-style sprig, following the paper as the bag turns.
        draw.arc((x-218, 275, x+24, 741), -38, 49, fill=220, width=5)
        for i, (cx, cy, angle, length) in enumerate([
                (-2, 599, -2.67, 142), (17, 551, -.93, 148), (14, 505, -2.31, 163),
                (19, 465, -.69, 103), (14, 430, -1.89, 105)]):
            a = np.linspace(0, 1, 80)
            w = length * .19 * np.sin(np.pi * a) ** .88
            drift = np.sin(1.45 * np.pi * a) * length * .053
            def points(off):
                return list(zip(x + cx + length*a*np.cos(angle) - off*np.sin(angle),
                                cy + length*a*np.sin(angle) + off*np.cos(angle)))
            draw.polygon(points(drift+w) + points(drift-w)[::-1], fill=216-9*i)
            draw.line(points(drift)[:63], fill=35, width=3)
    alpha = np.asarray(print_map)[..., None] / np.float32(255)
    base += alpha * (np.array([14, 47, 41], np.float32) - base + tone[..., None])
    return save(folder / "paper.png", base), relief(folder / "paper_grain.png", .088*paper+.08*fibre)


def glaze(folder):
    """Thrown green glaze, oxide freckles, a dark rolled edge and handling marks."""
    shape = (2048, 2048)
    rng = np.random.default_rng(981)
    y, x = np.ogrid[:2048, :2048]
    x = (x.astype(np.float32)-1024)*.125
    y = (y.astype(np.float32)-1024)*.125
    radius = np.hypot(x, y)
    dust = noise(rng, shape, 1)
    orange_peel = noise(rng, shape, 5)
    cloud = noise(rng, shape, 45)
    speck = np.clip(noise(rng, shape, 2) - 2.65, 0, 1)
    groove = np.sin(2*np.pi*radius / 2.9 + .27*cloud)
    tone = 2.7*cloud + 2.2*orange_peel + 1.8*dust + 1.3*groove - 89*speck
    color = tone[..., None] + np.array([46, 93, 87], np.float32)
    color[radius > 119.6] *= [.51, .54, .56]
    color[(radius > 114.1) & (radius < 114.95)] = [163, 125, 69]
    rubbing = np.hypot((x-21)*1.29, y+4 + .006*(x-20)**2)
    smudge = np.maximum(0, 1 - rubbing/21) * (.52+.48*np.cos(12.2*rubbing + .6*orange_peel))
    rough = 38 + 4*cloud + 3*dust + 3*orange_peel + 31*smudge + 15*speck
    height = .115*orange_peel + .035*dust + .051*groove + .24*speck
    return (save(folder / "celadon.png", color), save(folder / "polish.png", rough),
            relief(folder / "enamel.png", height))


def oolong(folder, index, tint):
    """Short dry veins on the source leaf's undeformed chart."""
    shape = (256, 256)
    rng = np.random.default_rng(371+index)
    y, x = np.mgrid[-1:1:256j, -1:1:256j].astype(np.float32)
    u, v = x + y * .52, y - x * .52
    rib = v + .17 * np.sin(4*u + index)
    vein = np.exp(-((rib+.16)/.029)**2) + .58 * np.maximum(np.cos(u*38 + abs(rib)*52), 0)**7
    fold = noise(rng, shape, (8, 26))
    grain = noise(rng, shape, 2)
    tone = 16*fold + 33*vein + 7*grain + 10*noise(rng, shape, 45)
    albedo = save(folder / f"oolong{index}.png", tone[..., None] + np.asarray(tint, np.float32))
    normal = relief(folder / f"ribs{index}.png", 1.5*fold + vein + .23*grain)
    return albedo, normal


def wood(folder, source):
    """Extend the tea pack's timber with long pores, joints and old cup rings."""
    rng = np.random.default_rng(124)
    n = 2048
    shape = (n, n)
    seed = Image.open(source).convert("RGB").resize(shape, Image.Resampling.LANCZOS)
    x = np.arange(n, dtype=np.float32)[None, :]
    y = np.arange(n, dtype=np.float32)[:, None]
    grain = noise(rng, shape, (2, 115)) * 3.7 + noise(rng, shape, (1, 22)) * 4.5
    scratch = Image.new("L", shape)
    pen = ImageDraw.Draw(scratch)
    for i in range(430):
        a, b = rng.uniform(0, n, 2)
        pen.line((a, b, a+rng.normal(0, 54), b+rng.normal(0, 28)), int(rng.uniform(7, 36)))
    line = np.asarray(scratch, np.float32)
    wet = np.zeros(shape, np.float32)
    for a, b, r in [(.72, .35, .037), (.68, .382, .034), (.218, .77, .05)]:
        d = np.hypot(x - a*n, y - b*n)
        wet += np.exp(-((d-r*n)/3.2)**2)*np.clip(.51+noise(rng, shape, 28)*.43, 0, 1)
    gap = np.minimum(y % 256, 256 - y % 256)
    joint = np.exp(-(gap/1.5)**2)
    tone = grain + line - 36*wet - 39*joint + rng.normal(size=8).astype(np.float32)[(y//256).astype(int)]*6
    color = np.asarray(seed, np.float32)*[.691, .589, .497] + tone[..., None]
    return (save(folder / "counter.png", color), save(folder / "oil.png", 106+grain+line+52*wet+49*joint),
            relief(folder / "pores.png", grain*.013 + line*.008 - joint*.48))


def porcelain(folder):
    rng = np.random.default_rng(251)
    shape = (1024, 2048)
    mottling = noise(rng, shape, 12)*4 + noise(rng, shape, 2)*2
    freckle = np.maximum(noise(rng, shape, 4) - 2.29, 0)
    color = np.array([214, 204, 181]) + (mottling - 100*freckle)[..., None]
    color[:23] *= [.21, .312, .305]
    color[45:52] *= [.36, .42, .41]
    color[944:] *= [.67, .55, .45]
    return save(folder / "porcelain.png", color)


def hardware(folder):
    """Satin rolling marks on the hob and a finer moulded paint finish on the arms."""
    rng = np.random.default_rng(204)
    shape = (1024, 1024)
    lines = noise(rng, shape, (1, 130))
    brush = 64 + lines*7 + noise(rng, shape, 47)*5 + noise(rng, shape, 5)*2
    paint = 78 + noise(rng, shape, 12)*4 + noise(rng, shape, 2)*6
    return (save(folder / "brushed.png", brush), relief(folder / "rolled.png", lines*.018),
            save(folder / "paint.png", paint))
