"""Generate local, metric maps for the filing desk and punched stock."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _noise(rng, shape, rows, columns):
    # Wrap the border so repeated boards and plaster continue across a tile edge.
    field = np.pad(rng.standard_normal((rows, columns), dtype=np.float32), 2, mode="wrap")
    return np.asarray(Image.fromarray(field).resize(
        shape[::-1], Image.Resampling.BICUBIC, box=(2, 2, columns + 2, rows + 2)))


def _normal_map(height):
    dy, dx = np.gradient(height)
    normal = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    return 127.5 + normal * 127.5


def _maps(directory, name, albedo, roughness, height):
    maps = {}
    for channel, values in (
        ("diffuse_reflection_color", albedo),
        ("specular_reflection_roughness", roughness * 255),
        ("geometry_normal", _normal_map(height)),
    ):
        path = Path("textures") / f"{name}_{channel}.png"
        Image.fromarray(values.clip(0, 255).astype("uint8")).save(directory / path, compress_level=2)
        maps[channel + "_image"] = path
    return maps


def _walnut(rng, directory):
    shape = 2048, 4096
    y = np.arange(shape[0], dtype=np.float32)[:, None]
    drift = _noise(rng, shape, 7, 4)
    root = y + drift * 13 + 3 * _noise(rng, shape, 16, 10)
    rings = np.sin(root * (2 * np.pi * 60 / shape[0]) + 2.3 * _noise(rng, shape, 70, 4))
    rays = _noise(rng, shape, 900, 27)
    flecks = _noise(rng, shape, 1700, 320)
    pores = np.maximum(0, flecks - 1.1)
    grain = 5 * _noise(rng, shape, 32, 4) + 6 * rays + 4.5 * rings - 12 * pores
    grain += 2.4 * flecks - 6 * np.maximum(rings, 0.0) ** 6
    color = np.array((132, 100, 76), np.float32) + grain[..., None] * np.array((1.0, 0.89, 0.73), np.float32)
    rough = 0.525 + 0.022 * rays + 0.033 * pores + 0.016 * drift
    return _maps(directory, "walnut", color, rough, 0.074 * rays - 0.08 * pores + 0.016 * flecks)


def _stock(rng, directory):
    # A single 280 × 216 mm layout spans the hinged leaf and all three discs.
    shape = 3024, 3920
    pulp = 0.5 * _noise(rng, shape, 1050, 560) + rng.standard_normal(shape, dtype=np.float32)
    tooth = _noise(rng, shape, 210, 230)
    tone = 3.0 * pulp + 1.7 * tooth + 1.3 * _noise(rng, shape, 28, 32)
    color = np.array((238, 234, 222), np.float32) + tone[..., None]
    print_layer = Image.new("L", shape[::-1])
    pen = ImageDraw.Draw(print_layer)
    for mm in range(33, 208, 8):
        pen.line((126, mm * 14, 3794, mm * 14), 255, width=4)
    color -= (np.asarray(print_layer)[..., None] / np.float32(255)) * np.array((72, 43, 17), np.float32)
    color[390:395, 126:-126] -= np.array((6, 76, 91), np.float32)
    return _maps(directory, "paper", color, 0.81 + 0.022 * tooth, 0.106 * pulp)


def _lacquer(rng, directory):
    shape = 1024, 3072
    y, x = np.ogrid[-44:44:1024j, -143:143:3072j]
    # Orange peel 1.6 mm across stays resolved in the film. Finer relief
    # aliases in the window reflection and denoises into creases.
    peel = _noise(rng, shape, 55, 179)
    grain = _noise(rng, shape, 147, 477)
    edge = np.maximum(np.abs(x) - 137, np.abs(y) - 38).astype(np.float32)
    wear = np.clip((edge - 3) * 0.15 + 0.22 * grain, 0, 1)
    color = np.array((26, 93, 109), np.float32) + (1.6 * grain + 33 * wear)[..., None]
    rough = 0.36 + 0.008 * grain + 0.012 * _noise(rng, shape, 12, 36)
    # Handling leaves soft oval smudges where a palm meets the bar.
    for cx, cy, angle in ((44, 32, -0.36), (61, 28, 0.13), (-89, 23, -0.54)):
        u, v = x - cx, y - cy
        rough += 0.055 * np.exp(-0.026 * ((u - angle * v) ** 2 + (0.68 * v) ** 2))
    return _maps(directory, "enamel", color, rough, 0.12 * peel)


def _deck(rng, directory):
    shape = 512, 2304
    brush = _noise(rng, shape, 460, 12)
    grain = rng.standard_normal(shape, dtype=np.float32)
    color = np.array((97, 108, 112), np.float32) + (3.2 * brush + grain)[..., None]
    # Factory edge graduations are visible as the sheet leaves the die.
    for i in range(-29, 30):
        x = round(shape[1] * (0.5 + i * 0.005 / 0.298))
        h = 30 if i % 5 == 0 else 15
        color[-12-h:-12, x-1:x+2] = (172, 175, 171)
    return _maps(directory, "deck", color, 0.395 + brush * 0.02, 0.034 * brush)


def _cover(rng, directory):
    shape = 1536, 1200
    grain = _noise(rng, shape, 740, 670)
    fibre = rng.standard_normal(shape, dtype=np.float32)
    color = np.array((147, 71, 43), np.float32) + (grain * 5 + fibre * 2)[..., None]
    rough = 0.61 + grain * 0.042
    height = 0.09 * grain + 0.04 * fibre
    color[:, :76] *= 0.8
    color[:, 79:83] *= 0.6
    color[:, 1041:1093] = (47, 45, 39)
    rough[:, 1041:1093] = 0.75
    height[:, 1041:1093] += 0.45
    for pos in (35, 1159):
        color[36:-36:14, pos:pos+3] = (219, 168, 112)
        color[37:-36:14, pos:pos+3] = (219, 168, 112)
    return _maps(directory, "cover", color, rough, height)


def generate(directory):
    (directory / "textures").mkdir()
    tooth = _noise(np.random.default_rng(312), (1024, 1024), 600, 600)
    stipple = Path("textures/stipple.png")
    Image.fromarray(_normal_map(tooth * 0.125).astype("uint8")).save(directory / stipple)
    rng = np.random.default_rng(531)
    return {
        "stipple": stipple,
        "desk": _walnut(rng, directory),
        "paper": _stock(rng, directory),
        "paint": _lacquer(rng, directory),
        "deck": _deck(rng, directory),
        "cover": _cover(rng, directory),
    }
