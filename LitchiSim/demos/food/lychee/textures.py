"""Textures of the lychee film: fruit skin, flesh, membrane and torn edge, leaf, linen and old oak."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from litchisim.render.finish import LUMA, encoded, linear, normal_map, save_map

from .skin import (blurred, cube_directions, flesh_colour, flesh_relief, membrane_maps, relief_normals, skin_colour, skin_relief,
                   wave_noise)

VENEER = Path(__file__).resolve().parents[3] / 'data/runtime/sets/home_rooms/textures/oak_veneer_01'


def bake(folder):
    """Bake every map once per folder and return their paths by name."""
    folder = Path(folder).resolve()
    if not (folder / 'complete').exists():
        folder.mkdir(parents=True, exist_ok=True)
        images = fruit_maps(folder) | {'section_color': section_map()} | leaf_maps() | linen_maps()
        images |= table_maps((3240, 4096), (1.62, 2.05), .46, (.74, .68, .63), 83, keep=.66)
        for name, image in images.items():
            save_map(folder / f'{name}.png', encoded(image) if name.endswith('color') else image)
        (folder / 'complete').touch()
    return {path.stem: path for path in (*folder.glob('*.png'), *folder.glob('*.npy'))}


def fruit_maps(folder):
    """Skin of three fruits, flesh and membrane. The mesh carries the coarse relief, the normal map what is finer."""
    directions = cube_directions()
    relief, flesh = skin_relief(directions), flesh_relief(directions)
    coarse, smooth = blurred(relief[0], .00014), blurred(flesh, .00014)
    np.save(folder / 'relief.npy', coarse)
    np.save(folder / 'flesh.npy', smooth)
    images = {f'rind_{i}_color': skin_colour(directions, relief, seed, green)
              for i, (seed, green) in enumerate(((40, .11), (50, .10), (60, -.12)))}
    images['rind_normal'] = relief_normals(relief[0] - coarse, directions)
    images['aril_color'], images['aril_normal'] = flesh_colour(directions), relief_normals(flesh - smooth, directions)
    images['membrane_color'], images['membrane_normal'] = membrane_maps(directions)
    return {name: image[::-1] for name, image in images.items()}


def read(path):
    return np.asarray(Image.open(path).convert('RGB'), np.float32) / 255


def mix(a, b, amount):
    return a + (b - a) * amount


def section_map(h=256, w=2048):
    """The torn edge of the rind, v from the skin (0) to the membrane (1): green under the skin, then white fibres."""
    v, u = np.meshgrid((np.arange(h) + .5) / h, (np.arange(w) + .5) / w, indexing='ij')
    ring = np.stack([np.cos(2 * np.pi * u), np.sin(2 * np.pi * u), .35 * v], -1).reshape(-1, 3)
    wide, fine, fibre = (wave_noise(ring, wavelength, seed).reshape(h, w) for wavelength, seed in ((.5, 1), (.06, 2), (.015, 3)))
    depth = [0, .10, .28, .50, .75, 1.]
    skin = np.array([[.27, .05, .03], [.38, .17, .05], [.46, .44, .13], [.60, .64, .33], [.68, .73, .56], [.72, .76, .65]])
    at = v + .10 * wide + .06 * fine
    colour = np.dstack([np.interp(at, depth, channel) for channel in skin.T]) * (1 + .08 * fine + .12 * fibre)[..., None]
    return np.clip(colour, 0, 1)[::-1]


def leaf_maps(h=512, w=1024):
    """A glossy lychee leaf: pale midrib, curving lateral veins, uneven green."""
    v, u = np.meshgrid(np.linspace(-1, 1, h), np.linspace(0, 1, w), indexing='ij')
    off = np.abs(v)
    midrib = np.exp(-(off / .022) ** 2)
    phase = (u - .17 * off - .05 * off ** 2) * 13 + .18 * np.sin(5 * u + 2 * np.sign(v))
    lateral = np.exp(-((phase - np.round(phase)) / .035) ** 2) * (1 - off) ** .5
    at = np.stack([3 * u, (v + 1) / 2, 0 * u], -1).reshape(-1, 3)
    net, blotch = (wave_noise(at, wavelength, seed).reshape(h, w) for wavelength, seed in ((.045, 5), (.6, 6)))
    green = np.array([.052, .118, .030]) * (1 + .16 * blotch + .05 * net)[..., None]
    colour = mix(green, np.array([.26, .33, .12]), np.clip(.75 * midrib + .22 * lateral, 0, 1)[..., None])
    return {'leaf_color': colour, 'leaf_normal': normal_map(1.2 * midrib + .5 * lateral + .05 * net, strength=3.)}


def linen_maps(size=1024, threads=64):
    """One tile of plain-weave natural linen; slubs make the yarn uneven."""
    rng = np.random.default_rng(8)
    slub_u, slub_v = np.clip(1 + .22 * rng.normal(size=(2, threads)), .6, 1.5)
    v, u = np.meshgrid(*[np.arange(size) / size * threads] * 2, indexing='ij')
    iu, iv, fu, fv = u.astype(int), v.astype(int), u % 1 - .5, v % 1 - .5
    over = (iu + iv) % 2 == 0
    warp = np.clip(1 - (2 * fu / (.92 * slub_u[iu])) ** 2, 0, 1) ** .5 * (.35 + .65 * np.cos(np.pi * fv) * over)
    weft = np.clip(1 - (2 * fv / (.92 * slub_v[iv])) ** 2, 0, 1) ** .5 * (.35 + .65 * np.cos(np.pi * fu) * ~over)
    height = np.maximum(warp, weft)
    tone_u, tone_v = .035 * rng.normal(size=(2, threads))
    shade = .80 + .20 * height + np.where(over, tone_u[iu], tone_v[iv])
    return {'linen_color': linear(np.array([.76, .72, .65]) * shade[..., None]),
            'linen_normal': normal_map(height, strength=4., wrap=True)}


def table_maps(size, metres, tile, tint, seed, *, keep):
    """Old solid wood: fine grain without a visible repeat, a worn finish and the marks of use."""
    h, w = size
    y, x = np.meshgrid((np.arange(h) + .5) / h * metres[0], (np.arange(w) + .5) / w * metres[1], indexing='ij')
    rough_x, rough_y = x[::8, ::8], y[::8, ::8]
    at = np.stack([.30 * rough_x, rough_y, 0 * rough_x], -1).reshape(-1, 3)
    rng = np.random.default_rng(seed)

    def field(wavelength, seed):
        value = wave_noise(at, wavelength, seed).reshape(rough_x.shape)
        return np.asarray(Image.fromarray(value).resize((w, h), Image.BICUBIC))

    # Three offset copies of the veneer, joined along the grain where a slow noise crosses zero.
    first, second = (1 / (1 + np.exp(-9 * field(.21, seed + k))) for k in (20, 21))
    copies = ((first * second, .00, .00), (first * (1 - second), .37, .61), (1 - first, .71, .23))

    def veneer(image):
        step = max(1, round(len(image) * metres[1] / tile / w))
        n = len(image) // step
        image = image[:n * step, :n * step].reshape(n, step, n, step, 3).mean((1, 3))
        # The veneer's grain runs along its columns, the table's along its rows.
        return sum(part[..., None] * image[((x / tile + b) * n).astype(int) % n, ((y / tile + a) * n).astype(int) % n]
                   for part, a, b in copies)

    colour = veneer(linear(read(VENEER / 'oak_veneer_01_diff_2k.jpg')))
    colour = mix((colour @ LUMA)[..., None], colour, keep) * np.array(tint, np.float32)
    colour *= (.80 + .30 * np.clip(.5 + .45 * field(.50, seed + 30) + .22 * field(.12, seed + 31), 0, 1))[..., None]
    scratch = scratches(x, y, metres, rng)
    colour *= 1 - .30 * np.clip(glass_rings(x, y), 0, 1)[..., None]
    colour *= 1 + .22 * np.clip(scratch, 0, 1.2)[..., None]
    normal = veneer(read(VENEER / 'oak_veneer_01_nor_gl_2k.jpg'))
    dy, dx = np.gradient(gaussian_filter(scratch, .7))
    normal = np.dstack([normal[..., 1] + .5 * dx, 1 - normal[..., 0] - .5 * dy, normal[..., 2]])       # turned with the grain
    return {'table_color': colour[::-1], 'table_normal': normal[::-1]}


def scratches(x, y, metres, rng):
    """Scuffs all over a table."""
    h, w = x.shape
    total = np.zeros((h, w), np.float32)
    for _ in range(90):
        cx, cy = rng.uniform(0, metres[1]), rng.uniform(0, metres[0])
        angle, length = rng.normal(0, .9), rng.uniform(.02, .12)
        columns, rows = (np.clip(((c - length) / m * n, (c + length) / m * n), 0, n).astype(int)
                         for c, m, n in ((cx, metres[1], w), (cy, metres[0], h)))
        box = slice(*rows), slice(*columns)
        along = (x[box] - cx) * np.cos(angle) + (y[box] - cy) * np.sin(angle)
        off = (y[box] - cy) * np.cos(angle) - (x[box] - cx) * np.sin(angle) + .04 * along ** 2 / length
        total[box] += np.exp(-(off / .00032) ** 2) * np.clip(1 - (along / (length * .8)) ** 2, 0, 1) * rng.uniform(.2, .8)
    return total


def glass_rings(x, y):
    """Pale rings left by wet glasses."""
    total = 0.
    for cx, cy, r in ((.46, .60, .036), (1.52, .30, .041), (1.46, .345, .041), (.95, .80, .034)):
        part = np.clip(.55 + .45 * np.sin(3 * np.arctan2(y - cy, x - cx) + 9 * cx), 0, 1)
        total = total + np.exp(-((np.hypot(x - cx, y - cy) - r) / .0016) ** 2) * part
    return total
