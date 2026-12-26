"""Relief and colour of a lychee's skin, flesh and membrane as functions of the direction from the fruit's centre.

Fruit frame: z towards the crown, the stalk at -z, the suture in the plane x = 0. Lengths are in metres on a fruit of
``RADIUS``. Textures live on a cube around the fruit, whose six faces share one image, so no pole is ever in view.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from litchisim.render.ovrtx.solids import smoothstep, unit

RADIUS = .017
TILE = 1280                 # texels along one cube face: about 22 um
MARGIN = .06                # each face is painted this much beyond its edges, for the triangles that cross them


def wave_noise(points, wavelength, seed, channels=1, waves=40):
    """Smooth deterministic noise with unit variance at ``points``."""
    rng = np.random.default_rng(seed)
    direction = unit(rng.normal(size=(waves, 3))) * (2 * np.pi / wavelength) * rng.uniform(.4, 1.7, (waves, 1))
    phase = rng.uniform(0, 2 * np.pi, (channels, waves)).astype(np.float32)
    result = np.empty((len(points), channels), np.float32)

    def fill(start):
        angle = (points[start:start + 65536] @ direction.T).astype(np.float32)
        for k in range(channels):
            result[start:start + 65536, k] = np.cos(angle + phase[k]).sum(-1)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(fill, range(0, len(points), 65536)))
    return np.sqrt(2 / waves) * result


def _axes(face):
    """Outward axis and the two texture axes of a cube face."""
    axis, sign = face // 2, 1 - 2 * (face % 2)
    frame = np.eye(3)
    return sign * frame[axis], sign * frame[(axis + 1) % 3], frame[(axis + 2) % 3]


def cube_directions():
    """Direction of every texel, (2 * TILE, 3 * TILE, 3); rows run with the second texture coordinate."""
    angle = np.pi / 4 * (1 + MARGIN) * (2 * (np.arange(TILE) + .5) / TILE - 1)
    tiles = []
    for face in range(6):
        out, right, up = _axes(face)
        tiles.append(unit(out + np.tan(angle)[None, :, None] * right + np.tan(angle)[:, None, None] * up))
    return np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)])


def cube_uv(corners):
    """Texture coordinates (F, 3, 2) of triangles given by the directions of their corners."""
    middle = corners.mean(1)
    axis = np.abs(middle).argmax(1)
    face = 2 * axis + (np.take_along_axis(middle, axis[:, None], 1)[:, 0] < 0)
    uv = np.empty((len(corners), 3, 2))
    for k in range(6):
        out, right, up = _axes(k)
        mine = face == k
        p = corners[mine]
        depth = p @ out
        at = [4 / np.pi * np.arctan2(p @ side, depth) / (1 + MARGIN) / 2 + .5 for side in (right, up)]
        uv[mine] = np.stack([(at[0] + k % 3) / 3, (at[1] + k // 3) / 2], -1)
    return uv


def sample(image, directions):
    """Values of a cube image at ``directions``."""
    uv = cube_uv(np.repeat(directions[:, None], 3, 1))[:, 0]
    return map_coordinates(image, [uv[:, 1] * 2 * TILE - .5, uv[:, 0] * 3 * TILE - .5], order=1, mode='nearest')


def blurred(image, metres):
    """Gaussian blur of a cube image, one face at a time."""
    result = np.empty_like(image)
    sigma = metres / (RADIUS * np.pi / 2 * (1 + MARGIN) / TILE)
    for row in range(2):
        for column in range(3):
            box = slice(row * TILE, (row + 1) * TILE), slice(column * TILE, (column + 1) * TILE)
            result[box] = gaussian_filter(image[box], sigma, mode='nearest')
    return result


def relief_normals(height, directions, strength=1.):
    """Tangent-space normals, 0..1, of a height (m) over the fruit; rows run upwards."""
    slope = []
    for axis in (1, 0):
        pitch = RADIUS * np.linalg.norm(np.gradient(directions, axis=axis), axis=-1)
        step = np.gradient(height, axis=axis) / np.maximum(pitch, 1e-9)
        edge = np.arange(height.shape[axis]) % TILE
        edge = (edge == 0) | (edge == TILE - 1)                 # differences across two faces mean nothing
        slope.append(np.where(edge[None, :] if axis == 1 else edge[:, None], 0., step))
    n = unit(np.dstack([-strength * slope[0], -strength * slope[1], np.ones_like(height)]))
    return .5 + .5 * n


def tubercle_centres(count, seed):
    """Evenly scattered directions, closer together at the stalk and crown, in a row on each side of the suture."""
    rng = np.random.default_rng(seed)
    cloud = unit(rng.normal(size=(120000, 3)))
    cloud = cloud[rng.random(len(cloud)) < .45 + .55 * np.abs(cloud[:, 2]) ** 4]
    centres = cloud[:count].copy()
    beside = .42 * np.sqrt(4 * np.pi / count)
    for _ in range(14):
        nearest = cKDTree(centres).query(cloud, workers=-1)[1]
        total = np.stack([np.bincount(nearest, cloud[:, k], count) for k in range(3)], 1)
        centres = unit(total + 1e-9 * centres)
        close = np.abs(centres[:, 0]) < beside
        centres[close, 0] = np.where(centres[close, 0] < 0, -beside, beside)
        centres = unit(centres)
    return centres


def skin_relief(directions, seed=5, count=430):
    """Height (m) above the furrows, dryness of the tip and depth of the furrow (both 0..1), and a tone per tubercle."""
    d = directions.reshape(-1, 3)
    mm = .001 / RADIUS
    centres = tubercle_centres(count, seed)
    rng = np.random.default_rng(seed + 1)
    tall, tone = rng.uniform(.70, 1.22, count), rng.random(count)
    bent = unit(d + .30 * mm * wave_noise(d, 2.6 * mm, seed + 2, 3) + .07 * mm * wave_noise(d, .7 * mm, seed + 3, 3))
    distance, near = cKDTree(centres).query(bent, k=5, workers=-1)
    first, others = centres[near[:, 0]], centres[near[:, 1:]]
    # Distance to the border of the cell: the bisector with each neighbour.
    apart = np.linalg.norm(others - first[:, None], axis=2)
    border = ((distance[:, 1:] ** 2 - distance[:, :1] ** 2) / (2 * apart)).min(1)
    out = np.clip(distance[:, 0] / (distance[:, 0] + border), 0, 1)                 # 0 at the tip, 1 in the furrow
    cell = near[:, 0]
    # Fine ribs run down every tubercle from its tip.
    right = unit(np.cross(first, [.31, .77, .55]))
    spoke = np.stack([(bent * right).sum(1), (bent * np.cross(first, right)).sum(1)], 1) / np.maximum(distance[:, :1], 1e-6)
    ribs = wave_noise(np.c_[spoke, .37 * cell], .55, seed + 4)[:, 0]
    grain, pimple = wave_noise(d, .22 * mm, seed + 5)[:, 0], wave_noise(d, 1.0 * mm, seed + 6)[:, 0]
    flat = 1 - .42 * np.exp(-(d[:, 0] / (2.4 * mm)) ** 2) - .35 * smoothstep((np.abs(d[:, 2]) - .86) / .12)
    shape = .84 * (1 - smoothstep(out / .96)) + .16 * np.clip(1 - 1.8 * out, 0, 1)               # a dome with a blunt point
    size = tall[cell] * flat * np.clip(border + distance[:, 0], 0, 2.2 * mm) / (1.6 * mm)
    dry = smoothstep((.60 + .10 * ribs + .07 * grain + .06 * pimple - out) / .26)
    height = .00132 * size * (shape + .045 * ribs * np.sin(np.pi * out) + dry * (.05 * grain + .05 * ribs))
    height += .000045 * pimple * smoothstep(out / .5) + .000008 * grain
    furrow = smoothstep((out - .50) / .45)
    fields = height, dry, furrow, tone[cell], np.clip(.5 + .5 * ribs, 0, 1) * (1 - furrow)
    return [x.astype(np.float32).reshape(directions.shape[:2]) for x in fields]


def skin_colour(directions, relief, seed, green):
    """Ripe skin: rose flanks, dry brown tips, rose furrows that turn yellow-green beside the suture and the stalk.

    ``green`` raises (or lowers) how much of the fruit has not turned red.
    """
    _, dry, furrow, tone, ribs = (x.ravel()[:, None] for x in relief)
    d = directions.reshape(-1, 3)
    wide, middle, fine = (wave_noise(d, w, seed + k) for k, w in enumerate((1.5, .42, .11)))
    suture = np.exp(-(d[:, :1] / .15) ** 2) * (.55 + .45 * smoothstep((d[:, 2:] + .9) / .8))
    stalk = smoothstep((-d[:, 2:] - .62) / .36)
    unripe = np.clip(green + .50 * suture + .34 * stalk + .22 * wide + .13 * middle + .05 * fine + .22 * (tone - .5), 0, 1)
    unripe = smoothstep(unripe)

    def blend(red, between, yellow):
        return (1 - unripe) ** 2 * red + 2 * unripe * (1 - unripe) * np.array(between) + unripe ** 2 * np.array(yellow)

    flank = blend((.245, .039, .039), (.21, .10, .040), (.27, .21, .038)) * (1 + .16 * (tone - .5) + .07 * fine)
    floor = blend((.32, .077, .064), (.31, .18, .075), (.28, .29, .068)) * (1 + .06 * middle)
    tip = blend((.150, .050, .036), (.165, .062, .038), (.195, .085, .044)) * (1 + .35 * (tone - .5))
    colour = flank + (floor - flank) * furrow ** 1.2
    colour = colour + (np.array([.40, .13, .10]) - colour) * .16 * ribs * (1 - dry)
    colour = colour + (tip * (.55 + .9 * ribs) - colour) * .94 * dry ** 1.2
    return np.clip(colour, 0, 1).reshape(*directions.shape[:2], 3).astype(np.float32)


def _fibres(d):
    """Coordinates that stay constant along the flesh's fibres, which run from stalk to crown, and a fade at the poles."""
    # They meet beside the crown and wander, so they never draw a star.
    x, y = (d[:, :2] + [.07, -.10] * d[:, 2:] + .05 * wave_noise(d, .5, 2, 2)).T
    turn = np.arctan2(y, x)
    bend = .035 * wave_noise(d, .9, 3, 3) + .010 * wave_noise(d, .25, 4, 3)
    return np.stack([np.cos(turn), np.sin(turn), .22 * d[:, 2]], 1) + bend, smoothstep(np.hypot(x, y) / .42)


def flesh_relief(directions):
    """Height of the flesh's skin below the solved surface (m): soft hollows, ribs along the fibres, crinkles at the crown."""
    d = directions.reshape(-1, 3)
    around, pole = _fibres(d)
    hollow = wave_noise(d, .85, 22) + .6 * wave_noise(d, .42, 23)
    rib = wave_noise(around, .42, 15) + .55 * wave_noise(around, .17, 17)
    # The skin gathers in crinkles that fan out from the crown and die away down the sides.
    along, across = np.abs(wave_noise(around * [1, 1, 2.4], .16, 12)[:, 0]), np.abs(wave_noise(d, .15, 13)[:, 0])
    fan = smoothstep((d[:, 2] + .35) / .9) * (.3 + .7 * smoothstep(.5 + .7 * wave_noise(d, .7, 14)[:, 0]))
    height = .000050 * hollow[:, 0] + .000045 * rib[:, 0] * pole
    height += .000060 * np.minimum(along * pole + (.9 - .3 * pole) * across, 1.1) * fan + .000012 * wave_noise(d, .07, 16)[:, 0]
    return np.clip(height - .00013, -.00030, 0).reshape(directions.shape[:2])


def flesh_colour(directions):
    """Juicy flesh: greyish pearl towards the crown, honeyed towards the stalk, with pale fibres."""
    d = directions.reshape(-1, 3)
    around, pole = _fibres(d)
    wide, thin = (np.exp(-(wave_noise(around, w, seed) / width) ** 2) for w, seed, width in ((.40, 5, .09), (.15, 6, .14)))
    cloud = wave_noise(d, .6, 9)
    warm = smoothstep((.85 - d[:, 2:] + .14 * cloud) / 1.9)
    body = np.array([.70, .81, .73]) * (1 - warm) + np.array([.88, .71, .39]) * warm
    fibre = np.clip(.8 * wide + .5 * thin * smoothstep(.5 + .5 * wave_noise(d, .5, 8)), 0, 1.2) * pole[:, None]
    colour = body * (1 + .08 * cloud)
    colour = colour + (np.array([.955, .965, .93]) - colour) * np.clip(.45 * fibre, 0, 1)
    return colour.reshape(*directions.shape[:2], 3).astype(np.float32)


def membrane_maps(directions):
    """The wet inside of the rind: pale yellow-green to pinkish white, whitest beside the suture."""
    d = directions.reshape(-1, 3)
    mm = .001 / RADIUS
    wide, middle, fine = (wave_noise(d, w, 70 + k) for k, w in enumerate((.9, 2.6 * mm, .5 * mm)))
    veins = np.exp(-(wave_noise(d, 3.4 * mm, 75) / .13) ** 2)
    blush, lip = .5 * smoothstep(.35 + .5 * wide), np.exp(-(d[:, :1] / .22) ** 2)
    colour = np.array([.80, .77, .40]) * (1 - blush) + np.array([.86, .72, .55]) * blush
    colour += (np.array([.84, .85, .70]) - colour) * .75 * lip
    colour = colour * (1 + .05 * middle + .02 * fine) + (np.array([.90, .88, .74]) - colour) * .30 * veins
    height = (.00005 * middle + .000012 * fine + .00002 * veins).reshape(directions.shape[:2])
    return np.clip(colour, 0, 1).reshape(*directions.shape[:2], 3).astype(np.float32), relief_normals(height, directions)
