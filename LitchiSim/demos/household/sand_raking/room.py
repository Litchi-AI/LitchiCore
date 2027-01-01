"""Static dressing for a small tea room, outside the tool and arm paths."""

import numpy as np
import trimesh as tm

from .finishes import celadon, cut_uv, paint, round_uv


def _cup(env, x, y, z, glaze):
    # Foot, wheel-thrown wall, rolled lip, inner wall and floor.
    profile = [
        (0, 3), (15, 3), (15, 0), (18, 0), (18, 3), (23, 5), (27, 9),
        (30, 16), (32, 27), (32.8, 40), (33.5, 45), (33.2, 46),
        (32, 46.5), (30.6, 46), (30, 43), (29, 26), (27, 17), (24, 11),
        (19, 8), (0, 8),
    ]
    cup = tm.creation.revolve(np.asarray(profile) * 0.001, sections=96)
    v = cup.vertices
    uv = round_uv(v, cup.faces, 0.032, (0.2, 1.0))
    uv[..., 1] = v[cup.faces][..., 2] / 0.049
    paint(env, cup, v + [x, y, z], glaze, uv, True)


def furnish(env, walnut, folder):
    # A plaster alcove and a shallow oak shelf fitted to the back wall.
    plaster = (0.52, 0.458, 0.364)
    env.box([0.67, 1.18, 0.8], [1.9, 0.06, 3.2], plaster, "")
    env.box([1.65, -0.45, 0.8], [0.06, 3.32, 3.2], plaster, "")
    env.box([-0.95, 1.18, -0.37], [1.34, 0.06, 0.86], plaster, "")
    env.box([-1.65, 0.31, 0.8], [0.06, 1.8, 3.2], plaster, "")

    def rail(pos, size, vertical=False):
        part = tm.creation.box(extents=size)
        v = part.vertices
        local = v[:, [2, 0, 1]] if vertical else v
        uv = cut_uv(local, part.faces, (0.64, 0.32))
        paint(env, part, v + pos, walnut, uv)

    rail([0.59, 1.05, 0.34], [0.88, 0.2, 0.024])
    for x in (0.25, 0.93):
        rail([x, 1.07, 0.238], [0.025, 0.16, 0.18], True)
    glaze = celadon(env.s, folder)
    for x in (0.36, 0.455, 0.55):
        _cup(env, x, 1.046, 0.352, glaze)
    rail([-0.95, 1.15, 0.076], [1.34, 0.15, 0.032])
    for x in (-0.25, -1.59):
        rail([x, 1.12, 0.66], [0.06, 0.06, 3.0], True)
    # Sliding paper screen on the right half of the window.
    env.box([-0.49, 1.155, 0.992], [0.42, 0.01, 1.8], (0.84, 0.8, 0.69), "")
    for x in (-0.69, -0.29):
        rail([x, 1.135, 0.992], [0.02, 0.03, 1.8], True)
    for z in 0.182 + 0.18 * np.arange(10):
        rail([-0.49, 1.144, z], [0.38, 0.012, 0.01])
    # A yunomi set down to the left of the garden.
    _cup(env, -0.181, -0.012, 0, glaze)
    _grass(env)
    _courtyard(env)


def _courtyard(env):
    """Clipped shrubs and an earthen wall seen through the open window.

    Everything stays below the sun, which reaches the table at 21 degrees.
    """
    env.box([-1.6, 2.5, -0.55], [6.0, 2.6, 0.1], (0.10, 0.125, 0.045), "rubber")
    env.box([-1.6, 3.2, 0.0], [6.0, 0.12, 1.0], (0.47, 0.34, 0.2), "rubber")
    env.box([-1.6, 3.2, 0.53], [6.0, 0.34, 0.06], (0.10, 0.11, 0.115), "rubber")
    rng = np.random.default_rng(91)
    shades = [(0.05, 0.115, 0.02), (0.10, 0.19, 0.035), (0.2, 0.29, 0.06)]
    leaf = np.array([[-0.5, 0, 0], [0, -0.22, 0], [0.5, 0, 0], [0, 0.22, 0]])
    for x, y, r, h in (
        (-3.1, 2.6, 0.55, 0.92), (-2.25, 2.75, 0.42, 0.72), (-1.62, 2.5, 0.36, 0.6),
        (-1.02, 2.7, 0.46, 0.8), (-0.3, 2.6, 0.4, 0.66),
    ):
        n = 2600
        way = rng.normal(size=(n, 3))
        way /= np.linalg.norm(way, axis=1)[:, None]
        way[:, 2] = np.abs(way[:, 2])
        lump = 1 + 0.07 * np.sin(5 * way[:, 0] + 4 * way[:, 2]) - rng.uniform(0, 0.1, n)
        root = way * lump[:, None] * [r, r, h] + [x, y, -0.5]
        turn = np.linalg.qr(rng.normal(size=(n, 3, 3)))[0]
        v = root[:, None] + np.einsum("nij,kj->nki", turn, leaf * 0.055)
        k = np.arange(n)[:, None] * 4
        f = np.stack([k + [0, 1, 2], k + [0, 2, 3]], axis=1)
        for j, shade in enumerate(shades):
            env.mesh(v.reshape(-1, 3), f[j::3].reshape(-1, 3), shade, "rubber")


def _grass(env):
    """A dwarf ornamental grass in a shallow stoneware pot on the rear ledge."""
    centre = np.array([0.031, 0.259, 0])
    profile = [
        (0, 2), (24, 2), (24, 0), (27, 0), (27, 3), (36, 5),
        (41, 22), (41.5, 29), (41, 30), (38, 30), (35, 11), (0, 11),
    ]
    pot = tm.creation.revolve(np.asarray(profile) * 0.001, sections=96)
    env.mesh(pot.vertices + centre, pot.faces, (0.18, 0.24, 0.22), "", smooth=True)
    # Match the inside taper from the floor to the surface of the soil.
    soil_radius = 0.035 + 0.003 * 14 / 19
    soil = tm.creation.revolve([[0, 0.025], [soil_radius, 0.025]], sections=96)
    env.mesh(soil.vertices + centre, soil.faces, (0.07, 0.041, 0.016), "rubber")
    rng = np.random.default_rng(65)
    t = np.linspace(0, 1, 14)[:, None]
    i = np.arange(len(t) - 1) * 2
    faces = np.vstack([np.c_[i, i + 1, i + 3], np.c_[i, i + 3, i + 2]])
    shades = [(0.082, 0.195, 0.023), (0.152, 0.264, 0.038), (0.27, 0.37, 0.06)]
    for j in range(145):
        a = rng.uniform(0, 2 * np.pi)
        radial = np.array([np.cos(a), np.sin(a), 0])
        across = np.array([-radial[1], radial[0], 0])
        reach = rng.uniform(0.014, 0.073)
        rise = rng.uniform(0.076, 0.105)
        root = centre + [0, 0, 0.025]
        spine = root + radial * (0.18 * reach + 0.87 * reach * t**1.45)
        spine[:, 2] += (rise * t - reach * 0.90 * t**3).ravel()
        width = rng.uniform(0.001, 0.0028) * (1.0 - 0.98 * t**1.4)
        edge = width * (across + t * rng.uniform(-0.65, 0.65) * radial)
        v = np.stack([spine - edge, spine + edge], axis=1).reshape(-1, 3)
        env.mesh(v, faces, shades[j % len(shades)], "rubber", smooth=True)
