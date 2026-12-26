"""Snow on the ground of the front yard: lawn, shovelled banks, uncleared walk, windrow and loose clods.

Heights are functions of the shovel's start frame (``u`` along the push, ``v`` to the left), in metres.
Each returns (top of the snow, roughness in [0, 1], where there is snow).
"""
from __future__ import annotations

import numpy as np

from demos.household.shovel_snow.snowpack import cover_height
from parts import clod, fbm, noise, smooth, tumble

WALK_RIGHT, WALK_LEFT = -0.95, 1.15     # edges of the paved walk
LAWN = 0.15                             # snow depth on the lawn


def right_edge(u):
    return (WALK_RIGHT + 0.07 * noise(u * 1.3, 4.0, seed=1) + 0.030 * noise(u * 5.0, 2.0, seed=2)
            + 0.012 * noise(u * 17.0, 1.0, seed=3))


def left_edge(u):
    # the walk widens in front of the steps
    return (WALK_LEFT + 1.75 * smooth(-1.75, -2.45, u) + 0.06 * noise(u * 1.5, 7.0, seed=4)
            + 0.030 * noise(u * 5.5, 3.0, seed=5) + 0.012 * noise(u * 16.0, 1.0, seed=6))


def front_edge(v, sc):
    """Near face of the snow still lying on the walk; straight where it meets the simulated patch."""
    d = smooth(0.0, 0.22, v - sc["y_range"][1])
    return -0.004 * (1 - d) + d * (-0.03 + 0.075 * noise(v * 3.1, 1.0, seed=7) + 0.022 * noise(v * 13.0, 5.0, seed=8))


def boot_prints(U, V):
    """Depth of a trail of boot prints across the uncleared snow, and the crumbled rim pushed up around them."""
    depth, rim = np.zeros_like(U), np.zeros_like(U)
    for k in range(5):
        side = 1 if k % 2 else -1
        cu, cv = 1.53 - 0.34 * k, 0.98 - 0.09 * k + 0.080 * side
        a = np.pi + 0.10 * side + 0.26
        du, dv = U - cu, V - cv
        s, t = np.cos(a) * du + np.sin(a) * dv, -np.sin(a) * du + np.cos(a) * dv
        wob = 0.006 * noise(U * 60.0, V * 60.0, k, 61) + 0.003 * noise(U * 130.0, V * 130.0, k, 62)
        sole = np.hypot((s - 0.055) / 1.75, t - 0.006 * side) - 0.051
        heel = np.hypot((s + 0.095) / 1.15, t) - 0.040
        waist = np.maximum(np.abs(s + 0.03) - 0.07, np.abs(t) - 0.034)
        d = np.minimum.reduce((sole, heel, waist)) + wob
        tread = 0.0035 * (np.sin(s * 2 * np.pi / 0.019) > 0.2)
        depth = np.maximum(depth, (0.041 + 0.008 * smooth(0.0, -0.12, s) - tread) * smooth(0.010, -0.006, d))
        rim = np.maximum(rim, np.exp(-((d - 0.016) / 0.012) ** 2) * (0.5 + 0.5 * noise(U * 35.0, V * 35.0, k, 63)))
    return depth, rim


def scrape_ridges(U, V):
    """Thin ridges of snow that earlier strokes of the shovel left between them on the cleared paving."""
    z = np.zeros_like(U)
    for k, v0 in enumerate((-0.47, 0.45, 0.87)):
        centre = v0 + 0.018 * noise(U * 1.9, k, seed=71) + 0.006 * noise(U * 9.0, k, seed=72)
        tall = 0.010 * np.clip(noise(U * 2.6, k, seed=73) + 0.25, 0, 1)
        tall = tall * (1 + 0.9 * noise(U * 55.0, V * 55.0, k, 74) + 0.6 * noise(U * 19.0, V * 19.0, k, 76))
        width = 0.008 + 0.005 * (1 + noise(U * 6.0, k, seed=75))
        z = np.maximum(z, tall * np.exp(-((V - centre) / width) ** 2))
    return z * smooth(-0.04, -0.12, U) * smooth(-3.6, -3.0, U)


def drifts(U, V):
    return 0.035 * fbm(U * 0.55, V * 0.55, 1.0, 11, 3) + 0.012 * fbm(U * 2.3, V * 2.3, 2.0, 12, 3)


def ground_snow(sc):
    """Lawn, banks, the cover still lying on the walk, scrape ridges and boot prints."""
    x1 = sc["x_range"][1]
    y0, y1 = sc["y_range"]

    def height(U, V):
        drift = drifts(U, V)
        # shovelled banks: each throw leaves a hump about a blade wide
        humps = 0.62 + 0.55 * noise(U * 2.3, V * 1.1, 3.0, 13) + 0.30 * noise(U * 5.1, V * 4.4, 4.0, 14)
        chunks = (0.050 * fbm(U * 8.0, V * 8.0, 5.0, 15, 4, 0.62) + 0.07 * (0.4 - np.abs(noise(U * 11.0, V * 11.0, 9.0, 27)))
                  + 0.016 * np.abs(noise(U * 27.0, V * 27.0, 6.0, 16)))

        def bank(d, ridge, cut):
            ramp = smooth(0.0, 1.0, d / (0.045 + 0.05 * (1 + noise(U * 6.0, V * 6.0, 7.0, 17)) + (1 - cut) * 0.45))
            near = np.exp(-((d - 0.30) / 0.30) ** 2)
            return ramp * (LAWN + drift + cut * near * (ridge * np.clip(humps, 0.1, 1.6) + chunks)), near * cut

        right, rr = bank(right_edge(U) - V, 0.17, 1.0)
        # ahead of the robot the left side was never touched: the lawn runs straight into the cover
        left, lr = bank(V - left_edge(U), 0.14, 1.0 - smooth(-0.35, 0.30, U))
        # what still lies on the walk; undulation fades out towards the simulated patch
        away = smooth(0.0, 0.25, np.maximum.reduce((y0 - V, V - y1, U - x1, np.zeros_like(U))))
        cover = cover_height(sc, np.maximum(U, 0.0), np.maximum(V, sc["cleared_right"])) + away * 0.6 * drift
        f = front_edge(V, sc)
        face = smooth(0.0, 1.0, (U - f) / (0.022 + away * 0.035 * (1.2 + noise(V * 9.0, 2.0, seed=18))))
        side = sc["cleared_right"] - smooth(0.05, 0.5, U - x1) * (
            0.05 + 0.07 * noise(U * 3.0, 9.0, seed=19) + 0.02 * noise(U * 14.0, 9.0, seed=20))
        # away from the simulated patch the cut has slumped a little and lost bites of its edge
        worn = smooth(0.0, 0.10, U - x1)
        side = side + worn * (0.016 * noise(U * 24.0, V * 6.0, 3.0, 21) + 0.010 * noise(U * 61.0, V * 20.0, 3.0, 22))
        face = face * smooth(0.0, 1.0, (V - side) / (0.012 + 0.045 * worn)) ** (1.0 - 0.35 * worn)
        ridges = scrape_ridges(U, V)
        z = np.maximum.reduce((right, left, cover * face, ridges))
        print_depth, rim = boot_prints(U, V)
        z = z - np.minimum(print_depth, np.maximum(z - 0.012, 0.0)) + 0.008 * rim
        rough = np.clip(0.8 * (rim > 0.3) + (ridges > 0.002) + np.maximum(rr * (right > 0.02), lr * (left > 0.02)) * 1.9, 0, 1.8)
        z = np.where(z > 0.0025, z, -0.012)
        return z, rough, z > 0.0
    return height


def windrow(pile):
    """The ridge of earlier shovelfuls, continued past both ends of its simulated part."""
    (x0, x1), yc = pile["x"], float(pile["y"])

    def height(U, V):
        out = np.maximum(x0 - U, U - x1)
        far = smooth(0.0, 0.35, out)
        centre = yc - 0.10 * smooth(0.0, 0.8, out) + far * 0.05 * noise(U * 2.2, 3.0, seed=23)
        lumps = 1.0 + 0.18 * np.sin(23.0 * U + 3.0 * V) * np.sin(17.0 * V - 9.0 * U + 1.3)
        lumps = lumps * (1.0 + far * (0.55 * noise(U * 4.6, V * 5.0, 1.0, 24) + 0.25 * noise(U * 13.0, V * 13.0, 2.0, 25)))
        width = float(pile["half_width"]) * (1.0 + far * 0.45 * (1 + noise(U * 3.0, 5.0, seed=26)))
        z = float(pile["height"]) * lumps * np.exp(-((V - centre) / width) ** 2) * smooth(-0.10, 0.03, out)
        z = z * (1.0 - smooth(1.9, 2.4, out))
        return np.where(z > 0.010, z, -0.012), np.full_like(U, 2.0), z > 0.010
    return height


def build_snow(site):
    sc = site.cfg["snow"]
    h = ground_snow(sc)
    (x0, x1), (y0, y1) = sc["x_range"], sc["y_range"]
    lap = 0.02      # overlap with the simulated surface at its undisturbed outer edges

    (u0, u1), (v0, v1) = cut = (x1 - lap, x1 + 1.0), (sc["cleared_right"] - 0.13, sc["cleared_right"] + 0.17)

    def outside(U, V):
        """Neither simulated nor in the strip ``cut`` close to the camera, which gets a finer grid."""
        patch = (U > -0.05) & (U < x1 - lap) & (V > y0 + lap) & (V < y1 - lap)
        return ~patch & ~((U > u0) & (U < u1 - 0.01) & (V > v0 + 0.01) & (V < v1 - 0.01))
    site.snow_field("SnowNear", (-1.4, 2.5), (-2.1, 2.0), 0.007, h, outside)
    site.snow_field("SnowCut", *cut, 0.003, h)
    for name, ur, vr, res in (("SnowBack", (-4.3, -1.393), (-2.1, 2.0), 0.018), ("SnowRight", (-4.3, 2.5), (-5.6, -2.09), 0.022),
                              ("SnowLeft", (-4.3, 3.4), (1.99, 13.0), 0.03), ("SnowFront", (2.49, 4.5), (-5.6, 2.0), 0.03)):
        site.snow_field(name, ur, vr, res, h)
    w = windrow(sc["pile"])
    site.snow_field("WindrowFar", (x1 - 0.14, 2.5), (-1.05, -0.45), 0.007, w)
    site.snow_field("WindrowBack", (-2.6, x0 + 0.12), (-1.05, -0.45), 0.007, w)

    def yard(U, V):
        z = LAWN + drifts(U, V)
        r = np.hypot(U + 6.6, V + 3.7)      # drifted up against the maple, with a well around its trunk
        z = z + 0.11 * np.exp(-((r - 0.42) / 0.28) ** 2) * (1 + 0.5 * noise(U * 3.0, V * 3.0, 8.0, 33))
        z = z - 0.06 * np.exp(-(r / 0.2) ** 2)
        z = z + 0.10 * smooth(6.0, 14.0, np.hypot(U, V)) * (1 + fbm(U * 0.15, V * 0.15, 3.0, 30, 3))
        return z, np.zeros_like(U), np.ones_like(U, bool)
    for k, (ur, vr) in enumerate((((-45, -4.28), (-40, -1.76)), ((-4.3, 12), (-40, -5.58)), ((4.48, 14), (-5.6, 8)),
                                  ((-4.3, 4.5), (12.98, 40)))):
        site.snow_field(f"Yard{k}", ur, vr, 0.12, yard)


def scatter_clods(site):
    """Loose lumps along the cut edges and on the banks, clear of everything that moves."""
    rng = np.random.default_rng(3)
    shapes = [clod(rng, 3 if k % 2 else 4) for k in range(14)]
    sc = site.cfg["snow"]
    h = ground_snow(sc)
    positions, sizes = [], []

    def sized(n, lo, hi, power=2.2):
        """Power-law sizes: many fine, few large."""
        return (lo ** (1 - power) + rng.random(n) * (hi ** (1 - power) - lo ** (1 - power))) ** (1 / (1 - power))

    def drop(u, v, size, sink=0.30, fine=False):
        """``fine`` crumbs may lie anywhere; larger lumps keep clear of the base, the blade and the falling snow."""
        z = np.maximum(h(u[None], v[None])[0][0], 0.0)
        base = (np.abs(v) < 0.50) & (u > -1.72) & (u < -0.5)
        work = (u > -0.62) & (u < 0.80) & (v > -0.86) & (v < 0.36)
        free = ~base & ~work | fine & (size < 0.0075)
        positions.append(np.stack((u, v, z + size * (0.5 - sink)), -1)[free])
        sizes.append(size[free])

    u = rng.uniform(-3.4, 2.5, 900)
    drop(u, right_edge(u) + rng.normal(0.04, 0.07, 900), sized(900, 0.003, 0.028))
    u = rng.uniform(-3.0, 2.5, 420)
    drop(u, right_edge(u) - rng.gamma(2.2, 0.13, 420), sized(420, 0.010, 0.060, 1.8), 0.42)
    u = rng.uniform(-2.3, 0.0, 420)
    drop(u, left_edge(u) - rng.normal(0.03, 0.06, 420), sized(420, 0.003, 0.024))
    u = rng.uniform(-2.3, -0.1, 420)
    drop(u, left_edge(u) + rng.gamma(2.0, 0.10, 420), sized(420, 0.008, 0.045, 1.8), 0.42)
    v = rng.uniform(0.36, 1.15, 170)
    drop(front_edge(v, sc) - rng.gamma(1.6, 0.035, 170), v, sized(170, 0.003, 0.020))
    drop(rng.uniform(-3.2, 0.0, 700), rng.uniform(-0.95, 1.15, 700), sized(700, 0.0015, 0.008, 2.6))
    # crumbs that rolled off the windrow and the cut edge, smaller than the simulated particles' spacing
    u = rng.uniform(-2.4, 1.6, 1500)
    v = -0.535 + rng.gamma(1.3, 0.032, 1500) + 0.02 * noise(u * 6.0, 1.0, seed=81)
    drop(u, v, sized(1500, 0.0015, 0.0070, 2.4), 0.25, True)
    drop(rng.uniform(-2.4, 1.6, 500), -0.80 - rng.gamma(1.3, 0.03, 500), sized(500, 0.0015, 0.0070, 2.4), 0.25, True)
    drop(rng.uniform(0.02, 1.2, 260), -0.250 - rng.gamma(1.2, 0.018, 260), sized(260, 0.0015, 0.0060, 2.4), 0.25, True)
    # blocks thrown up on the banks
    u = rng.uniform(-3.0, 2.4, 46)
    drop(u, right_edge(u) - rng.uniform(0.12, 0.55, 46), rng.uniform(0.05, 0.12, 46), 0.50)
    u = rng.uniform(-2.2, -0.2, 34)
    drop(u, left_edge(u) + rng.uniform(0.12, 0.5, 34), rng.uniform(0.05, 0.11, 34), 0.50)
    drop(rng.uniform(0.8, 2.5, 300), rng.normal(-0.62, 0.17, 300), sized(300, 0.004, 0.035))
    positions, sizes = np.concatenate(positions), np.concatenate(sizes)
    site.scatter("Clods", shapes, positions, [tumble(rng) for _ in positions], sizes * 0.62, "snow")
