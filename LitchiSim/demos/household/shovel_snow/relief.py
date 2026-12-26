"""Millimetre relief of the snow surface, shared by the simulated snow and the static set around it.

The particles resolve about 5 mm; below that a reconstructed surface is unnaturally smooth. ``relief``
is a presentation-only height (m) evaluated in material coordinates (where the snow lay before the
stroke), so it travels with the snow. Wind-packed skin is nearly smooth; cut and broken faces are
crumbly, with faint horizontal strata from successive deposits; shovelled heaps are made of clumps.
"""
from __future__ import annotations

import numpy as np
import warp as wp


@wp.func
def octave(seed: wp.uint32, p: wp.vec3, length: float) -> float:
    return wp.noise(seed, p / length)


@wp.func
def crumbs(seed: int, p: wp.vec3, cell: float, lo: float, hi: float, share: float) -> float:
    """Height of loose lumps of radius ``lo`` to ``hi`` (m); ``share`` of the cells of size ``cell`` hold one."""
    q = p / cell
    base = wp.vec3(wp.floor(q[0]), wp.floor(q[1]), wp.floor(q[2]))
    top = float(0.0)
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                g = base + wp.vec3(float(a), float(b), float(c))
                rng = wp.rand_init(seed, (int(g[0]) * 73856093) ^ (int(g[1]) * 19349663) ^ (int(g[2]) * 83492791))
                if wp.randf(rng) > share:
                    continue
                centre = (g + wp.vec3(wp.randf(rng), wp.randf(rng), wp.randf(rng))) * cell
                size = wp.randf(rng)
                r = lo + (hi - lo) * size * size
                d = p - centre
                # angular rather than round: distance to the nearest of a few facets, blended with the sphere
                axis = wp.normalize(wp.vec3(wp.randf(rng) - 0.5, wp.randf(rng) - 0.5, wp.randf(rng) - 0.5))
                side = wp.normalize(wp.cross(axis, wp.vec3(0.31, 0.52, 0.79)))
                box = wp.max(wp.abs(wp.dot(d, axis)), wp.max(wp.abs(wp.dot(d, side)), wp.abs(wp.dot(d, wp.cross(axis, side)))))
                x = (0.45 * wp.length(d) + 0.55 * 1.25 * box) / r
                if x < 1.0:
                    top = wp.max(top, r * wp.min(wp.sqrt(1.0 - x * x), 0.75))
    return top


@wp.func
def relief(p: wp.vec3, rough: float, cut: float) -> float:
    """Outward offset at material point ``p``; ``rough`` goes from skin (0) over broken snow (1) to thrown heaps (2),
    ``cut`` in [0, 1] is how far the face opens the inside of the cover, where the strata show."""
    s = wp.uint32(71)
    broken, heap = wp.min(rough, 1.0), wp.max(rough - 1.0, 0.0)
    # a wind crust with pits and crumbs that blew over it and froze on
    pits = wp.smoothstep(0.25, 0.50, octave(s + wp.uint32(7), p, 0.016))
    skin = 0.0030 * octave(s, p, 0.052) + 0.0026 * octave(s + wp.uint32(1), p, 0.0135) - 0.0034 * pits \
        + 0.9 * crumbs(11, p, 0.020, 0.0020, 0.0065, 0.55)
    lumps = 0.0050 * octave(s + wp.uint32(2), p, 0.028) + 0.0030 * octave(s + wp.uint32(3), p, 0.0115) \
        + crumbs(12, p, 0.0135, 0.0030, 0.0078, 0.62) - 0.0030
    strata = 0.0020 * wp.noise(s + wp.uint32(4), wp.vec3(p[0] / 0.09, p[1] / 0.09, p[2] / 0.0065)) \
        + 0.0080 * wp.noise(s + wp.uint32(8), wp.vec3(p[0] / 0.13, p[1] / 0.13, p[2] / 0.019))
    out = wp.lerp(skin, lumps + cut * strata, broken)
    if heap > 0.0:
        out += heap * (0.012 * (0.35 - wp.abs(octave(s + wp.uint32(5), p, 0.047)))
                       + 0.9 * crumbs(13, p, 0.034, 0.005, 0.017, 0.65) - 0.004)
    return out


@wp.func
def slab(p: wp.vec3, lift: float) -> float:
    """Sagging and cracks of a plate of cover that the shovel has lifted (``lift`` in [0, 1])."""
    s = wp.uint32(97)
    sag = 0.020 * octave(s, p, 0.095) + 0.015 * octave(s + wp.uint32(1), p, 0.043)
    line = wp.abs(octave(s + wp.uint32(2), p, 0.080) + 0.25 * octave(s + wp.uint32(3), p, 0.022))
    crack = (1.0 - wp.smoothstep(0.015, 0.060, line)) * wp.smoothstep(-0.05, 0.15, octave(s + wp.uint32(4), p, 0.120))
    return lift * (sag - 0.0085 * crack)


@wp.func
def chips(p: wp.vec3, edge: float, lift: float) -> float:
    """How far a convex edge (``edge`` in [0, 1]) has crumbled back at material point ``p``; more once lifted."""
    s = wp.uint32(83)
    bite = 0.35 + 1.3 * octave(s, p, 0.048) + 0.9 * octave(s + wp.uint32(1), p, 0.017)
    return edge * (0.0015 + (0.011 + 0.008 * lift) * wp.clamp(bite, 0.0, 1.0))


@wp.kernel
def _relief(p: wp.array(dtype=wp.vec3), rough: wp.array(dtype=float), cut: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = relief(p[i], rough[i], cut[i])


@wp.kernel
def _noise(p: wp.array(dtype=wp.vec3), seed: int, length: float, out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = octave(wp.uint32(seed), p[i], length)


def relief_np(points: np.ndarray, rough, cut) -> np.ndarray:
    points = np.asarray(points, np.float32).reshape(-1, 3)
    with wp.ScopedDevice("cpu"):
        rough, cut = (wp.array(np.full(len(points), a, np.float32), dtype=float) for a in (rough, cut))
        out = wp.empty(len(points), dtype=float)
        wp.launch(_relief, len(points), inputs=[wp.array(points, dtype=wp.vec3), rough, cut, out])
        return out.numpy()


def noise_np(points: np.ndarray, length: float, seed: int) -> np.ndarray:
    """Gradient noise of feature size ``length`` (m) at ``points``."""
    points = np.asarray(points, np.float32).reshape(-1, 3)
    with wp.ScopedDevice("cpu"):
        out = wp.empty(len(points), dtype=float)
        wp.launch(_noise, len(points), inputs=[wp.array(points, dtype=wp.vec3), seed, length, out])
        return out.numpy()
