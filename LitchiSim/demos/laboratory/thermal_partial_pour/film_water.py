"""The recorded water as a display surface: reconstruction, dye colour and lone drops.

Nothing is simulated or re-timed here, and no recorded particle moves. Display-only choices:

- the surface is the demo's particle reconstruction, smoothed by a few volume-preserving passes and seated
  0.25 mm into the glass wall, which gives a path tracer the correct glass-to-water refraction;
- temperature is drawn as dye. A vertex carries the recorded mean temperature and the path length of the line of
  sight through the water; ``dye_map`` turns the pair into Beer-Lambert transmittance, 20 C blue to 60 C red;
- within an exposure the surface travels with the recorded particle velocities and the recorded glass poses.
"""

from __future__ import annotations

import h5py
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from demos.food.newton_mpm_pour.cradle_surface import water_surface
from litchisim.render.finish import encoded, save_map
from litchisim.render.ovrtx.solids import lathe, merge, unit

COLD, HOT = 20.0, 60.0
PATH_MAX = 0.10  # metres of water spanned by the dye map
# Transmittance of 60 mm of water (linear RGB) at either end of the temperature range.
BLUE_60MM = np.array([0.060, 0.25, 0.93])
RED_60MM = np.array([0.94, 0.035, 0.052])
SEAT = 0.00025  # how far the surface reaches into the glass


def warmth_of(temperature):
    return (temperature - COLD) / (HOT - COLD)


def dye_map(path, size=256):
    """Transmittance of half the light path: u is warmth, v the path length up to PATH_MAX."""
    warmth = np.linspace(0, 1, size)[None, :, None]
    length = np.linspace(1, 0, size)[:, None, None] * PATH_MAX  # image rows run top to bottom
    absorbance = -((1 - warmth) * np.log(BLUE_60MM) + warmth * np.log(RED_60MM))
    # Thin water keeps more colour than strict proportionality gives, so the falling stream stays legible.
    return save_map(path, encoded(np.exp(-0.5 * absorbance * (length / 0.06) ** 0.8)))


def dye_coordinates(warmth, length):
    """Texture coordinates of ``dye_map`` at texel centres."""
    return (0.5 + 255 * np.column_stack([np.clip(warmth, 0, 1), np.clip(length / PATH_MAX, 0, 1)])) / 256


# ---------------------------------------------------------------- mesh smoothing


def neighbour_mean(f, n):
    """Sparse matrix that replaces a value per vertex by the mean of its neighbours."""
    start, end = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).T
    links = sparse.coo_matrix((np.ones(2 * len(start)), (np.r_[start, end], np.r_[end, start])), (n, n)).tocsr()
    links.data[:] = 1.0
    return sparse.diags(1.0 / np.maximum(np.asarray(links.sum(1)).ravel(), 1)) @ links


def relax(v, mean, amount, shrink, grow, passes):
    """Smooth without losing volume: every shrinking step is followed by a slightly larger growing one."""
    for weight in (shrink, -grow) * passes:
        v = v + (weight * amount)[:, None] * (mean @ v - v)
    return v


def diffuse(values, mean, passes):
    for _ in range(passes):
        values = 0.5 * values + 0.5 * (mean @ values)
    return values


def vertex_normals(v, f, keep=True):
    area = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) * np.reshape(keep, (-1, 1))
    corners = sparse.coo_matrix((np.ones(f.size), (f.ravel(), np.arange(f.size) // 3)), (len(v), len(f)))
    return unit(corners @ area)


# ---------------------------------------------------------------- glass and stirrer


def in_glass(v, poses, cup):
    """1 inside either glass, fading to 0 over the last 12 mm below its rim."""
    inside = np.zeros(len(v))
    for pose in poses:
        x, y, z = ((v - pose[:3]) @ Rotation.from_quat(pose[3:]).as_matrix()).T
        within = (np.hypot(x, y) < cup["inner_radius_top"] + 0.001) & (z > 0)
        inside = np.maximum(inside, within * np.clip((cup["height"] - z) / 0.012, 0, 1))
    return inside


def capillary_rise(angle, z, gap, near):
    """Height to add next to an upright wall: the contact line climbs 1.6 mm, fading out over about 2 mm."""
    sector = np.clip(((angle + np.pi) / (2 * np.pi) * 48).astype(int), 0, 47)
    rim = near & (gap < 0.003) & (gap > 0.0002)
    heights = [z[rim & (sector == k)] for k in range(48)]
    line = np.array([np.quantile(h, 0.9) if len(h) > 4 else np.nan for h in heights])
    if np.isfinite(line).sum() <= 40:
        return 0.0
    line = np.where(np.isfinite(line), line, np.nanmedian(line))
    line = np.minimum(line, np.median(line) + 0.004)
    line = (np.roll(line, 1) + 2 * line + np.roll(line, -1)) / 4
    local = np.interp(angle, (np.arange(48) + 0.5) / 48 * 2 * np.pi - np.pi, line, period=2 * np.pi)
    rise = 0.0016 * np.exp(-np.maximum(gap, 0) / 0.0019) * np.clip(1 + (z - local) / 0.004, 0, 1)
    return np.where(near & (z < local + 0.003), rise, 0)


def fit_to_glass(v, f, poses, cup):
    """Seat the bulk against the inner walls and floors. Returns points, the seated ones and their wall normals."""
    z0, height, r0 = cup["bottom_thickness"], cup["height"], cup["inner_radius_bottom"]
    slope = (cup["inner_radius_top"] - r0) / (height - z0)
    hyp = np.hypot(1, slope)
    n = vertex_normals(v, f)
    v, normal, seated = v.copy(), np.zeros_like(v), np.zeros(len(v), bool)
    for pose in poses:
        turn = Rotation.from_quat(pose[3:]).as_matrix()
        p, m = (v - pose[:3]) @ turn, n @ turn
        rho, z = np.hypot(p[:, 0], p[:, 1]), p[:, 2]
        ray = p[:, :2] / np.maximum(rho, 1e-9)[:, None]
        gap = (r0 + slope * (z - z0) - rho) / hyp
        near = (z > z0 - 0.002) & (z < height) & (gap > -0.002)
        wall = near & (gap < 0.0017) & ((m[:, :2] * ray).sum(1) > 0.25)
        floor = near & (z - z0 < 0.0017) & (m[:, 2] < -0.3)
        upright = np.clip((turn[2, 2] - 0.90) / 0.08, 0, 1)
        if upright > 0 and wall.sum() > 200:
            z = z + upright * capillary_rise(np.arctan2(p[:, 1], p[:, 0]), z, gap, near)
        radius = np.where(wall, r0 + slope * (z - z0) + SEAT * hyp, rho)
        q = np.column_stack([ray * radius[:, None], np.where(floor, z0 - SEAT, z)])
        touched = wall | floor
        moved = touched | (near & (gap < 0.02))
        v[moved] = (q @ turn.T + pose[:3])[moved]
        outward = np.column_stack([ray, np.full(len(v), -slope)]) / hyp
        outward[floor & ~wall] = (0, 0, -1)
        normal[touched] = (outward @ turn.T)[touched]
        seated |= touched
    return v, seated, normal


def wet_the_stirrer(points, temperature, stirrer, target):
    """Fill the clearance the particle solver keeps around the immersed paddle, up to the surrounding surface.

    Real water touches the steel. Without this the empty cells next to the collider would show as a bubble.
    """
    near = np.hypot(*(points[:, :2] - target[:2]).T) < 0.036
    wet = points[near & (points[:, 2] < target[2] + 0.13)]
    if len(wet) < 1000 or stirrer[2] - 0.012 > np.quantile(wet[:, 2], 0.98):
        return points, temperature
    pitch, gap = 0.0015, 0.0026
    axes = (np.arange(lo, hi, pitch) for lo, hi in ((-0.021, 0.02175), (-0.015, 0.01575), (-0.0125, 0.085)))
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    reach, depth = np.abs(grid[:, 0]), np.abs(grid[:, 2])
    pitched = np.abs(grid[:, 1] - 0.72 * np.clip((reach - 0.004) / 0.013, 0, 1) * np.sign(grid[:, 0]) * grid[:, 2])
    blade = (reach < 0.017 + gap) & (pitched < 0.004 + gap) & (depth < 0.009 + gap)
    shaft = (reach < 0.004 + gap) & (np.abs(grid[:, 1]) < 0.004 + gap) & (grid[:, 2] > 0)
    fill = Rotation.from_quat(stirrer[3:]).apply(grid[blade | shaft]) + stirrer[:3]
    distance, owner = cKDTree(points[near]).query(fill)
    # the surface around each filled column, from the highest of the surrounding particles
    around = cKDTree(wet[:, :2]).query_ball_point(fill[:, :2], 0.007)
    level = np.array([np.quantile(wet[ids, 2], 0.985) if len(ids) > 40 else -1 for ids in around])
    keep = (distance > 0.0012) & (fill[:, 2] < level - 0.0008)
    return np.vstack([points, fill[keep]]), np.r_[temperature, temperature[near][owner[keep]]]


# ---------------------------------------------------------------- lone drops


def lone_drops(points, velocity, poses, cup, link=0.0030, most=12):
    """Labels of the few-particle groups that left the bulk: in the air, or spilt outside both glasses (-1 elsewhere)."""
    pairs = cKDTree(points).query_pairs(link, output_type="ndarray")
    graph = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (len(points),) * 2)
    _, group = sparse.csgraph.connected_components(graph, directed=False)
    left = (in_glass(points, poses, cup) == 0) | (np.linalg.norm(velocity, axis=1) > 0.3)
    size = np.bincount(group)
    return np.where(((np.bincount(group, left) == size) & (size <= most))[group], group, -1)


def round_drops(points, velocity, temperature, group, volume, eye):
    """Each lone group as one ball of its recorded volume, or a bead where it rests on the bench liner.

    A 2 mm drop is frozen by the exposure: it stays at the recorded instant instead of being drawn once per instant.
    """
    polar = np.linspace(0, np.pi, 11)
    ball = lathe(np.c_[np.sin(polar), -np.cos(polar)], 18)
    drops = []
    for g in np.unique(group[group >= 0]):
        ids = group == g
        centre, radius = points[ids].mean(0).astype(float), (3 * volume * ids.sum() / (4 * np.pi)) ** (1 / 3)
        shape = np.full(3, radius)
        if centre[2] < 0.003 and np.linalg.norm(velocity[ids], axis=1).max() < 0.1:
            shape *= (1.25, 1.25, 0.64)
            centre[2] = 0.75 * shape[2]
        surface = centre + ball.v * shape
        length = 2 * radius * np.abs((ball.v * unit(surface - eye)).sum(1))
        warmth = np.full(len(surface), warmth_of(temperature[ids].mean()))
        drops.append((surface, ball.f, unit(ball.v / shape), dye_coordinates(warmth, np.maximum(length, 0.0012))))
    return merge(drops) if drops else None


# ---------------------------------------------------------------- colour


def line_of_sight(v, n, eye, points, temperature, particle_volume):
    """Length of water (m) and its mean warmth along the refracted line of sight at each vertex."""
    cell, step = 0.0015, 0.0012
    lo = points.min(0) - 4 * cell
    shape = tuple(np.ceil((points.max(0) - lo) / cell).astype(int) + 5)
    index = np.ravel_multi_index(tuple(np.rint((points - lo) / cell).astype(int).T), shape)

    def density(weights=None):
        grid = np.bincount(index, weights, np.prod(shape)).reshape(shape).astype(np.float32)
        return gaussian_filter(grid * (particle_volume / cell**3), 1.1, truncate=3)

    amount, heat = density(), density(warmth_of(temperature))
    ray = unit(v - eye)
    c = (ray * n).sum(1)
    ratio = 1 / 1.333
    k = np.sqrt(np.maximum(1 - ratio**2 * (1 - c**2), 0))
    inward = ratio * ray + (ratio * -c - k)[:, None] * n  # entering vertices refract towards the normal
    way = unit(np.where((c < 0)[:, None], inward, -ray))
    length, warmth = np.zeros(len(v)), np.zeros(len(v))
    alive = np.arange(len(v))
    for d in (np.arange(int(PATH_MAX / step)) + 0.6) * step:
        q = np.rint((v[alive] + d * way[alive] - lo) / cell).astype(int)
        inside = ((q >= 0) & (q < shape)).all(1)
        q = tuple(np.where(inside[:, None], q, 0).T)
        a, h = amount[q] * inside, heat[q] * inside
        wet = a > 0.3
        length[alive[wet]] += step
        warmth[alive[wet]] += h[wet] / a[wet] * step
        alive = alive[wet | (d <= 0.003)]
    q = tuple(np.clip(np.rint((v - lo) / cell).astype(int), 0, np.array(shape) - 1).T)
    warmth = np.where(length > 0, warmth / np.maximum(length, 1e-9), heat[q] / np.maximum(amount[q], 1e-6))
    return np.maximum(length, 0.0012), np.clip(warmth, 0, 1)


# ---------------------------------------------------------------- one frame


def poses_between(h5, index, offset):
    """Recorded poses of the source, target and stirrer ``offset`` frames away from ``index``, at most one either side."""
    last = sum(key.isdigit() for key in h5) - 1
    other = int(np.clip(index + np.sign(offset), 0, last))
    poses = []
    for name in ("source", "target", "stirrer"):
        p, q = h5[str(index)][name][:].astype(float), h5[str(other)][name][:].astype(float)
        turn = Slerp([0, 1], Rotation.from_quat([p[3:], q[3:]]))(abs(offset))
        poses.append(np.r_[p[:3] + abs(offset) * (q[:3] - p[:3]), turn.as_quat()])
    return poses


def water_frame(index, eye, record, cfg, offsets, fps):
    """One recorded frame: points per exposure offset, then faces, corner normals and dye coordinates."""
    cup = cfg["cups"]["collision"]
    with h5py.File(record) as h5:
        frame = h5[str(index)]
        source_at = [poses_between(h5, index, offset)[0] for offset in offsets]
        particles, velocity, temperature = (frame[name][:] for name in ("xyz", "velocity", "temperature"))
        source, target, stirrer = (frame[name][:] for name in ("source", "target", "stirrer"))
        volume = float(h5["particle_mass_kg"][0] / cfg["particles"]["density"])
    group = lone_drops(particles, velocity, (source, target), cup)
    drops = round_drops(particles, velocity, temperature, group, volume, eye)
    particles, velocity, temperature = (k[group < 0] for k in (particles, velocity, temperature))
    points, temperature = wet_the_stirrer(particles, temperature, stirrer, target)
    surface, _ = water_surface(points, volume, cfg, source, target)
    v, f = np.asarray(surface.vertices, float), np.asarray(surface.faces)

    mean = neighbour_mean(f, len(v))
    _, part = sparse.csgraph.connected_components(mean, directed=False)
    bulk = np.bincount(part)[part] > 400  # small pieces keep their size
    v = relax(v, mean, bulk, 0.55, 0.575, 30)
    _, near = cKDTree(particles).query(v, 10)
    speed = velocity[near].mean(1)
    falling = np.clip((np.linalg.norm(speed, axis=1) - 0.30) / 0.25, 0, 1)
    stream = diffuse(np.maximum(1 - in_glass(v, (source, target), cup), falling), mean, 5)
    v = relax(v, mean, bulk * stream, 0.6, 0.62, 90)  # a falling sheet has no grain of its own
    v, seated, wall_normal = fit_to_glass(v, f, (source, target), cup)
    v = relax(v, mean, bulk & ~seated, 0.5, 0.52, 8)  # settle the free surface next to the fitted rim

    area = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    along_wall = (area * wall_normal[f].mean(1)).sum(1) > 0.6 * np.linalg.norm(area, axis=1)
    on_wall = seated[f].all(1) & along_wall
    normals = np.where(on_wall[:, None, None], wall_normal[f], vertex_normals(v, f, ~on_wall)[f])
    length, warmth = line_of_sight(v, vertex_normals(v, f), eye, points, temperature, volume)
    uv = dye_coordinates(diffuse(warmth, mean, 4), diffuse(length, mean, 4))

    # within the exposure seated water moves with its glass and the rest with the particles
    speed = diffuse(speed, mean, 6)
    with_source = seated & (np.linalg.norm(v[:, :2] - target[:2], axis=1) > 0.045)
    in_source = (v - source[:3]) @ Rotation.from_quat(source[3:]).as_matrix()
    instants = []
    for offset, pose in zip(offsets, source_at):
        carried = in_source @ Rotation.from_quat(pose[3:]).as_matrix().T + pose[:3]
        instants.append(np.select([with_source[:, None], seated[:, None]], [carried, v], v + speed * offset / fps))
    if drops:
        instants = [np.vstack([points, drops.v]) for points in instants]
        f, uv = np.vstack([f, drops.f + len(v)]), np.vstack([uv, drops.uv])
        normals = np.vstack([normals, drops.n[drops.f]])
    return instants, f, normals, uv
