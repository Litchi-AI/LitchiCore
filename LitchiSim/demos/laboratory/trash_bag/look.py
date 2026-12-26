"""Display geometry derived from the recorded film: folds below the solver's cell size, the drawstring tape, the round bin.

The solver's film has 12 mm cells and is soft in compression, so gathered film shortens along a cell instead of
folding. Real film keeps its length: wherever the record is shorter than the flat bag, ``Film`` puts the missing
length into pleats along the surface normal. The pleats are fixed in the film's material coordinates and follow the
recorded compression, so nothing moves that the solver did not move. Nothing here feeds back into the simulation.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import LinearNDInterpolator
import trimesh
import warp as wp

from litchisim.render.ovrtx.solids import Part, creased, grid_faces, smoothstep, unit

from . import shot
from .mesh import incidence, subdivided, vertex_normals
from .render_mesh import RenderMesh

WIDTH = 2 * shot.BAG_W
CENTRES = np.array([0.5, 1.5]) * shot.BAG_W      # the notch of each face (film coordinate s)
TAPE_ROWS = (0.5637, 0.5806)                     # the drawstring tape inside the hem (film height)
TAPE_WIDTH = TAPE_ROWS[1] - TAPE_ROWS[0]
TAPE_GAP = 0.0315                                # the tape leaves the hem this far from each notch's middle
LAYER = 0.0006                                   # half the drawn gap between the hem's two layers
CRUMPLE = 0.0021                                 # height of the plates where the film has lost all its area [m]
# (wavelength along the hem, film heights over which it fades in, film heights over which it fades out, cap) [m]
PLEATS = ((0.022, (0.440, 0.545), None, 0.0040), (0.043, (0.330, 0.450), (0.500, 0.552), 0.0042),
          (0.0095, (0.460, 0.540), (0.556, 0.564), 0.0011))


def fade(x, span):
    return smoothstep((x - span[0]) / (span[1] - span[0]))


def split_corners(corners, levels):
    """Flat coordinates of mesh.loop_subdivision's child triangles, in its order."""
    for _ in range(levels):
        a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        corners = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return corners


class Film:
    """The displayed film. Iterating yields (points, normals) for every frame of ``film`` (frames x particles x 3)."""

    def __init__(self, film, fps, grid, colliders, rise, options, device):
        self.film, self.fps, self.device = film, fps, device
        levels = options["subdivide"]
        S, self.coarse = subdivided(film.shape[1], grid["tris"], levels)
        self.mesh = RenderMesh(S, colliders, rise, shot.BIN_C, clearance=options["clearance_m"], smooth=options["smooth"],
                               fps=fps, triangles=self.coarse, taubin=options["taubin"], device=device)
        self.refine, self.triangles = subdivided(S.shape[0], self.coarse, 1)
        self.spread = (self.refine @ S).tocsr()
        points = self.refine.shape[0]
        self.incidence = incidence(points, self.triangles)

        # the flat bag's (s, h) at every triangle corner and every point
        coarse_corners = split_corners(grid["corners"].astype(float), levels)
        self.corners = split_corners(coarse_corners, 1)
        self.s, self.h = np.zeros(points), np.zeros(points)
        self.s[self.triangles.ravel()] = self.corners[..., 0].ravel() % WIDTH
        self.h[self.triangles.ravel()] = self.corners[..., 1].ravel()

        # d/ds and d/dh on a coarse triangle, as weights of its two edges
        a, b = coarse_corners[:, 1] - coarse_corners[:, 0], coarse_corners[:, 2] - coarse_corners[:, 0]
        area = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])[:, None]
        self.ds, self.dh = np.stack([b[:, 1], -a[:, 1]], 1) / area, np.stack([-b[:, 0], a[:, 0]], 1) / area

        # triangle values to solver particles, and a mean over each particle's neighbours
        near = incidence(film.shape[1], grid["tris"])
        self.to_particles = near.multiply(1.0 / np.maximum(near.sum(1), 1)).tocsr()
        ring = (near @ near.T).tocsr()
        ring.data[:] = 1.0
        self.average = ring.multiply(1.0 / ring.sum(1)).tocsr()
        self.columns, self.rows = grid["nu"], np.asarray(grid["rows"])

        self.plates = self._plates(np.random.default_rng(77))
        self.pleats = [self._pleat(np.random.default_rng(40 + k), wave) for k, (wave, *_) in enumerate(PLEATS)]
        self.depth = np.interp(self.h, [0.50, shot.HEM_FROM, shot.H_STR, shot.BAG_H], [1.0, 0.95, 0.80, 1.25])

        # the hem's inner layer and the tape between the layers reuse the film's points
        low, high = self.corners[..., 1].min(1), self.corners[..., 1].max(1)
        self.hem = np.flatnonzero(low > shot.HEM_FROM - 1e-6)
        s = self.corners[..., 0].mean(1) % WIDTH
        outside = np.abs(s[:, None] - CENTRES).min(1) > TAPE_GAP
        self.tape = np.flatnonzero((low > TAPE_ROWS[0] - 4e-4) & (high < TAPE_ROWS[1] + 4e-4) & outside)
        self.ends = self._tape_ends(WIDTH / (self.columns * 2 ** (levels + 1)))

    def _pleat(self, rng, wave):
        """Over the film: a signed pleat profile (-1..1, uneven widths and depths, a slight wander with height) and the
        shortening at which each pleat opens."""
        n = round(WIDTH / wave)
        width = rng.uniform(0.55, 1.45, n)
        edge = np.r_[0.0, np.cumsum(width)] / width.sum() * WIDTH
        wander = sum(a * np.sin(2 * np.pi * (k * self.s / WIDTH + p) + q * self.h)
                     for a, k, p, q in zip((0.13, 0.10, 0.07), (3, 8, 15), rng.random(3), rng.uniform(20, 70, 3)))
        phase = np.interp(self.s, edge, np.arange(n + 1)) + wander
        # a little slack folds in a few places only; the more is gathered, the more pleats share it
        depth, onset = rng.uniform(0.55, 1.1, n), rng.permutation(n) / n * 0.42
        k, part = np.floor(phase).astype(int) % n, phase % 1
        near = np.where(part < 0.5, k - 1, k + 1) % n
        blend = 0.5 * (1 - smoothstep(np.minimum(part, 1 - part) / 0.25))
        depth, onset = (x[k] * (1 - blend) + x[near] * blend for x in (depth, onset))
        return depth * np.arcsin(0.98 * np.sin(2 * np.pi * phase)) / np.arcsin(0.98), onset

    def _plates(self, rng):
        """Flat plates between sharp ridges, as in crumpled film: random heights joined by plane triangles (about -1..1)."""
        out = np.zeros(len(self.s))
        for size, gain in ((0.017, 1.0), (0.0085, 0.5)):
            n = int(WIDTH * (shot.BAG_H + 4 * size) / size ** 2)
            at = rng.random((n, 2)) * [WIDTH, shot.BAG_H + 4 * size] - [0, 2 * size]
            around = np.concatenate([at + [k * WIDTH, 0] for k in (-1, 0, 1)])
            out += gain * LinearNDInterpolator(around, np.tile(rng.uniform(-1, 1, n), 3), fill_value=0.0)(self.s, self.h)
        return out

    def _tape_ends(self, pitch):
        """For each face and side of the notch: the film points, low to high, of the column where the tape leaves the hem."""
        column = np.round(self.s / pitch).astype(int) % round(WIDTH / pitch)
        rows = (self.h > TAPE_ROWS[0] - 4e-4) & (self.h < TAPE_ROWS[1] + 4e-4)
        ends = {}
        for face, centre in enumerate(CENTRES):
            for side in (-1, 1):
                pick = np.flatnonzero(rows & (column == round((centre + side * TAPE_GAP) / pitch)))
                ends[face, side] = pick[np.argsort(self.h[pick])]
        return ends

    def _creases_below(self, missing):
        """A gather sends creases down into the flat film under it; they die out over 60 mm."""
        first = len(missing) - self.columns * (len(self.rows) - 1)         # the welded bottom row is shorter
        field = missing[first:].reshape(-1, self.columns).copy()
        for j in range(len(field) - 2, -1, -1):
            field[j] = np.maximum(field[j], field[j + 1] * np.exp(-(self.rows[j + 2] - self.rows[j + 1]) / 0.060))
        return np.r_[missing[:first], field.ravel()]

    def _over_film(self, values):
        """Coarse-triangle values averaged over the solver's particles."""
        per_base = values.reshape(-1, self.to_particles.shape[1]).mean(0)        # children follow their base triangle
        return self.average @ (self.average @ (self.to_particles @ per_base))

    def _relief(self, smooth):
        """Height of the folds over the smooth film, from its length and area lost against the flat bag."""
        a, b, c = (smooth[self.coarse[:, k]] for k in range(3))
        along = (b - a) * self.ds[:, :1] + (c - a) * self.ds[:, 1:]
        up = (b - a) * self.dh[:, :1] + (c - a) * self.dh[:, 1:]
        stretch = self._over_film(np.linalg.norm(along, axis=1))
        area = self._over_film(np.linalg.norm(np.cross(along, up), axis=1))
        missing = np.sqrt(np.clip(0.985 ** 2 - stretch ** 2, 0.0, 1.0))
        missing, tail, stretch = (self.spread @ x for x in (missing, self._creases_below(missing), stretch))
        crumpled = self.spread @ np.sqrt(np.clip(0.98 ** 2 - area ** 2, 0.0, 1.0))
        relief = CRUMPLE * crumpled * self.plates * (1 - fade(self.h, (0.545, 0.560)))
        for (wave, fade_in, fade_out, cap), (profile, onset) in zip(PLEATS, self.pleats):
            weight = fade(self.h, fade_in) * (1 - fade(self.h, fade_out) if fade_out else 1.0)
            share = smoothstep((1.0 - stretch - onset + 0.03) / 0.10)
            size = 0.21 * wave * missing * share * (1.0 + 0.5 * smoothstep(stretch / 0.8)) + 0.045 * wave * tail
            relief += weight * profile * self.depth * cap * np.tanh(size / cap)
        return relief

    def __iter__(self):
        for frame, particles in enumerate(self.film):
            clock = wp.array([frame / self.fps], dtype=float, device=self.device)
            local = wp.array((particles - shot.BIN_C).astype(np.float32), dtype=wp.vec3, device=self.device)
            smooth = self.mesh.update(local, 0, clock).numpy().astype(float)
            points = self.refine @ smooth
            normals = vertex_normals(points, self.incidence, self.triangles)
            points = self.mesh.clear(points + self._relief(smooth)[:, None] * normals - shot.BIN_C, clock)
            yield points, vertex_normals(points, self.incidence, self.triangles)


def ridges(wave):
    """A zigzag of unit height and period."""
    return 4 * np.abs(wave - np.floor(wave + 0.5)) - 1


class Tape:
    """One free leg of the drawstring: a flat tape bunched into lengthwise folds between the hem and the fingers."""

    ALONG, ACROSS = 72, 21

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.t, self.v = np.linspace(0, 1, self.ALONG), np.linspace(-1, 1, self.ACROSS)
        self.twist = np.radians(rng.uniform(18, 34) * rng.choice([-1, 1]))
        self.phase, self.wobble = rng.random(), rng.uniform(0, 6, 4)
        self.faces = grid_faces(self.ALONG, self.ACROSS)[:, ::-1]
        t, v = np.meshgrid(self.t * 0.5 + rng.random(), (self.v + 1) / 2, indexing="ij")
        self.uv = np.c_[t.ravel(), v.ravel()]

    def part(self, end, inward, knot, length, bow) -> Part:
        """end: the tape's edge in the hem (rows, 3); inward: the direction it leaves the hem; knot: the pinch;
        length: the leg's recorded rest length; bow: the side a slack leg bends to."""
        rows = np.linspace(0, len(end) - 1, self.ACROSS)
        start = np.stack([np.interp(rows, np.arange(len(end)), x) for x in end.T], 1)
        a, t = start.mean(0), self.t[:, None]
        chord = np.linalg.norm(knot - a)
        axis = (knot - a) / chord
        slack = chord * np.sqrt(0.375 * max(length / chord - 1.0, 0.0))
        centre = a + (knot - a) * t + 4 * slack * t * (1 - t) * unit(bow - axis * (bow @ axis))
        centre += min(0.010, 0.2 * chord) * (inward - axis * (inward @ axis)) * (4 * t * (1 - t) ** 3)

        across, frames = start[-1] - start[0], []
        for angle, d in zip(self.twist * smoothstep(self.t), unit(np.gradient(centre, axis=0))):
            across = unit(across - d * (across @ d))
            flat = np.cross(d, across)
            frames.append((np.cos(angle) * across + np.sin(angle) * flat, np.cos(angle) * flat - np.sin(angle) * across))
        across, flat = np.array(frames).transpose(1, 0, 2)

        # what the tape loses in width goes into two and a half folds
        folds = 2.5
        width = TAPE_WIDTH * (1 - 0.48 * smoothstep(self.t / 0.75)) * (1 + 0.05 * np.sin(9 * self.t + self.wobble[0]))
        depth = np.sqrt(np.clip(TAPE_WIDTH ** 2 - width ** 2, 0, None)) / (4 * folds)
        ridge = ridges(self.v * folds / 2 + (0.10 * np.sin(5.0 * self.t + self.wobble[1]) + self.phase)[:, None])
        ridge = ridge * (1 - 0.18 * np.abs(ridge))
        side = self.v + 0.10 * np.sin(np.pi * self.v) * np.sin(7 * self.t + self.wobble[2])[:, None]
        points = (centre[:, None] + (0.5 * width[:, None] * side)[..., None] * across[:, None]
                  + (depth[:, None] * ridge)[..., None] * flat[:, None])
        points += (1 - smoothstep(self.t / 0.22))[:, None, None] * (start - a - points[0] + centre[0])   # meets the hem's edge
        normals = unit(np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1)))
        return Part(points.reshape(-1, 3), self.faces, normals.reshape(-1, 3), self.uv)


def pinched_fold() -> Part:
    """The folded tape between the pads: the recorded 8 mm bead, creased inwards."""
    bead = trimesh.creation.icosphere(subdivisions=4, radius=0.0042)
    x = np.asarray(bead.vertices)
    groove = 0.5 + 0.5 * np.cos(5 * np.arctan2(x[:, 1], x[:, 2]) + 260 * x[:, 0])
    return creased(x * (1 - 0.17 * groove)[:, None] * [1.15, 1.0, 1.0], bead.faces, 180.0)


def loop_end(seed) -> Part:
    """The end of the pulled loop past the pinch (x points along the pull): a short crumpled bight of the bunched tape."""
    rng = np.random.default_rng(300 + seed)
    a, v = np.linspace(0, 1, 49), np.linspace(-1, 1, 15)
    swing = np.sin(np.pi * a)
    centre = np.stack([0.0125 * rng.uniform(0.9, 1.1) * swing ** 0.8, 0.0052 * np.sin(2 * np.pi * a) * (0.6 + 0.4 * swing),
                       -0.0030 * swing ** 2], 1)
    tangent = unit(np.gradient(centre, axis=0))
    across = np.array([0.10, 0.25, 1.0]) + 0.35 * np.sin(2 * np.pi * a + rng.uniform(0, 6))[:, None] * np.array([0.0, 1.0, 0.0])
    across = unit(across - tangent * np.einsum("ij,ij->i", across, tangent)[:, None])
    width = 0.0062 + 0.0030 * swing
    ridge = 0.0011 * ridges(v * 1.5 + 0.2 * np.sin(6 * a + rng.uniform(0, 6))[:, None])
    points = (centre[:, None] + (0.5 * width[:, None] * v)[..., None] * across[:, None]
              + ridge[..., None] * np.cross(tangent, across)[:, None])
    return creased(points.reshape(-1, 3), grid_faces(len(a), len(v))[:, ::-1], 180.0)


def round_bin(vertices, faces, sections=96):
    """The bin's outside and inside. Its flat sections are drawn as the circle their corners lie on; the texture runs once
    round and once up."""
    for _ in range(2):
        vertices, faces = trimesh.remesh.subdivide(vertices, faces)
    x = vertices - shot.BIN_C
    half = np.pi / sections
    offset = np.mod(np.arctan2(x[:, 1], x[:, 0]), 2 * half) - half
    x[:, :2] *= (np.cos(offset) / np.cos(half))[:, None]
    part = creased(x, faces, 40.0)
    turn = (np.arctan2(part.v[:, 1], part.v[:, 0]) / (2 * np.pi)).reshape(-1, 3)
    turn = np.where(turn - turn.min(1, keepdims=True) > 0.5, turn - 1.0, turn)                 # keep the seam's triangles whole
    part = part._replace(uv=np.c_[turn.ravel(), (part.v[:, 2] - part.v[:, 2].min()) / np.ptp(part.v[:, 2])])
    outward = np.einsum("ij,ij->i", *(a.reshape(-1, 3, 3).mean(1)[:, :2] for a in (part.n, part.v)))
    return [part._replace(f=part.f[pick]).moved(shot.BIN_C) for pick in (outward >= -0.02, outward < -0.02)]
