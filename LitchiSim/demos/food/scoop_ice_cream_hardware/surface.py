"""Display surface of the recorded tray particles.

The recorded positions are the only motion input. Everything here is a reconstruction of the free surface:
no particle is moved, added or removed.
"""

from types import SimpleNamespace

import numpy as np
from scipy.fft import irfftn, rfftn
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from demos.food.scoop_ice_cream.geometry import bowl_depth, bowl_radius

from .physics import TrayBed

CELL = 0.0006  # display grid, metres
NOISE_CELL = 0.0005
STILL = 0.00004  # material that moved less than this keeps one shared texture map
CLOSING = 0.0030  # radius of the widest pinhole or gap that is closed, just under one solver cell
BURIED = 0.00045  # depth of the spoon cut below the steel surface
# Directions the texture map can be projected from: faces, edges and corners of a cube, one of each opposite pair.
VIEWS = np.array([v for v in np.ndindex(3, 3, 3) if v > (1, 1, 1)]) - 1.0
VIEWS /= np.linalg.norm(VIEWS, axis=1, keepdims=True)


def bed_height(cfg):
    """Interpolated height of the initial bed, sampled from the generator that filled the tray."""
    sink = SimpleNamespace(add_particles=lambda pos, **_: setattr(sink, "pos", np.asarray(pos)))
    fine = 0.001
    bed = type("FineBed", (TrayBed,), {"pan": cfg["pan"]})
    bed.emit_volume(sink, SimpleNamespace(density=1.0), voxel_size=fine, particles_per_cell=1.0, seed=0)
    low = sink.pos.min(0) - 0.01
    shape = np.ceil((sink.pos.max(0)[:2] + 0.01 - low[:2]) / fine).astype(int)
    top = np.full(shape, -np.inf)
    np.maximum.at(top, tuple(((sink.pos[:, :2] - low[:2]) / fine).astype(int).T), sink.pos[:, 2] + fine / 2)
    nearest = distance_transform_edt(np.isinf(top), return_distances=False, return_indices=True)
    top = gaussian_filter(top[tuple(nearest)], 1.4)
    return lambda xy: map_coordinates(top, ((xy - low[:2]) / fine - 0.5).T, order=1, mode="nearest")


def lattice_weights(rest, cfg):
    """Share of a lattice cell each particle stands for at the free surface and at the tray wall.

    The bed is filled on a 2.4 mm lattice, so whole cells draw terraces on every slope. A partial cell at
    the boundary restores the smooth initial shape and then travels with its particle.
    """
    spacing = cfg["solver"]["voxel_size"] / cfg["solver"]["particles_per_cell"]
    pan = cfg["pan"]
    p = rest - np.asarray(pan["position"])
    above = bed_height(cfg)(rest[:, :2]) - rest[:, 2]
    top = np.where(above < spacing, above / spacing + 0.5, 1.0)
    inset = pan["taper"] * (1 - np.clip(p[:, 2] / pan["height"], 0, 1)) + pan["wall"]
    q = np.abs(p[:, :2]) - (np.asarray(pan["rim_half_extents"]) - inset[:, None] - pan["corner"])
    gap = pan["corner"] - np.linalg.norm(np.maximum(q, 0), axis=1) - np.minimum(q.max(1), 0)
    side = np.where(gap < spacing, gap / spacing + 0.5, 1.0)
    return np.clip(top, 0.5, 1.5) * np.clip(side, 0.5, 1.6)


def crumb_noise(seed=5, n=192):
    """Periodic volume of rounded crumbs and air pockets with unit deviation."""
    x = rfftn(np.random.default_rng(seed).standard_normal((n, n, n), dtype=np.float32), workers=4)
    f = np.fft.fftfreq(n)
    k = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + np.fft.rfftfreq(n)[None, None] ** 2)
    bands = np.zeros((n, n, n), np.float32)
    for wavelength, share in ((6.0, 0.60), (10.0, 0.65), (20.0, 0.40)):  # cells of NOISE_CELL
        band = irfftn(x * np.exp(-(((k * wavelength - 1) / 0.45) ** 2)), s=(n, n, n), workers=4)
        bands += share * band / band.std()
    bands /= bands.std()
    return bands - 1.3 * np.maximum(-bands - 0.9, 0)  # the lowest spots open into air pockets


def particle_frames(ids, points, rest, tree, spacing):
    """Rotation back to the rest shape around each particle, and how far an affine fit misses its neighbours."""
    distance, near = tree.query(points[ids], k=15, workers=-1)
    w = np.exp(-((distance / (1.3 * spacing)) ** 2))
    w /= w.sum(1, keepdims=True)
    x, X = points[near] - points[ids, None], rest[near] - rest[ids, None]
    M = np.einsum("ij,ija,ijb->iab", w, x, x) + 0.04 * spacing**2 * np.eye(3)
    A = np.linalg.solve(M, np.einsum("ij,ija,ijb->iab", w, x, X - x)) + np.eye(3)
    miss = np.sqrt(np.einsum("ij,ij->i", w, ((X - x @ A) ** 2).sum(2))) / spacing
    u, _, vt = np.linalg.svd(A)
    u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
    return u @ vt, miss


def shell_distance(local, spoon):
    """Approximate signed distance to the bowl's steel sheet in the spoon frame, negative inside."""
    u = bowl_radius(local, spoon)
    inner = -bowl_depth(spoon, np.minimum(u, 1.0))
    slope = 2 * spoon["bowl_depth"] * np.minimum(u, 1.0) / spoon["bowl_half_width"]
    sheet = np.maximum(local[:, 2] - inner, inner - spoon["thickness"] - local[:, 2]) / np.hypot(1.0, slope)
    side = (u - 1.0) * spoon["bowl_half_width"]
    return np.where(u < 1.0, np.maximum(sheet, side), np.hypot(np.maximum(sheet, 0), side))


class TraySurface:
    """Extract one surface per recorded frame, with texture coordinates carried by the particles."""

    def __init__(self, rest, cfg):
        self.rest, self.cfg = rest.astype(float), cfg
        self.spacing = cfg["solver"]["voxel_size"] / cfg["solver"]["particles_per_cell"]
        self.weight = lattice_weights(self.rest, cfg)
        self.noise = crumb_noise()
        self.hidden = cfg["pan"]["position"][2] + 0.4 * cfg["pan"]["fill"]

    def __call__(self, points, tool):
        points = points.astype(float)
        # Cells sit on one fixed world grid, so resting material keeps identical vertices in every frame.
        low = np.floor(points.min(0) / CELL).astype(int) - 14
        shape = np.ceil(points.max(0) / CELL).astype(int) + 15 - low
        field = self.fill(points / CELL - low, shape)
        self.close_gaps(field, low, points, tool)
        self.cut_spoon(field, low, tool)
        v, f, _, _ = marching_cubes(field, 0.0)
        v = (v + low) * CELL
        f = f[:, ::-1] if np.einsum("ij,ij->", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) < 0 else f
        n = normals(v, f)
        f = f[v[f, 2].mean(1) > self.hidden]  # below this the material only faces the tray
        used, f = np.unique(f, return_inverse=True)
        v, n, f = v[used], n[used], f.reshape(-1, 3)

        tree = cKDTree(points)
        distance, near = tree.query(v, k=5, workers=-1)
        _, owner = tree.query(v[f].mean(1), workers=-1)
        ids = np.unique(np.r_[near.ravel(), owner])
        turn, miss = particle_frames(ids, points, self.rest, tree, self.spacing)
        near, owner = np.searchsorted(ids, near), np.searchsorted(ids, owner)
        x, X = points[ids], self.rest[ids]
        still = (np.linalg.norm(X - x, axis=1) < STILL) & (np.abs(turn - np.eye(3)).max((1, 2)) < 0.02)
        X[still], turn[still] = x[still], np.eye(3)

        w = np.exp(-(distance**2 - distance[:, :1] ** 2) / (0.6 * self.spacing) ** 2)
        w /= w.sum(1, keepdims=True)
        # Only broken material gets crumbs. On a whole face they catch the low light and read as wool.
        torn = np.einsum("ij,ij->i", w, np.clip((miss - 0.10) / 0.35, 0, 1)[near])
        local = (v - tool[:3, 3]) @ tool[:3, :3]
        free = np.clip(shell_distance(local, self.cfg["spoon"]) / 0.0012, 0, 1)
        at = X[near] + np.einsum("ija,ijab->ijb", v[:, None] - x[near], turn[near])
        grain = map_coordinates(self.noise, at.reshape(-1, 3).T / NOISE_CELL, order=1, mode="grid-wrap")
        grain = np.einsum("ij,ij->i", w, grain.reshape(w.shape))
        v = v + n * (grain * 0.00026 * torn * free)[:, None]
        return carried(v, f, normals(v, f), x, X, turn, np.where(still, 0, np.arange(len(ids)) + 1), owner)

    def fill(self, cell, shape):
        """Particle density on the grid, zero at the free surface and positive inside."""
        density = np.zeros(shape, np.float32)
        base = np.floor(cell).astype(int)
        part = cell - base
        for corner in np.ndindex(2, 2, 2):
            share = np.prod(np.where(corner, part, 1 - part), axis=1) * self.weight
            np.add.at(density, tuple((base + corner).T), share)
        density *= (self.spacing / CELL) ** 3
        scale = self.spacing / CELL
        near = gaussian_filter(density, 1.02 * scale, mode="constant", truncate=3.5)
        # A wider kernel only wins inside pinholes and slots narrower than the particle spacing can resolve.
        wide = gaussian_filter(density, 1.7 * scale, mode="constant", truncate=3.0)
        return np.maximum(near - 0.5, wide - 0.66)

    def close_gaps(self, field, low, points, tool):
        """Show single particles, and fill gaps and pinholes too narrow for the particles to resolve.

        Loose particles become grains of their own volume. A morphological closing then joins them to their
        neighbours within reach, as the solver does through its grid. Only moved material is touched, and the
        grains fade in with distance from their origin and from the spoon, whose contact line stays smooth.
        """
        travel = np.linalg.norm(points - self.rest, axis=1) / self.spacing
        moved = travel > 0.2
        if not moved.any():
            return
        points, travel, reach = points[moved], travel[moved], CLOSING / CELL
        a = np.maximum(np.floor(points.min(0) / CELL - 2 * reach).astype(int) - low, 0)
        b = np.minimum(np.ceil(points.max(0) / CELL + 2 * reach).astype(int) - low, field.shape)
        box = tuple(slice(*x) for x in zip(a, b))
        cell = points / CELL - low - a
        steel = shell_distance((points - tool[:3, 3]) @ tool[:3, :3], self.cfg["spoon"]) / self.spacing
        size = np.clip(-map_coordinates(field[box], cell.T, order=1) / 0.06, 0, 1)
        size *= np.clip((travel - 0.5) / 1.5, 0, 1) * np.clip(steel - 0.7, 0, 1) * 0.62 * self.spacing / CELL
        solid = field[box] > 0
        ball = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 3, indexing="ij"), -1).reshape(-1, 3)
        cell, size = cell[size > 0.5, None], size[size > 0.5, None]
        at = np.rint(cell).astype(int) + ball
        solid[tuple(at[np.linalg.norm(at - cell, axis=2) < size].T)] = True
        grown = distance_transform_edt(~solid) < reach
        closed = (distance_transform_edt(grown) - reach - 0.4) * 0.4 * CELL / self.spacing
        extra = np.maximum(np.minimum(closed, 0.25) - np.maximum(field[box], -0.5), 0)
        field[box] += gaussian_filter(extra, 1.0)

    def cut_spoon(self, field, low, tool):
        """Part the material inside the steel sheet, which the density kernel would otherwise bridge.

        The cut stays below the steel's own surface. The visible contact line is then where the smooth ice
        cream meets the spoon mesh, resolved by the renderer and not by this grid.
        """
        spoon = self.cfg["spoon"]
        reach = spoon["bowl_half_length"] + 0.004
        a = np.maximum(np.floor((tool[:3, 3] - reach) / CELL).astype(int) - low, 0)
        b = np.minimum(np.ceil((tool[:3, 3] + reach) / CELL).astype(int) - low, field.shape)
        if (b <= a).any():
            return
        box = tuple(slice(*x) for x in zip(a, b))
        grid = np.stack(np.meshgrid(*(np.arange(*x) for x in zip(a, b)), indexing="ij"), -1).reshape(-1, 3)
        local = ((grid + low) * CELL - tool[:3, 3]) @ tool[:3, :3]
        clear = (shell_distance(local, spoon) + BURIED) / (2.6 * self.spacing)
        field[box] = np.minimum(field[box], clear.reshape(field[box].shape))


def carried(v, f, n, x, X, turn, patch, owner):
    """Texture coordinates that ride on the particle nearest to each face.

    Every particle carries a rigid piece of the map, so sheared material keeps round grain instead of drawing it
    into hairs. Resting particles share patch 0. Each piece is projected along the one of VIEWS nearest to its
    surface normal, so slopes do not stretch it either. Vertices between two pieces are repeated, one copy for each.
    """
    normal = np.stack([np.bincount(owner, n[f].sum(1)[:, k], len(x)) for k in range(3)], 1)
    view = np.abs(np.einsum("ia,iab->ib", normal, turn) @ VIEWS.T).argmax(1)
    code = (patch * len(VIEWS) + view)[owner]
    key, first, f = np.unique(f * (code.max() + 1) + code[:, None], return_index=True, return_inverse=True)
    vertex, particle = key // (code.max() + 1), owner[first // 3]
    rest = X[particle] + np.einsum("ia,iab->ib", v[vertex] - x[particle], turn[particle])
    side = np.cross(VIEWS, np.roll(np.abs(VIEWS), 1, axis=1) + [0.1, 0.2, 0.4])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    axes = np.stack([side, np.cross(VIEWS, side)], 2)[view[particle]]
    return v[vertex], f.reshape(-1, 3), n[vertex], np.einsum("ia,iab->ib", rest, axes)


def normals(v, f):
    flat = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.stack([np.bincount(f.ravel(), np.repeat(flat[:, k], 3), len(v)) for k in range(3)], 1)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
