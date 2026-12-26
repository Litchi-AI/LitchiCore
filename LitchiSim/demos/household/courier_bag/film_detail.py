"""Surface detail of the drawn bag: the creases of a handled mailer, its maps, the torn perforation, the waybill's paper."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter
from scipy.spatial import cKDTree

from litchisim.render.finish import save_map
from litchisim.render.ovrtx.solids import grid_faces, smoothstep, unit

from .props import save_normals

PX_M = 4800.0            # crease field, pixels per metre
# facets of a crumpled sheet: (spacing m, height sd m, elongation, direction rad), piecewise linear between ridges
COARSE = ((0.060, 1.5e-3, 2.2, 0.7), (0.048, 1.3e-3, 2.4, -0.9))
FINE = ((0.021, 8.5e-4, 2.0, 1.2), (0.018, 7.5e-4, 2.1, -0.3), (0.008, 2.6e-4, 1.6, 0.4))


def resized(a, shape):
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize(shape[::-1], Image.BICUBIC))


def facets(x, y, spacing, sd, stretch, angle, rng):
    c, s = np.cos(angle), np.sin(angle)
    a, b = (x * c + y * s) / stretch, -x * s + y * c
    axes = (np.arange(k.min() - 2 * spacing, k.max() + 2 * spacing, spacing) for k in (a, b))
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
    grid = grid + rng.uniform(-0.45, 0.45, grid.shape) * spacing
    return LinearNDInterpolator(grid, rng.normal(0.0, sd, len(grid)), fill_value=0.0)(a, b)


def noise1d(x, scale, rng):
    """Smooth unit-variance noise along x (m) with features of about ``scale``."""
    n = int(np.ptp(x) / scale) + 6
    knots = gaussian_filter1d(rng.normal(size=n), 0.5)
    return np.interp((x - x.min()) / scale + 2, np.arange(n), knots / max(knots.std(), 1e-6))


def crease_field(width, height, line, label):
    """The relief of the whole pattern in metres (image rows from the top down) and its coarse part, which displaces the
    display mesh. ``label`` (x, y) is 1 under the waybill."""
    rng = np.random.default_rng(5)
    h, w = int(round(height * PX_M)), int(round(width * PX_M))
    x, y = np.meshgrid((np.arange(w) + 0.5) / PX_M, height - (np.arange(h) + 0.5) / PX_M)
    coarse, fine = (sum(facets(x, y, *f, rng) for f in scale) for scale in (COARSE, FINE))
    handled = gaussian_filter(rng.normal(size=(h // 96 + 2, w // 96 + 2)), 1.2)       # patches, some harder than others
    fine = 1.3 * fine * np.clip(1.0 + 0.45 * resized(handled / handled.std(), (h, w)), 0.35, 2.0)
    # the side and bottom seals shrink: short puckers run in from them; the bag was sold folded once across
    side = np.minimum(x, width - x)
    fine += 5e-4 * np.exp(-side / 0.014) * noise1d(y[:, 0], 0.0055, rng)[:, None]
    fine += 4e-4 * np.exp(-y / 0.014) * noise1d(x[0], 0.006, rng)
    fine += 6e-4 * np.exp(-np.abs(y - 0.5 * line) / 0.0035)
    fine += 1.2e-4 * np.exp(-((np.minimum(side, y) - 0.0095) / 5e-4) ** 2)            # the seal's inner edge
    # the strip is a glued laminate, the waybill stiffens what it covers
    stiff = np.where(y > line, 0.75, 1.0) * (1.0 - 0.65 * label(np.dstack([x, y]), 0.004))
    coarse, fine = coarse * stiff, gaussian_filter(fine * stiff, 3e-4 * PX_M)
    return coarse + fine, gaussian_filter(coarse, 0.003 * PX_M)


def film_maps(work, ink, wear, relief, coarse, grey):
    """Albedo, roughness and normal maps of the printed outside."""
    ridge = np.abs(gaussian_filter(relief, 4e-4 * PX_M) - gaussian_filter(relief, 1.7e-3 * PX_M))
    white = np.clip(resized(ridge / 2.5e-4, ink.shape[:2]), 0.0, 1.0) ** 1.5          # PE whitens a little along hard creases
    wear = resized(wear, ink.shape[:2])
    base = np.asarray(grey) * (0.93 + 0.14 * wear)[..., None]
    base = base + (0.90 - base) * (0.22 * white)[..., None]
    cover = ink[..., 3:] * (1.0 - 0.35 * white[..., None])                            # and the print cracks there
    rough = 0.23 + 0.20 * (wear - 0.5) + 0.10 * white + 0.10 * ink[..., 3]
    return dict(albedo=save_map(work / "film_albedo.png", base * (1 - cover) + ink[..., :3] * cover),
                roughness=save_map(work / "film_roughness.png", np.clip(rough, 0.16, 0.8)),
                normal=save_normals(work / "film_normal.png", relief - coarse, PX_M))


class TornEdge:
    """The perforation band of one layer (a panel's edge and the strip's, 5 mm apart in the pattern) as two fringes.

    The fringes meet along a ragged line and stretch with the recorded gap while a column holds; once it has broken
    (between two ties the break time is interpolated, so the front runs smoothly) each fringe springs back and curls.
    Rows run from the edge to the ragged end. ``st`` picks the look: u, and 0..0.5 for film at rest, 0.5..1 stretched."""

    ROWS = 5

    def __init__(self, u_panel, u_strip, tie_u, broke_t, cell, width, seed):
        rng = np.random.default_rng(seed)
        self.u_panel, self.u_strip, self.width, self.cell = u_panel, u_strip, width, cell
        start, end = max(u_panel[0], u_strip[0]), min(u_panel[-1], u_strip[-1])
        n = int(round((end - start) / 6e-4)) + 1
        self.x = np.linspace(start, end, n)
        order = np.argsort(tie_u)
        tie_u, broke_t = tie_u[order], np.maximum.accumulate(broke_t[order])
        self.t_break = np.interp(self.x, tie_u, broke_t)
        self.t_break[self.x < tie_u[0] - 0.002] = -1.0           # die-cut beside the tab, open from the start
        self.cut = self.t_break < 0.0
        ragged = 0.0004 * noise1d(self.x, 0.0032, rng) + 0.0003 * noise1d(self.x, 0.0012, rng)
        split = np.where(self.cut, 0.5 * cell, np.clip(0.5 * cell + ragged, 0.0012, cell - 0.0012))
        # the ligaments between the slits (2.5 mm apart) draw out into threads before they part
        threads = np.zeros(n)
        for c in np.arange(start, end, 0.0025) + rng.normal(0, 3e-4, int(np.ceil((end - start) / 0.0025))):
            threads += (rng.random() < 0.55) * rng.uniform(0.0008, 0.0042) * np.exp(-((self.x - c) / 3.2e-4) ** 2)
        threads[self.cut] = 0.0
        side = rng.random(n // 4 + 1).repeat(4)[:n] > 0.5
        self.length = split + threads * side, cell - split + threads * ~side
        self.split = split / cell
        calm = np.where(self.cut, 0.2, 1.0)
        self.ruffle = [0.0008 * noise1d(self.x, 0.006, rng) * calm for _ in range(2)]                  # m, out of plane
        self.curl = [np.clip(0.6 + 0.4 * noise1d(self.x, 0.011, rng), -0.2, 1.4) * k * calm for k in (1.0, 0.3)]     # rad

    def resampled(self, values, u):
        return np.stack([np.interp(self.x, u, column) for column in values.T], axis=1)

    def free(self, t):
        """Per column 0 while it holds, 1 once the broken edge has sprung back."""
        return 1.0 - np.exp(-np.maximum(t - self.t_break, 0.0) / 0.05)

    def off(self, points, sheet):
        """A fringe drawn in towards its edge where a folded edge would lay it over its own ``sheet`` (triangles)."""
        rows = points.reshape(self.ROWS, -1, 3)
        edge, end = rows[0], rows[-1]
        near = cKDTree(np.concatenate([sheet, sheet.mean(axis=1, keepdims=True), 0.5 * (sheet + np.roll(sheet, 1, axis=1))],
                                      axis=1).reshape(-1, 3)).query(end, workers=-1)[0]
        keep = smoothstep((near / np.maximum(np.linalg.norm(end - edge, axis=1), 1e-4) - 0.45) / 0.35)
        return (edge + (rows - edge) * gaussian_filter(keep, 2)[None, :, None]).reshape(-1, 3)

    def frame(self, t, panel, d_panel, n_panel, strip, d_strip, n_strip):
        """The two (points, st) fringes at time t; ``d`` the in-sheet directions out of each piece, ``n`` its outside."""
        ends = ([self.resampled(a, self.u_panel) for a in (panel, d_panel, n_panel)],
                [self.resampled(a, self.u_strip) for a in (strip, d_strip, n_strip)])
        across = ends[1][0] - ends[0][0]
        stretch = np.linalg.norm(across, axis=1) / self.cell
        meet = ends[0][0] + across * self.split[:, None]
        free = self.free(t)[:, None]
        drawn = np.where(self.cut, 0.0, np.where(t >= self.t_break, 1.0, smoothstep((stretch - 1.15) / 0.5)))
        left = np.where(self.cut, 1.0 - 0.75 * smoothstep((stretch - 1.5) / 1.5), 1.0)      # the die cut shows clean once open
        out = []
        for (edge, d, n), length, ruffle, curl in zip(ends, self.length, self.ruffle, self.curl):
            points, st = [], []
            for s in np.linspace(0.0, 1.0, self.ROWS):
                held, turn = edge + (meet - edge) * s, curl * s
                along = left * length * s * np.sinc(turn / np.pi)
                loose = edge + (along * np.cos(0.5 * turn))[:, None] * d + (
                    along * np.sin(0.5 * turn) + left * ruffle * s ** 2)[:, None] * n
                points.append(held + (loose - held) * free)
                st.append(np.c_[self.x / self.width, 0.02 + 0.46 * s + 0.5 * drawn])
            out.append((np.concatenate(points), np.concatenate(st)))
        return out


def fringe_maps(work, outside, inside):
    """Albedo of the fringes: v 0..0.5 at rest with the slit marks at the ragged end, 0.5..1 drawn out and whitened."""
    rng = np.random.default_rng(8)
    h, w = 256, 2400
    v = (1.0 - (np.arange(h) + 0.5) / h)[:, None]
    x = (np.arange(w) + 0.5) / 8.0                               # mm
    s = (v % 0.5) * 2.0
    streak = gaussian_filter(rng.normal(size=(h, w)), (30, 0.8))
    drawn = (v > 0.5) * smoothstep((s - 0.3) / 0.7) * np.clip(0.85 + 2.0 * streak, 0.45, 1.0)
    slit = (v <= 0.5) * (s > 0.88) * (x % 2.5 < 1.5)
    maps = []
    for name, colour, pale in (("outside", outside, 0.80), ("inside", inside, 0.46)):
        a = np.asarray(colour) + (pale - np.asarray(colour)) * drawn[..., None]
        maps.append(save_map(work / f"fringe_{name}.png", np.where(slit[..., None], 0.55 * np.asarray(colour), a)))
    return maps


class Label:
    """A paper label glued on a display piece: its own grid carried by the piece, a hair above it, one corner lifting.
    Paper is stiffer than film: it follows the film smoothed over 4 mm, pushed out where that would cut into it."""

    STEP = 0.00125

    def __init__(self, uv, triangles, centre, size, angle):
        nx, ny = (int(round(s / self.STEP)) + 1 for s in size)
        self.grid, self.faces = (ny, nx), grid_faces(ny, nx)
        self.st = np.dstack(np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny))).reshape(-1, 2)
        local = (self.st - 0.5) * size
        c, s = np.cos(angle), np.sin(angle)
        self.carried = barycentric(uv, triangles, centre + local @ np.array([[c, s], [-s, c]]))
        edge = (np.minimum(self.st, 1 - self.st) * size).min(axis=1)
        corner = np.hypot(self.st[:, 0] * size[0], (1 - self.st[:, 1]) * size[1])
        wave = np.interp(np.arctan2(local[:, 1], local[:, 0]), np.linspace(-np.pi, np.pi, 24),
                         np.random.default_rng(2).uniform(0, 1, 24))
        self.lift = 4e-4 + 5e-4 * wave * np.exp(-edge / 0.003) + 0.0045 * smoothstep(1 - corner / 0.024) ** 1.5

    def _smooth(self, values):
        sigma = 0.004 / self.STEP
        return gaussian_filter(values.reshape(*self.grid, 3), (sigma, sigma, 0), mode="nearest").reshape(-1, 3)

    def frame(self, points, normals):
        film, n = self.carried @ points, unit(self._smooth(self.carried @ normals))
        base = np.c_[np.ones(len(film)), self.st, self.st.prod(axis=1)]
        flat = base @ np.linalg.lstsq(base, film, rcond=None)[0]
        paper = flat + self._smooth(film - flat)
        cut = np.maximum(((film - paper) * n).sum(1), 0.0).reshape(self.grid)
        push = np.maximum(gaussian_filter(maximum_filter(cut, 5), 1.5), cut).ravel()
        return paper + (push + self.lift)[:, None] * n


def barycentric(uv, triangles, points):
    """Sparse map from mesh vertices to points given in the mesh's flat coordinates."""
    near = cKDTree(uv[triangles].mean(axis=1)).query(points, k=12)[1]
    a, b, c = np.moveaxis(uv[triangles[near]], 2, 0)
    cross = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    p, area = points[:, None] - a, cross(b - a, c - a)
    second, third = cross(p, c - a) / area, cross(b - a, p) / area
    weights = np.stack([1 - second - third, second, third], axis=-1)
    row = np.arange(len(points))
    best = weights.min(axis=-1).argmax(axis=1)
    weights = np.clip(weights[row, best], 0, 1)
    weights /= weights.sum(axis=1, keepdims=True)
    return sparse.csr_matrix((weights.ravel(), (row.repeat(3), triangles[near[row, best]].ravel())), shape=(len(points), len(uv)))
