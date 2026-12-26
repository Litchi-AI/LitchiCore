"""A grey/black co-ex PE courier bag (快递袋) held up by two Sharpa Wave hands and torn open along its perforated line.

Film: the strip calibration's model (tools/strip.py), the trash bag's Newton 1.7 VBD construction: a spring on every
mesh edge carrying E h, soft in compression, a negligible membrane with the true out-of-plane Hessian, dihedral
bending, self-contact, air drag.

Pattern (flat film coordinates u across, v along the bag, metres; bag_pattern):
- 0 front body and 1 back body, v in [0, L], sharing their side and bottom edge nodes (the heat seals);
- 2 the top strip, v in [L + cell, H]: the sealed top of the bag (both layers and the glued flap) as one laminate sheet,
  ``strip_layers`` times as stiff in tension and as heavy as the film, that cubed in bending.
L is the perforation: the strip's empty seam band, one cell, crossed by tie springs (tools/strip.py's irreversible
cohesive law) from both body layers into the strip at the same columns. The line runs from the notch at u = 0; its
first ``pretorn_m`` is open (the tab). Cells are 1.25 mm at the line and grade to ``coarse_m`` over the body, with a
finer band where the left hand holds the side (rows of graded spacing, Delaunay in the pattern).

Held up (hanging_shape): the pattern in the bag frame (u across, to the robot's left; v up from the bottom seam; n away
from the robot), the notch at -u. The front body is the far panel (+n), the back body the near one, the strip lies
between them above the line. At the start both panels bulge round the T-shirt, each row and column shortened so its
arc length stays the flat pattern's.

T-shirt (soft_shirt): a folded cotton T-shirt as a Newton VBD neo-Hookean tetrahedral block inside the bag, full
thickness in the body, thin folded-back sleeve flaps at the sides, rounded folds at the top and bottom
(shirt_thickness). Its modulus is a folded cotton stack's in-plane one. It touches the film through VBD self-contact on
its surface triangles.

Hands: every authored collision mesh of both Sharpa Waves is a kinematic body with a signed-distance field, posed every
substep from the choreography (its pose at the substep's start and end, so contact friction sees the hand move); the
film touches them over its full surface (vertices, edges and triangles) with an elastomer skin (``hand_margin_m``).
Grips are nothing but that contact: a closed hand's thumb and index pads squeeze the film (the penalty contact's
normal force) and Coulomb friction holds it (VBD's IPC friction, mu the geometric mean of the film's and the pads';
below ``friction_eps_m_s`` of slip it is a stiff stick, above it slides at mu times the squeeze). The left hand
pinches the bag's side through the T-shirt, so the shirt's in-plane stiffness keeps the bag from turning about the
hold; the right hand pinches the tab, later each hand a panel's torn top edge. Nothing attaches the film anywhere.

The run starts with a preroll (frames before 0): the left hand closes on the bag's side (the starting film pushed clear
of every hand solid, as the previz did), gravity off for a few frames while the film relaxes, then ramped in, and the
bag settles into the hand, its swing damped; the robot then measures the tab on the film and the right hand closes on
it there, with a little slack, so the left hand alone carries the bag when the shot starts.

Ties: their reference is the film relaxed weightless round the closed fingers at the start of the preroll; they are
elastic while the bag is let down into the hand (the preroll, unseen), and from the shot's first frame the cohesive law
runs on every tie. The line is a hinge too (``tie_bending_share``) and the strip a 3-layer laminate; the ties' penalty
stiffness is below the film's, so the hanging bag's line gapes about a millimetre without damage.
"""

from dataclasses import dataclass, fields
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import warp as wp

SECTIONS = ("bag", "film", "tie", "shirt", "contact", "solver")


@dataclass(frozen=True)
class BagSpec:
    # bag
    width_m: float = 0.300
    length_m: float = 0.395
    strip_m: float = 0.030           # the strip above the perforation (the sealed top, flap glued over it)
    strip_layers: float = 3.0        # the strip is both panels and the glued flap: a 3-layer laminate
    pretorn_m: float = 0.015         # tab: the line is open over its first 15 mm
    tab_extra_m: float = 0.0         # a die-cut pull tab: the strip's first pretorn_m reaches this far past its edge
    tab_curl_deg: float = 0.0        # the pre-torn tab curls up this much towards its free end, at rest
    fine_m: float = 0.00125
    coarse_m: float = 0.006
    grip_rows: tuple = ((0.300, 0.0025, 0.012),)  # finer bands (v, cell, half width): the left hand's side hold
    gap_m: float = 0.0004            # each panel's offset from the mid-plane at its seams and at the line
    seam_m: float = 0.010            # the heat-sealed side seam at the tab: the two panels fused into one double layer
    tie_skip_p: float = 0.15         # probability that a tie gap is 3 cells instead of 2
    seed: int = 5
    # film
    spring_ke_n_m: float = 12000.0
    spring_kd_n_s_m: float = 0.02
    compression: float = 0.05
    areal_density_kg_m2: float = 0.055
    film_young_pa: float = 2.0e8      # LDPE/LLDPE: E h is the springs' stiffness, E h^3 / 12 (1 - nu^2) the bending
    film_thickness_m: float = 6.0e-5
    film_poisson: float = 0.4
    bending_damping_s: float = 0.14   # bending kd over ke (the trash bag's ratio)
    hinge_scale: float = 1.0          # the discrete hinge constant over D L / A (discrete shells: 1-3; calibrated on
                                      # clamped cantilevers against beam theory, tasks/A1)
    shot_keep: float = 1.0            # velocity kept per substep in the shot: mass-proportional (air-like) damping
    triangle_kd: float = 1.0e-4
    air_drag_kg_m3: float = 0.72
    air_drag_linear_n_s_m3: float = 0.0   # the drag's linear (low-speed, viscous) part
    adaptive_start: bool = False     # AdaptiveVBD's start guess; True made the resting film buzz
    # tie
    tie_ke_n_m: float = 12000.0
    tie_peak_n: float = 0.6
    tie_energy_j: float = 5.0e-4
    edge_stretch: float = 0.04
    tear_strain: float = 0.35
    tie_bending_share: float = 0.4   # the ties' share of the line: the hinge across it bends as that much laminate
    # shirt: a folded cotton T-shirt, neo-Hookean tetrahedra
    shirt_size_m: tuple = (0.210, 0.270, 0.024)   # across u, along v, through n
    shirt_bottom_m: float = 0.030    # its lower edge above the bottom seam at the start
    shirt_clearance_m: float = 0.0012
    shirt_flap: tuple = (0.17, 0.035)  # the folded-back sleeves: thickness fraction at the side edge, flap width
    shirt_cells: tuple = (10, 12, 2)
    shirt_mass_kg: float = 0.17
    shirt_young_pa: float = 1.0e4
    shirt_poisson: float = 0.3
    shirt_damping: float = 1.0e-3
    shirt_radius_m: float = 0.0008
    # contact
    contact_radius_m: float = 0.0003
    contact_ke: float = 2000.0
    contact_kd: float = 1.0e-3
    friction: float = 0.4
    table_box: tuple = (-0.5, 0.85, -0.6, 0.6)  # the table top's x and y extents (m); its top is z = 0
    stand_box: tuple = ()            # one or more boxes: x0, x1, y0, y1, top z, thickness (m), optional yaw (rad)
    holder: tuple = ()               # a holder's boxes in the bag frame: (u0, u1, v0, v1, n0, n1) each (m)
    hand_friction: float = 0.8
    soft_contact_gap_m: float = 0.002
    self_contact: bool = True
    strip_contact: bool = True        # the strip in self-contact with the panels and the T-shirt (not itself)
    self_contact_margin_m: float = 0.0003
    self_contact_gap_m: float = 0.0006
    sdf_resolution: int = 64
    hand_margin_m: float = 0.0005     # the hands' elastomer skin: contact this far off their collision meshes
    friction_eps_m_s: float = 1.0e-4  # VBD's friction smoothing: below this slip speed friction is a stiff stick
    edge_below_m: float = 0.008       # an edge grab closes this far below the panel's torn top edge
    # solver
    fps: float = 24.0
    substeps: int = 32
    iterations: int = 10
    preroll_frames: int = 36
    weightless_frames: int = 6       # preroll frames without gravity: the film relaxes round the closed fingers
    gravity_frames: int = 8          # then gravity ramps in over these frames; the rest of the preroll settles
    settle_keep: float = 0.985       # velocity kept per substep while settling (preroll only)
    clear_m: float = 0.0005          # the starting film is pushed this far clear of the hands
    cuda_graph: bool = True

    @classmethod
    def from_config(cls, cfg, *, animation=False):
        # anim.npz indexes the storyboard mesh even when the physical bag
        # has a different resolution, tab extension or seam geometry.
        storyboard = cfg.get("storyboard") or {}
        shot = cfg.get("shot")
        defaults = storyboard if animation or not shot else shot.get("defaults", {})
        values = {}
        for section in SECTIONS:
            settings = (defaults.get(section) or {}) | (cfg.get(section) or {})
            if animation and section == "bag":
                settings.update(storyboard.get("bag") or {})
            for key, value in settings.items():
                if key in values:
                    raise ValueError(f"{section}.{key} repeats a key")
                values[key] = _tuples(value)
        unknown = sorted(set(values) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown bag settings: {unknown}")
        spec = cls(**values)
        if not all(np.isfinite(x) and x > 0 for x in (spec.tie_peak_n, spec.tie_ke_n_m, spec.tie_energy_j)):
            raise ValueError("Tie peak, stiffness and fracture energy must be finite and positive")
        if 2 * spec.tie_energy_j * spec.tie_ke_n_m <= spec.tie_peak_n ** 2:
            raise ValueError("Tie failure opening must exceed the opening at peak force")
        if spec.substeps < 2 or spec.substeps % 2:
            raise ValueError("substeps must be even (the captured frame swaps two states)")
        if spec.weightless_frames + spec.gravity_frames >= spec.preroll_frames:
            raise ValueError("the preroll must outlast its weightless frames and the gravity ramp")
        return spec

    @property
    def line_v(self):
        return self.length_m - self.strip_m


def _tuples(value):
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _smooth_slope(x):
    inside = (x > 0.0) & (x < 1.0)
    return np.where(inside, 6.0 * x * (1.0 - x), 0.0)


# ---------------------------------------------------------------- pattern

def _rows(v0, v1, anchors, f, fine_len, h_max, slope=0.25):
    """Row positions from v0 to v1: spacing f within fine_len of an anchor, growing linearly up to h_max away.
    anchors: positions, or (position, spacing, fine_len) triples."""
    anchors = [(a, f, fine_len) if np.ndim(a) == 0 else a for a in anchors]

    def h(v):
        return float(min(np.clip(fa + max(0.0, abs(a - v) - la) * slope, fa, h_max) for a, fa, la in anchors))

    rows = [v0]
    while rows[-1] < v1 - 1e-12:
        rows.append(rows[-1] + h(rows[-1]))
    rows = np.array(rows)
    if len(rows) > 2 and (v1 - rows[-2]) < 0.5 * h(rows[-2]):
        rows = np.delete(rows, -2)
    # stretch the rows past the last fine one so the last lands on v1
    rows = v0 + (rows - v0) * (v1 - v0) / (rows[-1] - v0) if abs(rows[-1] - v1) > 1e-12 else rows
    spacing = np.array([h(v) for v in rows])
    return rows, spacing


def bag_pattern(spec):
    """Pieces in the flat pattern (u across, v along, metres), welded where they share seal nodes:
    0 Fb front body (v <= L), 1 Bb back body, 2 Ft the top strip (L + f <= v <= H). L is the perforation, one cell
    below the strip (its empty band); ties cross it in both layers at the same columns. Side seals: Fb/Bb share their
    row ends; the bottom row is shared."""
    W, H, f = spec.width_m, spec.length_m, spec.fine_m
    L = spec.line_v
    rows_b, sp_b = _rows(0.0, L, [L, *spec.grip_rows], f, 0.006, spec.coarse_m)
    rows_t, sp_t = _rows(L + f, H, [L + f], f, 0.006, max(0.003, f))  # the strip's rows (as fine as the line)
    pieces = {"Bb": _rows_points(rows_b, sp_b, W), "Fb": _rows_points(rows_b, sp_b, W),
              "Ft": _rows_points(rows_t, sp_t, W)}
    flip = dict(Bb=True, Fb=False, Ft=False)
    tri_local = {k: _triangulate(v[0], flip[k]) for k, v in pieces.items()}
    if spec.tab_extra_m > 0.0:  # the die-cut tab: rows past the strip's edge over the tab's width, triangulated with it
        uvT, rowT = pieces["Ft"]
        h = float(sp_t[-1])
        n_ext = max(1, int(round(spec.tab_extra_m / h)))
        n_u = max(1, int(round(spec.pretorn_m / h)))
        ext = np.array([(u, H + k * spec.tab_extra_m / n_ext) for k in range(1, n_ext + 1)
                        for u in np.linspace(0.0, spec.pretorn_m, n_u + 1)])
        uvT = np.r_[uvT, ext]
        pieces["Ft"] = (uvT, np.r_[rowT, rowT.max() + 1 + np.repeat(np.arange(n_ext), n_u + 1)])
        t = _triangulate(uvT, flip["Ft"])
        c = uvT[t].mean(axis=1)
        tri_local["Ft"] = t[~((c[:, 1] > H + 1e-9) & (c[:, 0] > spec.pretorn_m + 1e-9))]

    w = spec.seam_m

    def seal(uv):  # the fused side seam at the tab (a band), the other seam and the bottom seal as lines
        side = (uv[:, 0] <= w + 1e-9) | (uv[:, 0] >= W - 1e-9)
        return side | (uv[:, 1] <= 1e-9)

    uvB, _ = pieces["Bb"]
    maps = {"Bb": np.arange(len(uvB))}
    uv_all, piece_all, count = [uvB], [np.full(len(uvB), 1)], len(uvB)
    key = {(round(u, 7), round(v, 7)): i for i, (u, v) in enumerate(uvB)}
    uvF, _ = pieces["Fb"]
    sF = seal(uvF)
    m = np.empty(len(uvF), np.int64)
    extra = []
    for i, (u, v) in enumerate(uvF):
        if sF[i]:
            m[i] = key[(round(u, 7), round(v, 7))]
        else:
            m[i] = count + len(extra)
            extra.append(i)
    maps["Fb"] = m
    uv_all.append(uvF[extra])
    piece_all.append(np.full(len(extra), 0))
    count += len(extra)
    uvT, _ = pieces["Ft"]
    maps["Ft"] = count + np.arange(len(uvT))
    uv_all.append(uvT)
    piece_all.append(np.full(len(uvT), 2))
    uv = np.concatenate(uv_all)
    piece = np.concatenate(piece_all)
    tris = {k: maps[k][t] for k, t in tri_local.items()}
    shared = np.zeros(len(uv), bool)
    shared[maps["Bb"][seal(uvB)]] = True
    tris["Fb"] = tris["Fb"][~shared[tris["Fb"]].all(axis=1)]  # in the fused seams the back panel's triangles carry both

    def row_ids(name, which):
        uvp, row = pieces[name]
        r = row.max() if which == "last" else 0
        ids = np.flatnonzero(row == r)
        ids = ids[np.argsort(uvp[ids, 0])]
        return maps[name][ids]

    lines = {"B": (row_ids("Bb", "last"), row_ids("Ft", "first")), "F": (row_ids("Fb", "last"), row_ids("Ft", "first"))}
    n = len(lines["B"][0])
    if any(len(a) != n or len(b) != n for a, b in lines.values()):
        raise RuntimeError("the rows at the perforation are not alike")
    rng = np.random.default_rng(spec.seed)
    cols, c = [], int(np.ceil(spec.pretorn_m / f))
    while c <= n - 1:
        cols.append(c)
        c += 3 if rng.random() < spec.tie_skip_p else 2
    if cols[-1] != n - 1:
        cols.append(n - 1)  # the far seal holds to the end
    ties, tie_layer, tie_col = [], [], []
    for layer, (lo, hi) in lines.items():
        for c in cols:
            if layer == "F" and lo[c] == lines["B"][0][c]:
                continue  # in the fused seams the nodes are shared: B's tie holds them
            ties.append((lo[c], hi[c]))
            tie_layer.append(layer)
            tie_col.append(c)
    seal_ids = np.unique(maps["Bb"][seal(pieces["Bb"][0])])
    fused = shared & (piece != 2) & (uv[:, 0] <= w + 1e-9)
    return dict(uv=uv, piece=piece, tris=tris, ties=np.array(ties, np.int32), tie_cols=np.array(tie_col),
                tie_layer=np.array(tie_layer), lines=lines, seal=seal_ids, L=L, n_line=n, fused=fused)


def _rows_points(rows, spacing, width):
    pts, row_of = [], []
    for k, (v, h) in enumerate(zip(rows, spacing)):
        n = max(2, int(round(width / h)))
        u = np.linspace(0.0, width, n + 1)
        pts.append(np.c_[u, np.full(n + 1, v)])
        row_of.append(np.full(n + 1, k))
    return np.concatenate(pts), np.concatenate(row_of)


def _triangulate(uv, flip):
    from scipy.spatial import Delaunay

    t = Delaunay(uv, qhull_options="QJ Qbb Qc").simplices
    a, b, c = uv[t[:, 0]], uv[t[:, 1]], uv[t[:, 2]]
    area = 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    keep = np.abs(area) > 1e-9
    t, area = t[keep], area[keep]
    t[area < 0] = t[area < 0][:, [0, 2, 1]]
    return t[:, [0, 2, 1]] if flip else t


# ---------------------------------------------------------------- starting shape and the T-shirt

def hanging_shape(spec, g, holds=()):
    """Film positions in the bag frame (u, v, n): front body at +n, back body at -n, seals and strip at n = 0. The
    panels bulge round the T-shirt, each row (then each column, from the line down) shortened so its arc length
    stays the flat pattern's; round the hand holds ``holds`` (bag-frame u, v) they are pressed onto the T-shirt."""
    W, L, gap = spec.width_m, g["L"], spec.gap_m
    su, sv, sn = spec.shirt_size_m
    v0, v1 = spec.shirt_bottom_m, spec.shirt_bottom_m + sv
    A = 0.5 * sn + spec.shirt_clearance_m
    side = 0.5 * (W - su)
    uv, piece = g["uv"], g["piece"]
    x, y = uv[:, 0] - 0.5 * W, uv[:, 1]

    def Su(u):
        return _smooth((0.5 * W - np.abs(u)) / side)

    def Sv(v):
        return _smooth(v / v0) * _smooth((L - v) / (L - v1))

    def dSv(v):
        a, b = v / v0, (L - v) / (L - v1)
        return _smooth_slope(a) / v0 * _smooth(b) - _smooth(a) * _smooth_slope(b) / (L - v1)

    panel = piece != 2
    X, Y = x.copy(), y.copy()
    grid = np.linspace(0.0, 0.5 * W, 3001)
    dSu = _smooth_slope((0.5 * W - grid) / side) / side
    for v in np.unique(np.round(y[panel], 9)):  # rows: arc length across from the middle
        sel = panel & (np.abs(y - v) < 1e-9)
        slope = A * Sv(v) * dSu
        s = np.r_[0.0, np.cumsum(np.sqrt(1.0 + slope[1:] ** 2) * np.diff(grid))]
        X[sel] = np.sign(x[sel]) * np.interp(np.abs(x[sel]), s, grid)
    ygrid = np.linspace(L, 0.0, 4001)
    levels = np.linspace(0.0, 1.0, 41)
    arcs = np.array([np.r_[0.0, np.cumsum(np.sqrt(1.0 + (A * k * dSv(ygrid[1:])) ** 2) * -np.diff(ygrid))]
                     for k in levels])
    su_p = Su(X)
    for i in np.flatnonzero(panel):  # columns: arc length down from the line
        k = np.interp(su_p[i], levels, np.arange(len(levels)))
        a, b = int(np.floor(k)), min(int(np.floor(k)) + 1, len(levels) - 1)
        w = k - a
        Ya = np.interp(L - y[i], arcs[a], ygrid)
        Yb = np.interp(L - y[i], arcs[b], ygrid)
        Y[i] = (1 - w) * Ya + w * Yb
    n = np.zeros(len(uv))
    h = gap + (A - gap) * Su(X) * Sv(Y)
    pressed = gap + spec.shirt_clearance_m * (shirt_thickness(spec, X, Y) > 0) + 0.5 * shirt_thickness(spec, X, Y)
    for gu, gv in holds:  # where the hand holds the side, the panels are pressed onto the T-shirt's flap
        w = np.exp(-((X - gu) ** 2 + (Y - gv) ** 2) / (2 * 0.015 ** 2))
        h = (1.0 - w) * h + w * np.minimum(pressed, h)
    n[piece == 0] = h[piece == 0]
    n[piece == 1] = -h[piece == 1]
    n[g["seal"]] = 0.0
    return np.c_[X, Y, n]


def shirt_thickness(spec, u, v):
    """The folded T-shirt's thickness over the bag frame's (u, v): full in the body, the sleeves folded back leave
    thin flaps at the sides (``shirt_flap``: their thickness fraction at the edge and their width), rounded folds at
    the top and bottom; 0 off the T-shirt."""
    su, sv, sn = spec.shirt_size_m
    frac, width = spec.shirt_flap
    v0 = spec.shirt_bottom_m
    side = 0.5 * su - np.abs(u)
    ends = np.minimum(v - v0, v0 + sv - v)
    t = sn * (frac + (1.0 - frac) * _smooth(side / width)) * (0.45 + 0.55 * _smooth(ends / 0.03))
    return np.where((side >= 0.0) & (ends >= 0.0), t, 0.0)


def soft_shirt(spec):
    """A folded T-shirt as a tetrahedral block in the bag frame: vertices (bag frame) and tets (5 per cell), its
    thickness shirt_thickness's."""
    nx, ny, nz = spec.shirt_cells
    su, sv, sn = spec.shirt_size_m
    u = np.linspace(-0.5 * su, 0.5 * su, nx + 1)
    v = spec.shirt_bottom_m + np.linspace(0.0, sv, ny + 1)
    n = np.linspace(-0.5, 0.5, nz + 1)
    N, V, U = np.meshgrid(n, v, u, indexing="ij")
    P = np.c_[U.ravel(), V.ravel(), N.ravel()]
    P[:, 2] *= shirt_thickness(spec, P[:, 0], P[:, 1])

    def index(x, y, z):
        return (nx + 1) * (ny + 1) * z + (nx + 1) * y + x

    tets = []
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                v0, v1, v2, v3 = index(x, y, z), index(x + 1, y, z), index(x + 1, y, z + 1), index(x, y, z + 1)
                v4, v5, v6, v7 = (index(x, y + 1, z), index(x + 1, y + 1, z), index(x + 1, y + 1, z + 1),
                                  index(x, y + 1, z + 1))
                if (x & 1) ^ (y & 1) ^ (z & 1):
                    tets += [(v0, v1, v4, v3), (v2, v3, v6, v1), (v5, v4, v1, v6), (v7, v6, v3, v4), (v4, v1, v6, v3)]
                else:
                    tets += [(v1, v2, v5, v0), (v3, v0, v7, v2), (v4, v7, v0, v5), (v6, v5, v2, v7), (v5, v2, v7, v0)]
    tets = np.array(tets, np.int32)
    a, b, c, d = (P[tets[:, k]] for k in range(4))
    vol = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0
    tets[vol < 0] = tets[vol < 0][:, [0, 2, 1, 3]]
    return P, tets


def _tet_surface(tets):
    faces = np.sort(tets[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), axis=1)
    unique, count = np.unique(faces, axis=0, return_counts=True)
    return unique[count == 1]


def clear_of_hands(chor, points, tris, offset, rounds=4):
    """The starting film pushed out of every hand solid at the first preroll frame, to ``offset`` off its surface
    (tools/previz.resolve_contacts): a few rounds of nearest-surface pushes, then a point still caught between two
    solids moves along its film normal to the nearest free spot."""
    from scipy.spatial.transform import Rotation

    from .export_replay import _vertex_normals
    from .tools.previz_contact import Solids

    solids = Solids(chor.solids)
    poses = [(Rotation.from_quat(q[3:]).as_matrix(), q[:3]) for q in chor.solid_q[0].astype(np.float64)]
    points = np.array(points, np.float64)
    for _ in range(rounds):
        for k, (R, p) in enumerate(poses):
            _, points = solids.query(k, R, p, points, offset=offset)

    def inside(P):
        depth = np.zeros(len(P))
        for k, (R, p) in enumerate(poses):
            depth = np.maximum(depth, solids.query(k, R, p, P)[0])
        return depth

    caught = np.flatnonzero(inside(points) > 1e-6)
    if len(caught):
        steps = np.r_[0.0, np.repeat(np.arange(1, 81) * 0.0005, 2) * np.tile([1.0, -1.0], 80)]
        normal = _vertex_normals(points, tris)[caught]
        trial = points[caught][:, None, :] + steps[None, :, None] * normal[:, None, :]
        free = inside(trial.reshape(-1, 3)).reshape(len(caught), len(steps)) <= 1e-6
        first = free.argmax(axis=1)
        step = np.where(free.any(axis=1), steps[first] + np.sign(steps[first]) * offset, 0.0)
        points[caught] += step[:, None] * normal
    left = inside(points)
    for k in np.flatnonzero(left > 1e-6):  # a point still caught (an edge pinched between two solids): its nearest
        nb = np.flatnonzero(left <= 1e-6)    # free neighbour's position, a layer off
        j = nb[np.argmin(np.linalg.norm(points[nb] - points[k], axis=1))]
        points[k] = points[j] + (points[k] - points[j]) * 1e-3
    left = inside(points)
    if left.max() > 1e-4:
        k = int(np.argmax(left))
        raise RuntimeError(f"the starting film stays {left.max() * 1000:.1f} mm inside a hand at particle {k} "
                           f"(bag frame {np.round(chor.to_bag(points[k]), 4)})")
    return points


# ---------------------------------------------------------------- kernels

@wp.kernel
def cohesive_ties(springs: wp.array(dtype=int), pairs: wp.array(dtype=int), rest: wp.array(dtype=float),
                  pos: wp.array(dtype=wp.vec3), ke: float, kd: float, d0: float, df: float,
                  clock: wp.array(dtype=float), step: wp.array(dtype=int),
                  kappa: wp.array(dtype=float), damage: wp.array(dtype=float), broke_t: wp.array(dtype=float),
                  broke_step: wp.array(dtype=int), stiffness: wp.array(dtype=float),
                  damping: wp.array(dtype=float), edge: wp.array2d(dtype=int), edge_ref: wp.array2d(dtype=float),
                  t_ref: float, t_arm: float, stretch: float, tear_strain: float, hinge: wp.array(dtype=int),
                  bending: wp.array2d(dtype=float), hinge_ke: float, hinge_kd: float):
    """The bilinear irreversible law on each tie's opening (tools/strip.py), plus: a tie whose torn-edge springs beside
    it are stretched past ``tear_strain`` lets go (a node of the tie trapped between the layers would otherwise hold
    while the film round it is drawn out). Before ``t_ref`` (the film relaxing weightless round the closed fingers at
    the start of the preroll) the ties take the relaxed film's lengths as their reference; before ``t_arm`` (the shot's
    start: the bag let down into the hand, unseen) they are elastic."""
    k = wp.tid()
    s = springs[k]
    L = wp.length(pos[pairs[2 * s]] - pos[pairs[2 * s + 1]])
    if clock[0] < t_ref:
        rest[s] = L
        for e in range(edge.shape[1]):
            j = edge[k, e]
            if j >= 0:
                edge_ref[k, e] = wp.length(pos[pairs[2 * j]] - pos[pairs[2 * j + 1]])
    if clock[0] < t_arm:
        stiffness[s] = ke
        damping[s] = kd
        return
    kap = wp.max(kappa[k], L - rest[s])
    kappa[k] = kap
    d = damage[k]
    if kap > d0:
        d = wp.max(d, wp.min(df * (kap - d0) / (kap * (df - d0)), 1.0))
    if kap >= df:
        d = 1.0
    for e in range(edge.shape[1]):
        j = edge[k, e]
        if j >= 0:
            if wp.length(pos[pairs[2 * j]] - pos[pairs[2 * j + 1]]) > edge_ref[k, e] * (1.0 + tear_strain):
                d = 1.0
    if d >= 1.0 and damage[k] < 1.0:
        broke_t[k] = clock[0]
        broke_step[k] = step[0]
        for e in range(edge.shape[1]):
            if edge[k, e] >= 0:
                rest[edge[k, e]] = rest[edge[k, e]] * (1.0 + stretch)
    damage[k] = d
    stiffness[s] = (1.0 - d) * ke
    damping[s] = (1.0 - d) * kd
    bending[hinge[k], 0] = (1.0 - d) * hinge_ke
    bending[hinge[k], 1] = (1.0 - d) * hinge_kd  # a broken tie's hinge quad can degenerate: no damping on it either


@wp.kernel
def settle(qd: wp.array(dtype=wp.vec3), keep: float):
    """Preroll only: velocity damping so the lifted bag stops swinging before the shot."""
    i = wp.tid()
    qd[i] = qd[i] * keep


@wp.kernel
def tick(t: wp.array(dtype=float), dt: float, step: wp.array(dtype=int)):
    t[0] = t[0] + dt
    step[0] = step[0] + 1


@wp.func
def _pose_at(poses: wp.array2d(dtype=wp.transform), b: int, x: float):
    f0 = int(wp.floor(x))
    f1 = wp.min(f0 + 1, poses.shape[0] - 1)
    a = x - float(f0)
    A, B = poses[f0, b], poses[f1, b]
    ra, rb = wp.transform_get_rotation(A), wp.transform_get_rotation(B)
    if wp.dot(ra, rb) < 0.0:
        rb = -rb
    return wp.transform(wp.transform_get_translation(A) * (1.0 - a) + wp.transform_get_translation(B) * a,
                        wp.normalize(ra * (1.0 - a) + rb * a))


@wp.func
def _drive_at(b: int, x: float, x1: float, fps: float, poses: wp.array2d(dtype=wp.transform),
              q0: wp.array(dtype=wp.transform), q1: wp.array(dtype=wp.transform),
              qd0: wp.array(dtype=wp.spatial_vector), qd1: wp.array(dtype=wp.spatial_vector)):
    f0 = wp.min(int(wp.floor(x)), poses.shape[0] - 2)
    A, B = poses[f0, b], poses[f0 + 1, b]
    T = _pose_at(poses, b, x)
    pa, pb = wp.transform_get_translation(A), wp.transform_get_translation(B)
    ra, rb = wp.transform_get_rotation(A), wp.transform_get_rotation(B)
    if wp.dot(ra, rb) < 0.0:
        rb = -rb
    dq = rb * wp.quat_inverse(ra)
    w = wp.vec3(dq[0], dq[1], dq[2]) * (2.0 * fps)
    if dq[3] < 0.0:
        w = -w
    v = wp.spatial_vector((pb - pa) * fps, w)
    q0[b] = T
    q1[b] = _pose_at(poses, b, x1)
    qd0[b] = v
    qd1[b] = v


@wp.kernel
def drive_bodies(clock: wp.array(dtype=float), fps: float, t0: float, dt: float,
                 poses: wp.array2d(dtype=wp.transform), q0: wp.array(dtype=wp.transform),
                 q1: wp.array(dtype=wp.transform), qd0: wp.array(dtype=wp.spatial_vector),
                 qd1: wp.array(dtype=wp.spatial_vector)):
    """Kinematic bodies at their per-frame poses (row k: time t0 + k / fps), linearly between frames: q0 at the
    substep's start, q1 at its end, so the contacts' friction sees the hand's motion over the substep."""
    x = wp.clamp((clock[0] - t0) * fps, 0.0, float(poses.shape[0] - 1))
    x1 = wp.clamp((clock[0] + dt - t0) * fps, 0.0, float(poses.shape[0] - 1))
    _drive_at(wp.tid(), x, x1, fps, poses, q0, q1, qd0, qd1)


@wp.kernel
def drive_shot_bodies(step: wp.array(dtype=int), substeps: int, first_frame: int, fps: float,
                      poses: wp.array2d(dtype=wp.transform), q0: wp.array(dtype=wp.transform),
                      q1: wp.array(dtype=wp.transform), qd0: wp.array(dtype=wp.spatial_vector),
                      qd1: wp.array(dtype=wp.spatial_vector)):
    """Sample prescribed poses by integer substep so each recorded pose lands on its frame."""
    last = float(poses.shape[0] - 1)
    x = wp.min(float(first_frame) + float(step[0]) / float(substeps), last)
    x1 = wp.min(float(first_frame) + float(step[0] + 1) / float(substeps), last)
    _drive_at(wp.tid(), x, x1, fps, poses, q0, q1, qd0, qd1)


@wp.kernel
def tick_shot(t: wp.array(dtype=float), dt: float, step: wp.array(dtype=int), start_step: int):
    step[0] = step[0] + 1
    t[0] = float(start_step + step[0]) * dt


# ---------------------------------------------------------------- simulation

def _flat_rest(builder, uv, tris, density):
    """Triangle rest poses, masses and edge rest lengths from the flat pattern (bag.py of the trash bag)."""
    import newton

    scratch = newton.ModelBuilder()
    for tri in tris:
        for i in tri:
            scratch.add_particle(wp.vec3(uv[i, 0], uv[i, 1], 0.0), wp.vec3(0.0), 0.0)
    n = len(tris)
    idx = np.arange(3 * n).reshape(n, 3)
    scratch.add_triangles(idx[:, 0].tolist(), idx[:, 1].tolist(), idx[:, 2].tolist(), tri_ke=[1.0] * n,
                          tri_ka=[1.0] * n, tri_kd=[0.0] * n, tri_drag=[0.0] * n, tri_lift=[0.0] * n)
    t0 = len(builder.tri_poses) - n
    builder.tri_poses[t0:] = scratch.tri_poses
    builder.tri_areas[t0:] = scratch.tri_areas
    mass = np.zeros(len(uv))
    np.add.at(mass, tris.ravel(), np.repeat(np.asarray(density) * np.abs(np.array(scratch.tri_areas)) / 3.0, 3))
    return mass


def _color(builder, extra=()):
    """Colour the particles as one graph of the springs, the triangle edges and the tetrahedra's edges, unbalanced
    (the trash bag's color_with_springs plus the T-shirt's tetrahedra)."""
    from newton._src.sim.graph_coloring import color_graph

    from demos.laboratory.trash_bag.mesh import edges

    springs = np.asarray(builder.spring_indices, dtype=np.int64).reshape(-1, 2)
    tets = np.asarray(builder.tet_indices, dtype=np.int64).reshape(-1, 4)
    tet_edges = tets[:, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]].reshape(-1, 2)
    extra = np.asarray(extra, np.int64).reshape(-1, 2)
    graph = np.unique(np.sort(np.concatenate([springs, edges(builder.tri_indices), tet_edges, extra]), axis=1), axis=0)
    builder.set_coloring(color_graph(builder.particle_count, wp.array(graph, dtype=int, device="cpu"),
                                     balance_colors=False))


class BagSimulation:
    """The held bag: film, T-shirt and the hands' colliders in the workcell frame, over the choreography's frames."""

    def __init__(self, spec, chor, device=None):
        import newton

        from demos.laboratory.trash_bag.mesh import edges
        from litchisim.engine.backend.custom.thin_film_vbd import membrane as vbd_membrane
        from litchisim.engine.backend.custom.thin_film_vbd.adaptive import AdaptiveVBD

        started = time.perf_counter()
        self.spec, self.chor, self.device = spec, chor, wp.get_device(device)
        self.fps = spec.fps
        if abs(chor.fps - spec.fps) > 1e-9:
            raise ValueError("the choreography and the film run at different frame rates")
        self.substep_dt = 1.0 / spec.fps / spec.substeps
        self.pattern = g = bag_pattern(spec)
        uv = g["uv"]
        self.rest_bag = hanging_shape(spec, g, chor.holds)  # the starting shape in the nominal bag frame
        # the pre-torn tab curls up at rest (a pre-torn PE flap does): an arc from the end of the open line to the tab's
        # free end; its hinges keep that angle as their rest angle (the springs keep the flat lengths)
        self.tab_curl = (g["piece"] == 2) & (uv[:, 0] <= spec.pretorn_m + 1e-9)
        if spec.tab_curl_deg > 0.0:
            k = np.radians(spec.tab_curl_deg) / spec.pretorn_m
            arc = spec.pretorn_m - uv[self.tab_curl, 0]
            hinge = spec.pretorn_m - 0.5 * spec.width_m
            self.rest_bag[self.tab_curl, 0] = hinge - np.sin(k * arc) / k
            self.rest_bag[self.tab_curl, 2] += (1.0 - np.cos(k * arc)) / k
        self.tris_local = np.concatenate([g["tris"][k] for k in ("Bb", "Fb", "Ft")])
        film_q = clear_of_hands(chor, chor.to_world(self.rest_bag), self.tris_local, spec.clear_m)
        shirt_bag, tets = soft_shirt(spec)
        surface = _tet_surface(tets)
        shirt_q = clear_of_hands(chor, chor.to_world(shirt_bag), surface, spec.clear_m + 2.5 * spec.contact_radius_m)
        tris = np.concatenate([g["tris"][k] for k in ("Bb", "Fb", "Ft")])

        builder = newton.ModelBuilder()
        # the T-shirt first: the film follows it
        su, sv, sn = spec.shirt_size_m
        E, nu = spec.shirt_young_pa, spec.shirt_poisson
        builder.add_soft_mesh(pos=wp.vec3(0.0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0),
                              vertices=[wp.vec3(*p) for p in shirt_q], indices=tets.ravel().tolist(),
                              density=1.0, k_mu=E / (2 * (1 + nu)), k_lambda=E * nu / ((1 + nu) * (1 - 2 * nu)),
                              k_damp=spec.shirt_damping, particle_radius=spec.shirt_radius_m)
        self.shirt_count = builder.particle_count
        self.shirt_tris = np.asarray(builder.tri_indices, np.int32).reshape(-1, 3).copy()
        volume = np.abs(np.einsum("ij,ij->i", np.cross(shirt_q[tets[:, 1]] - shirt_q[tets[:, 0]],
                                                       shirt_q[tets[:, 2]] - shirt_q[tets[:, 0]]),
                                  shirt_q[tets[:, 3]] - shirt_q[tets[:, 0]])) / 6.0
        shirt_mass = np.zeros(self.shirt_count)
        np.add.at(shirt_mass, tets.ravel(), np.repeat(spec.shirt_mass_kg * volume / volume.sum() / 4.0, 4))
        for k, m in enumerate(shirt_mass):
            builder.particle_mass[k] = float(m)
        o = self.film0 = self.shirt_count
        self.count = len(uv)
        builder.add_cloth_mesh(pos=wp.vec3(0.0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0),
                               vertices=[wp.vec3(*p) for p in film_q], indices=tris.flatten().tolist(),
                               density=spec.areal_density_kg_m2, tri_ke=1.0, tri_ka=1.0, tri_kd=spec.triangle_kd,
                               edge_ke=0.0, edge_kd=0.0, particle_radius=spec.contact_radius_m)
        strip = g["piece"] == 2
        fused = g["fused"]  # the side seams: two panels fused, double thickness
        layers = np.where(strip[tris].all(axis=1), spec.strip_layers, np.where(fused[tris].all(axis=1), 2.0, 1.0))
        mass = _flat_rest(builder, uv, tris, spec.areal_density_kg_m2 * layers)
        for k, m in enumerate(mass):
            builder.particle_mass[o + k] = float(m)
        # bending: the plate stiffness D = E h^3 / 12 (1 - nu^2) of 60 um PE per hinge, D L / A (A: the two triangles'
        # area), so a coarse cell is as floppy as a fine one; the strip laminate bends as its thickness cubed
        self.D = spec.film_young_pa * spec.film_thickness_m ** 3 / (12.0 * (1.0 - spec.film_poisson ** 2))
        n3 = spec.strip_layers ** 3

        def tri_area(a, b, c):
            (ab, ac) = (uv[b] - uv[a], uv[c] - uv[a])
            return 0.5 * abs(ab[0] * ac[1] - ab[1] * ac[0])

        for e, (o1, o2, v1, v2) in enumerate(builder.edge_indices):
            if v1 >= o and v2 >= o:  # the film bends flat at rest
                L = float(np.linalg.norm(uv[v1 - o] - uv[v2 - o]))
                builder.edge_rest_length[e] = L
                if not (self.tab_curl[v1 - o] and self.tab_curl[v2 - o]):  # flat at rest, but for the curled tab
                    builder.edge_rest_angle[e] = 0.0
                if o1 >= o and o2 >= o:
                    A = tri_area(o1 - o, v1 - o, v2 - o) + tri_area(o2 - o, v1 - o, v2 - o)
                    k = n3 if strip[v1 - o] and strip[v2 - o] else (8.0 if fused[v1 - o] and fused[v2 - o] else 1.0)
                    ke = spec.hinge_scale * self.D * L / A * k
                    builder.edge_bending_properties[e] = (ke, ke * spec.bending_damping_s)
        film_edges = edges(tris)
        for i, j in film_edges:
            k = spec.strip_layers if strip[i] and strip[j] else (2.0 if fused[i] and fused[j] else 1.0)
            builder.add_spring(o + int(i), o + int(j), spec.spring_ke_n_m * k, spec.spring_kd_n_s_m * k, 0.0)
            builder.spring_rest_length[-1] = float(np.linalg.norm(uv[i] - uv[j]))
        self.film_springs = len(film_edges)
        for i, j in g["ties"]:  # at their starting length (the panels lie a gap off the strip's plane)
            builder.add_spring(o + int(i), o + int(j), spec.tie_ke_n_m, spec.spring_kd_n_s_m, 0.0)
            builder.spring_rest_length[-1] = float(np.linalg.norm(film_q[i] - film_q[j]))
        # the ties also bend: a hinge across the line at each tie, the film's plate stiffness over the ties' share of
        # the line (the ligaments are single film), D L / A over the line's two rows of cells
        hinge_pairs, self.hinge_edges = [], []
        self.hinge_ke = spec.hinge_scale * self.D * spec.tie_bending_share / (2.0 * spec.fine_m)
        self.hinge_kd = self.hinge_ke * spec.bending_damping_s
        below = {}
        for k, ((lo_i, hi_i), layer, c) in enumerate(zip(g["ties"], g["tie_layer"], g["tie_cols"])):
            lo_row = g["lines"][layer][0]
            if layer not in below:
                piece = 0 if layer == "F" else 1
                cand = np.flatnonzero((g["piece"] == piece) & (uv[:, 1] < uv[lo_row[0], 1] - 1e-7))
                below[layer] = (cand, cKDTree(uv[cand]))
            cand, tree = below[layer]
            under = int(cand[tree.query([uv[lo_i, 0], uv[lo_i, 1] - spec.fine_m])[1]])
            nxt = int(lo_row[c + 1] if c + 1 < len(lo_row) else lo_row[c - 1])
            quad = [o + under, o + int(hi_i), o + int(lo_i), o + nxt]
            self.hinge_edges.append(len(builder.edge_indices))
            x1, x2, x3, x4 = (np.asarray(builder.particle_q[i], float) for i in quad)
            n1, n2 = np.cross(x3 - x1, x4 - x1), np.cross(x4 - x2, x3 - x2)
            n1, n2, e = n1 / np.linalg.norm(n1), n2 / np.linalg.norm(n2), (x4 - x3) / np.linalg.norm(x4 - x3)
            rest = float(np.arctan2(np.dot(np.cross(n1, n2), e), np.clip(np.dot(n1, n2), -1.0, 1.0)))
            # ModelBuilder.add_edge's rows, appended directly (it measures with list-typed positions here)
            builder.edge_indices.append(tuple(quad))
            builder.edge_rest_angle.append(rest)
            builder.edge_rest_length.append(float(np.linalg.norm(x4 - x3)))
            builder.edge_bending_properties.append((self.hinge_ke, self.hinge_kd))
            hinge_pairs += [(a, b) for x, a in enumerate(quad) for b in quad[x + 1:]]
        # the table: a static box, its top at z = 0 (the bag's tab corner may overhang its edge)
        x0, x1, y0, y1 = spec.table_box
        builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0.5 * (x0 + x1), 0.5 * (y0 + y1), -0.02), wp.quat_identity()),
                              hx=0.5 * (x1 - x0), hy=0.5 * (y1 - y0), hz=0.02,
                              cfg=newton.ModelBuilder.ShapeConfig(mu=spec.friction), label="table")
        q_bag = wp.quat(*chor.R.as_quat())
        for k, (u0, u1, v0, v1, n0, n1) in enumerate(spec.holder):  # a holder the bag stands in (contact and friction)
            c = chor.to_world(np.array([[0.5 * (u0 + u1), 0.5 * (v0 + v1), 0.5 * (n0 + n1)]]))[0]
            builder.add_shape_box(-1, xform=wp.transform(wp.vec3(*c), q_bag), hx=0.5 * (u1 - u0), hy=0.5 * (v1 - v0),
                                  hz=0.5 * (n1 - n0), cfg=newton.ModelBuilder.ShapeConfig(mu=spec.friction),
                                  label=f"holder{k}")
        stands = spec.stand_box if spec.stand_box and np.ndim(spec.stand_box[0]) else [spec.stand_box]
        stands = [box for box in stands if box]
        for box in stands:  # supports the bag lies on (contact and friction only)
            x0, x1, y0, y1, top, thick = box[:6]
            yaw = float(box[6]) if len(box) > 6 else 0.0
            quat = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw) if yaw else wp.quat_identity()
            builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0.5 * (x0 + x1), 0.5 * (y0 + y1), top - 0.5 * thick),
                                                         quat),
                                  hx=0.5 * (x1 - x0), hy=0.5 * (y1 - y0), hz=0.5 * thick,
                                  cfg=newton.ModelBuilder.ShapeConfig(mu=spec.friction), label="stand")
        # hands: one kinematic body per collision mesh, with an SDF for full-surface contact
        self.solids = chor.solids
        # shape collision on (Newton provisions mesh SDFs only then); the pipeline drops kinematic pairs
        hand_cfg = newton.ModelBuilder.ShapeConfig(mu=spec.hand_friction, margin=spec.hand_margin_m,
                                                   has_shape_collision=True)
        sdf_cache = Path(wp.config.kernel_cache_dir or ".").parent / "courier_bag_sdf"
        self.solid_shapes = []
        for k, s in enumerate(self.solids):
            b = builder.add_body(xform=wp.transform(wp.vec3(*chor.solid_q[0, k, :3]), wp.quat(*chor.solid_q[0, k, 3:])),
                                 mass=0.0, is_kinematic=True, label=s.name)
            mesh = newton.Mesh(np.asarray(s.vertices, np.float32), np.asarray(s.faces).ravel())
            mesh.build_sdf(device=self.device, max_resolution=spec.sdf_resolution, cache_dir=sdf_cache)
            self.solid_shapes.append(builder.add_shape_mesh(b, mesh=mesh, cfg=hand_cfg, label=s.name))
        self.n_bodies = len(self.solids)
        _color(builder, hinge_pairs)
        builder.body_color_groups = [np.arange(self.n_bodies, dtype=np.int32)]
        model = builder.finalize(device=self.device)
        model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = (spec.contact_ke, spec.contact_kd,
                                                                               spec.friction)
        self.model = model
        dev = self.device
        self._body_poses = wp.array(chor.solid_q, dtype=wp.transform, device=dev)
        self.t0 = float(chor.t[0])

        # the pads each hand squeezes the film with (choreography.Grip), for the measured squeeze
        hand_of = -np.ones(model.shape_count, np.int32)  # every hand shape, by hand: its measured contact force
        for k, solid in enumerate(self.solids):  # 0 left, 1 the right pads, 2 the rest of the right hand
            pad = "thumb_elastomer" in solid.name or "index_elastomer" in solid.name
            hand_of[self.solid_shapes[k]] = 0 if solid.side == "left" else (1 if pad else 2)
        self._hand_of = wp.array(hand_of, dtype=int, device=dev)
        self._squeeze = wp.zeros(3, dtype=float, device=dev)
        self._touching = wp.zeros(3, dtype=int, device=dev)

        # ties
        n_ties = len(g["ties"])
        self.tie_springs = np.arange(self.film_springs, self.film_springs + n_ties)
        self.d0 = spec.tie_peak_n / spec.tie_ke_n_m
        self.df = 2.0 * spec.tie_energy_j / spec.tie_peak_n
        self._tie_springs = wp.array(self.tie_springs.astype(np.int32), dtype=int, device=dev)
        index = {(int(i), int(j)): k for k, (i, j) in enumerate(film_edges)}
        edge = -np.ones((n_ties, 4), np.int32)
        for k, c in enumerate(g["tie_cols"]):
            for side, row in enumerate(g["lines"][g["tie_layer"][k]]):
                for e, (a, b) in enumerate(((c - 1, c), (c, c + 1))):
                    if 0 <= a and b < len(row):
                        key = (min(row[a], row[b]), max(row[a], row[b]))
                        edge[k, 2 * side + e] = index.get(key, -1)
        self._edge = wp.array(edge, dtype=int, device=dev)
        self._edge_ref = wp.zeros(edge.shape, dtype=float, device=dev)
        self.t_ref = self.t0 + spec.weightless_frames / spec.fps
        self._hinge = wp.array(np.asarray(self.hinge_edges, np.int32), dtype=int, device=dev)
        self.kappa = wp.zeros(n_ties, dtype=float, device=dev)
        self.damage = wp.zeros(n_ties, dtype=float, device=dev)
        self.broke_t = wp.full(n_ties, -1.0, dtype=float, device=dev)
        self.broke_step = wp.full(n_ties, -1, dtype=int, device=dev)

        self.solver = AdaptiveVBD(model, adaptive=spec.adaptive_start, air_drag=spec.air_drag_kg_m3,
                                  air_drag_linear=spec.air_drag_linear_n_s_m3,
                                  iterations=spec.iterations, particle_enable_self_contact=spec.self_contact,
                                  integrate_with_external_rigid_solver=True, friction_epsilon=spec.friction_eps_m_s,
                                  particle_self_contact_margin=spec.self_contact_margin_m,
                                  particle_self_contact_gap=spec.self_contact_gap_m,
                                  particle_vertex_contact_buffer_size=32, particle_edge_contact_buffer_size=64)
        vbd_membrane.configure(self.solver, true_membrane=True, compression=spec.compression)
        if spec.self_contact:
            # the top strip collides with the panels and the T-shirt, not with itself (strip_contact.py)
            from .strip_contact import configure as strip_contact

            first = o + int(np.flatnonzero(g["piece"] == 2).min())
            if np.any(g["piece"][first - o:] != 2):
                raise RuntimeError("the top strip is not numbered last")
            if spec.strip_contact:
                strip_contact(self.solver.trimesh_collision_detector, first)
            else:
                from litchisim.engine.backend.custom.thin_film_vbd import self_exclude as vbd_self_exclude

                vbd_self_exclude.configure(self.solver.trimesh_collision_detector, first)
            slot = self.solver.CollisionSlot.SOFT_SELF_CONTACT
            self.solver.set_collision_frequency(
                collision_frequency_type={slot: self.solver.CollisionFrequencyType.PRE_INIT})
        self.pipeline = newton.CollisionPipeline(model, soft_contact_gap=spec.soft_contact_gap_m,
                                                 enable_rigid_soft_full_surface_contact=True,
                                                 include_static_kinematic_pairs=False)
        self.contacts = self.pipeline.contacts()
        self.state = [model.state(), model.state()]
        self.control = model.control()
        self.clock = wp.full(1, self.t0, dtype=float, device=dev)
        self.step_count = wp.zeros(1, dtype=int, device=dev)
        self.settling = False
        self.preroll_broken = 0
        self.gravity = np.array(model.gravity.numpy()[0])
        self.device_track = False
        self.initial_damage = wp.zeros_like(self.damage)
        schedule = np.clip((np.arange(chor.preroll + 1) - spec.weightless_frames) / spec.gravity_frames, 0, 1)
        self._gravity_ramp = wp.array(np.tile((self.gravity * schedule[:, None].astype(np.float32))[:, None, :],
                                             (1, len(model.gravity), 1)), dtype=wp.vec3, device=dev)
        self._events = []
        self._graph, self._eager = None, 0
        self.frame = -chor.preroll  # the next frame to simulate, in shot frames
        fps = spec.fps
        self.looks = sorted((int(round(t * fps)), phase) for phase, times in chor.cfg["timing"]["look"].items()
                            for t in times)
        from .choreography import Peel

        self.peel = Peel(chor, spec, g, self.film0, self.rest_bag, self.tris_local)  # the right hand, aimed on the film
        self.looked = []
        self.ms_per_frame = []
        self.info = dict(particles=int(model.particle_count), film=self.count, shirt=self.shirt_count,
                         triangles=int(model.tri_count), tets=int(model.tet_count), ties=n_ties,
                         springs=int(model.spring_count), colors=len(model.particle_color_groups),
                         bodies=self.n_bodies, build_s=round(time.perf_counter() - started, 2))

    def _simulate(self, steps=None):
        s, state, dev = self.spec, self.state, self.device
        if steps is None and s.self_contact:
            self.solver.rebuild_bvh(state[0])
        # At shot frame zero the preroll resets step_count and recaptures the graph.
        first_frame = 0 if self.frame < 0 else self.chor.preroll
        start_step = (first_frame - self.chor.preroll) * s.substeps
        for _ in range(s.substeps if steps is None else steps):
            state[0].clear_forces()
            wp.launch(drive_shot_bodies, dim=self.n_bodies,
                      inputs=[self.step_count, s.substeps, first_frame, float(self.fps), self._body_poses,
                              state[0].body_q,
                              state[1].body_q, state[0].body_qd, state[1].body_qd], device=dev)
            self.pipeline.collide(state[0], self.contacts)
            self.solver.step(state[0], state[1], self.control, self.contacts, self.substep_dt)
            wp.launch(cohesive_ties, dim=len(self.tie_springs),
                      inputs=[self._tie_springs, self.model.spring_indices, self.model.spring_rest_length,
                              state[1].particle_q, s.tie_ke_n_m, s.spring_kd_n_s_m, self.d0, self.df, self.clock,
                              self.step_count, self.kappa, self.damage, self.broke_t, self.broke_step,
                              self.model.spring_stiffness, self.model.spring_damping, self._edge, self._edge_ref,
                              self.t_ref, 0.0, s.edge_stretch, s.tear_strain, self._hinge,
                              self.model.edge_bending_properties, self.hinge_ke, self.hinge_kd], device=dev)
            keep = s.settle_keep if self.settling else s.shot_keep
            if keep < 1.0:  # damp the step's result (state[1]: the next step's input after the swap below)
                wp.launch(settle, dim=self.model.particle_count, inputs=[state[1].particle_qd, keep], device=dev)
            wp.launch(tick_shot, dim=1, inputs=[self.clock, self.substep_dt, self.step_count, start_step], device=dev)
            state[0], state[1] = state[1], state[0]

    def _set_gravity(self):
        """Preroll: no gravity at first, then ramped in."""
        wp.copy(self.model.gravity, self._gravity_ramp[self.frame + self.chor.preroll])

    def _recapture(self):
        self._graph = None
        self._eager = 0

    def preroll_step(self):
        """One frame before the shot: the film relaxes weightless round the closed fingers, then gravity ramps in
        with the motion damped (the bag let down into the hand quasi-statically) and it settles. The clocks restart at
        the shot's first frame; from there nothing is damped but by the film, the T-shirt and the air."""
        s = self.spec
        if self.frame >= 0:
            raise RuntimeError("the preroll is over")
        k = self.frame + self.chor.preroll
        settling = k >= s.weightless_frames  # the bag is let down into the hands quasi-statically
        if settling != self.settling:
            self.settling = settling
            self._recapture()
        self._set_gravity()
        self._look()
        self._advance()
        if self.frame == 0:
            self.settling = False
            self._recapture()
            self._set_gravity()
            self.broke_t.fill_(-1.0)
            self.broke_step.fill_(-1)
            self.step_count.zero_()
            if self.device_track:
                wp.copy(self.initial_damage, self.damage)
            else:
                self.preroll_broken = int((self.damage.numpy() >= 1.0).sum())

    def preroll(self):
        while self.frame < 0:
            self.preroll_step()

    def tie_order(self):
        """How many ties broke out of order along the line (later than a tie further from the notch)."""
        broke = self.broke_step.numpy()
        cols = self.pattern["tie_cols"]
        done = broke >= 0
        out = 0
        for layer in ("F", "B"):
            sel = done & (self.pattern["tie_layer"] == layer)
            seq = broke[sel][np.argsort(cols[sel])]
            out += int(np.sum(np.diff(seq) < -self.spec.substeps))  # more than a frame early
        return out

    def step(self):
        if self.frame < 0:
            raise RuntimeError("run the preroll first")
        self._look()
        before = len(self.peel.log)
        self.peel.step(self.frame, self.film(), self.damage.numpy())
        if len(self.peel.log) != before:
            self._body_poses.assign(self.chor.solid_q)
        self._advance()

    def _look(self):
        for frame, phase in self.looks:
            if frame == self.frame:
                self.look(phase)

    def look(self, phase):
        """Like a robot that looks at the bag: measure a phase's frame on the simulated film now and re-plan the
        arms from here (choreography.replan): the strip's pre-torn end (tab) or a panel's torn top edge (far, near)."""
        q, g, chor = self.film(), self.pattern, self.chor
        frames = chor.measure(phase, q, self.rest_bag, g["uv"], g["piece"], self.tris_local, self.spec.edge_below_m)
        chor.replan(self.frame / self.fps, frames)
        self._body_poses.assign(chor.solid_q)
        R = frames[phase][0]
        self.looked.append((self.frame, phase, np.round(R.as_euler("xyz", degrees=True), 1).tolist()))

    def _advance_device(self):
        # Keep the BVH rebuild at the frame boundary. An even number of
        # swaps returns to state[0]. Capture a group once per damping phase.
        s = self.spec
        start = None
        if self.frame >= 0 and self._graph is not None:
            start = wp.Event(self.device, enable_timing=True)
            wp.record_event(start)
        if s.self_contact:
            self.solver.rebuild_bvh(self.state[0])
        if s.cuda_graph and s.substeps % 2 == 0:
            group = 8 if s.substeps % 8 == 0 else 2
            groups = s.substeps // group
            if self._graph is None:
                self._simulate(group)
                groups -= 1
                with wp.ScopedCapture(device=self.device) as capture:
                    self._simulate(group)
                self._graph = capture.graph
            for _ in range(groups):
                wp.capture_launch(self._graph)
        else:
            self._simulate(s.substeps)
        if start is not None:
            end = wp.Event(self.device, enable_timing=True)
            wp.record_event(end)
            self._events.append((start, end))
        self.frame += 1

    def timings(self):
        if self._events:
            wp.synchronize_event(self._events[-1][1])
            self.ms_per_frame.extend(wp.get_event_elapsed_time(a, b) for a, b in self._events)
            self._events.clear()
        return self.ms_per_frame

    def _advance(self):
        if self.device_track:
            self._advance_device()
            return
        started, steady = time.perf_counter(), self._graph is not None
        if self._graph is None and self._eager and self.spec.cuda_graph and self.device.is_cuda:
            with wp.ScopedCapture(device=self.device) as capture:
                self._simulate()
            self._graph = capture.graph
        if self._graph is not None:
            wp.capture_launch(self._graph)
        else:
            self._simulate()
            self._eager += 1
        wp.synchronize_device(self.device)
        if steady and self.frame >= 0:
            self.ms_per_frame.append((time.perf_counter() - started) * 1000.0)
        self.frame += 1

    def positions(self):
        """All particles: the T-shirt's, then the film's."""
        return self.state[0].particle_q.numpy().astype(np.float64)

    def film(self):
        return self.positions()[self.film0:]

    def measure_loads(self, surface=None):
        from litchisim.engine.backend.custom.thin_film_vbd.contact_load import measure_normal_load

        measure_normal_load(self.model, self.state[0], self.contacts, self._hand_of,
                            self._squeeze, self._touching, first=self.film0, surface=surface)

    def held(self):
        """Last-substep normal penalty (N) and contact counts. All three groups use the full film surface."""
        self.measure_loads()
        return [(round(float(f), 2), int(n)) for f, n in zip(self._squeeze.numpy(), self._touching.numpy())]
