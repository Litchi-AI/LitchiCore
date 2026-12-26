"""The recorded shot at any time, and the bag's film as drawn: smoothed, creased and kept out of the fingers."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
import warp as wp

from demos.laboratory.trash_bag.mesh import boundary_vertices, edges, subdivided
from litchisim.render.ovrtx.solids import grid_faces, smoothstep, unit

from .export_replay import _vertex_normals
from .film_detail import TornEdge

FRONT, BACK, STRIP = range(3)           # the film's pieces; the front carries the side and bottom seals
SIDE_M = 6e-5                           # outside / inside copies either side of a single film
STRIP_M = 3.5e-4                        # the strip laminate, each side of its mid-surface
CLEAR_M = (4e-4, 1.0e-3, 4e-4)          # kept from the fingers; more where coarse facets would cut a fingertip
LABEL = dict(centre=np.array([0.150, 0.165]), size=np.array([0.076, 0.130]),
             angle=np.radians(184.0))   # the waybill on the front panel; it reads from the mouth's side


class Record:
    """The recorded shot read at any time (s): a cubic through the recorded frames."""

    def __init__(self, arrays):
        self.arrays, self.fps, self.frames = arrays, float(arrays["fps"]), len(arrays["film"])
        self.end = (self.frames - 1) / self.fps
        poses = arrays["visual"].astype(np.float64)
        self.offsets = poses[..., :3, 3]
        self.turns = Rotation.from_matrix(poses[..., :3, :3].reshape(-1, 3, 3)).as_quat().reshape(*poses.shape[:2], 4)

    def _at(self, t):
        x = np.clip(t * self.fps, 0.0, self.frames - 1.0)
        i = min(int(x), self.frames - 2)
        return i, x - i

    def _cubic(self, a, t):
        i, f = self._at(t)
        p0, p1, p2, p3 = (a[np.clip(i + k, 0, self.frames - 1)].astype(np.float64) for k in (-1, 0, 1, 2))
        return p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))

    def points(self, key, t):
        return self._cubic(self.arrays[key], t)

    def poses(self, t):
        """The 4x4 pose of every robot part."""
        i, f = self._at(t)
        a, b = self.turns[i], self.turns[i + 1]
        b = b * np.where((a * b).sum(-1, keepdims=True) < 0, -1.0, 1.0)
        poses = np.tile(np.eye(4), (len(a), 1, 1))
        poses[:, :3, :3] = Rotation.from_quat(a + f * (b - a)).as_matrix()
        poses[:, :3, 3] = self._cubic(self.offsets, t)
        return poses


@wp.kernel
def _push_out(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), margin: float, out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    hit = wp.mesh_query_point_sign_winding_number(mesh, p[i], 0.03)
    if hit.result:
        away = p[i] - wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
        d = hit.sign * wp.length(away)
        if d < margin:
            n = wp.mesh_eval_face_normal(mesh, hit.face)
            if abs(d) > 1.0e-5:
                n = away / d
            out[i] = (margin - d) * n


class Hands:
    """The hands' shells as signed distances, at any time of the record."""

    def __init__(self, record: Record, parts):
        self.record, self.time, self.shells = record, None, []
        for k, part in enumerate(parts):
            if "_sharpa/" in part.name:
                v, f = np.asarray(part.vertices, np.float32), np.asarray(part.faces, np.int32)
                mesh = wp.Mesh(wp.array(v, dtype=wp.vec3, device="cpu"), wp.array(f.ravel(), dtype=wp.int32, device="cpu"),
                               support_winding_number=True)
                self.shells.append((k, v, v.min(0), v.max(0), mesh))

    def push(self, t, points, margin):
        """The moves that bring ``points`` at least ``margin`` (m) outside every shell."""
        if t != self.time:
            self.time, self.poses = t, self.record.poses(t)
        moved = points.copy()
        for k, _, lo, hi, mesh in self.shells:
            turn, offset = self.poses[k, :3, :3], self.poses[k, :3, 3]
            local = (moved - offset) @ turn
            near = np.flatnonzero(((local > lo - margin) & (local < hi + margin)).all(axis=1))
            if len(near):
                inputs = mesh.id, wp.array(local[near].astype(np.float32), dtype=wp.vec3, device="cpu"), float(margin)
                out = wp.zeros(len(near), dtype=wp.vec3, device="cpu")
                wp.launch(_push_out, len(near), [*inputs, out], device="cpu")
                moved[near] += out.numpy() @ turn.T
        return moved - points

    def distance(self, points_at, step=0.75):
        """Each point's least distance (m) to the hands over the shot, up to 5 cm; ``points_at`` gives them at a time."""
        near = np.inf
        for t in np.arange(0.0, self.record.end, step):
            poses = self.record.poses(t)
            hands = np.concatenate([v[::4] @ poses[k, :3, :3].T + poses[k, :3, 3] for k, v, *_ in self.shells])
            near = np.minimum(near, cKDTree(hands).query(points_at(t), distance_upper_bound=0.05)[0])
        return near


def under_label(uv, soft):
    """1 under the waybill, 0 outside, over ``2 soft`` (m) around its edge."""
    c, s = np.cos(LABEL["angle"]), np.sin(LABEL["angle"])
    beyond = np.abs((uv - LABEL["centre"]) @ np.array([[c, -s], [s, c]])) - 0.5 * LABEL["size"]
    return smoothstep((soft - beyond.max(axis=-1)) / (2 * soft))


def _neighbour_average(count, triangles):
    """The averaging matrix of a mesh, and its boundary vertices, which stay."""
    pairs = edges(triangles)
    pairs = np.concatenate([pairs, pairs[:, ::-1]])
    fixed = np.zeros(count, bool)
    fixed[boundary_vertices(triangles)] = True
    pairs = pairs[~fixed[pairs[:, 0]]]
    links = sparse.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(count, count))
    return sparse.diags(1.0 / np.maximum(np.asarray(links.sum(axis=1)).ravel(), 1)) @ links, fixed


def _taubin(points, average, fixed):
    """Two rounds of smoothing that do not shrink the sheet."""
    for step in (0.5, -0.53) * 2:
        points = points + step * np.where(fixed[:, None], 0.0, average @ points - points)
    return points


class Piece:
    """One piece of the film: its simulated vertices ``ids`` and the finer mesh drawn from them."""

    def __init__(self, ids, triangles, uv, levels):
        self.ids = ids
        self.refine, self.triangles = subdivided(len(ids), triangles, levels)
        self.coarse, self.fine = _neighbour_average(len(ids), triangles), _neighbour_average(self.refine.shape[0], self.triangles)
        self.uv = self.refine @ uv[ids]                          # the flat pattern (m)
        self.stiff = np.zeros((len(ids), 1))                     # 1 where the film and the paper on it bend as one
        self.crease = 0.0

    def smooth(self, film):
        average, fixed = self.coarse
        p = _taubin(film[self.ids], average, fixed)
        if self.stiff.any():
            flat = p
            for _ in range(6):
                flat = np.where(fixed[:, None], p, average @ flat)
            p = p + self.stiff * (flat - p)
        return _taubin(self.refine @ p, *self.fine)

    def edge(self, v, inward):
        """The vertices on the pattern line ``v``, left to right, and for each the nearest one ``inward`` (m) of it."""
        on = np.flatnonzero(np.abs(self.uv[:, 1] - v) < 1e-7)
        on = on[np.argsort(self.uv[on, 0])]
        return on, cdist(np.c_[self.uv[on, 0], np.full(len(on), v + inward)], self.uv, "sqeuclidean").argmin(axis=1)


class Film:
    """The front panel, the back panel and the top strip as drawn, and the two torn edges between them."""

    def __init__(self, record: Record, hands: Hands):
        self.record, self.hands, shot = record, hands, record.arrays
        uv, piece, triangles = shot["uv"], shot["piece"], shot["tris"]
        self.width, self.height = map(float, uv.max(axis=0))
        self.line, self.strip_line = float(uv[piece < STRIP, 1].max()), float(uv[piece == STRIP, 1].min())
        corners, first = piece[triangles], record.points("film", 0.0)
        mine = ((corners < STRIP).all(axis=1) & (corners == FRONT).any(axis=1), (corners == BACK).all(axis=1),
                (corners == STRIP).all(axis=1))
        self.pieces = []
        for p, levels in ((FRONT, 2), (BACK, 1), (STRIP, 1)):
            ids, local = np.unique(triangles[mine[p]], return_inverse=True)
            part = Piece(ids, local.reshape(-1, 3), uv, levels)
            if p == FRONT:
                part.stiff = under_label(uv[ids], 0.006)[:, None]
            up = _vertex_normals(part.smooth(first), part.triangles).mean(axis=0)[2] > 0
            if up != (p != BACK):                                # wound to face outside
                part.triangles = part.triangles[:, ::-1].copy()
            self.pieces.append(part)
        u, v = self.pieces[FRONT].uv.T
        self.from_side = np.minimum(u, self.width - u)
        self.apart = 5e-4 * smoothstep((np.minimum(self.from_side, v) - 0.006) / 0.010)     # front and back, off the seals
        self.seam = 1.0 - smoothstep((self.line - v - 0.006) / 0.010)                       # held by the perforation
        self._tear(shot, uv)

    def _tear(self, shot, uv):
        """The fringes of both layers: each panel's top row against the strip's bottom row."""
        tie_u = uv[shot["ties"][:, 0], 0]
        strip, strip_in = self.pieces[STRIP].edge(self.strip_line, 0.005)
        self.tears, self.fringe_faces = [], []
        for p, layer in ((FRONT, "F"), (BACK, "B")):
            part, ties = self.pieces[p], shot["tie_layer"] == layer
            body, body_in = part.edge(self.line, -0.005)
            torn = TornEdge(part.uv[body, 0], self.pieces[STRIP].uv[strip, 0], tie_u[ties], shot["broke_t"][ties],
                            self.strip_line - self.line, self.width, 40 + p)
            near = (self.line - part.uv[part.triangles][..., 1]).min(axis=1) < 0.012
            self.tears.append((p, (body, body_in), (strip, strip_in), torn, part.triangles[near]))
            faces = grid_faces(torn.ROWS, len(torn.x))           # up from the panel, down from the strip
            self.fringe_faces += [faces, faces[:, ::-1]] if p == FRONT else [faces[:, ::-1], faces]

    def set_crease(self, relief):
        """Displace the front panel by a fixed ``relief`` (m, an image over the pattern): inwards only, none at the edges,
        the seam or under the fingers."""
        front = self.pieces[FRONT]
        u, v = front.uv.T
        from_hands = self.hands.distance(lambda t: front.smooth(self.record.points("film", t)))
        mask = smoothstep((self.from_side - 0.008) / 0.025) * smoothstep((v - 0.01) / 0.03) * smoothstep(
            (self.line - v - 0.012) / 0.04) * smoothstep((from_hands - 0.004) / 0.021)
        rows, cols = relief.shape
        depth = relief[np.clip(((1.0 - v / self.height) * rows).astype(int), 0, rows - 1),
                       np.clip((u / self.width * cols).astype(int), 0, cols - 1)]
        front.crease = (mask * np.clip(depth - np.percentile(depth, 80), -0.0035, 0.0))[:, None]

    def frame(self, t):
        """Points and outside normals of the three pieces, and (points, st) of the fringes: panel, strip, per layer."""
        film = self.record.points("film", t)
        points = [part.smooth(film) for part in self.pieces]
        points = [p + part.crease * _vertex_normals(p, part.triangles) for part, p in zip(self.pieces, points)]
        normals = [_vertex_normals(p, part.triangles) for part, p in zip(self.pieces, points)]
        self._clear(t, points, normals)
        fringes = []
        for p, (body, body_in), (strip, strip_in), torn, sheet in self.tears:
            n_body, n_strip = normals[p][body], normals[STRIP][strip] * (1.0 if p == FRONT else -1.0)
            ends = []
            for edge, inner, n in ((points[p][body], points[p][body_in], n_body),
                                   (points[STRIP][strip] + STRIP_M * n_strip, points[STRIP][strip_in], n_strip)):
                out = edge - inner
                ends += [edge, unit(out - (out * n).sum(1, keepdims=True) * n), n]
            (x, st), strip_side = [(x + self.hands.push(t, x, 3e-4), st) for x, st in torn.frame(t, *ends)]
            # the panel's loose edge stays on its own side of the other panel, and off its own sheet
            free = np.tile(torn.free(t), torn.ROWS)[:, None]
            own = np.tile(torn.resampled(n_body, torn.u_panel), (torn.ROWS, 1))
            x = x + free * (_inside(x, own, points[1 - p], normals[1 - p], 8e-4) - x)
            fringes += [(x + free * (torn.off(x, points[p][sheet]) - x), st), strip_side]
        return points, normals, fringes

    def _clear(self, t, points, normals):
        """The smoothed, creased surfaces cut a few mm into what the simulated film lies against: the front is lifted
        off the back, every piece out of the fingers, and the film around follows."""
        front, back = self.pieces[:2]
        torn = self.tears[FRONT][3]
        held = self.seam * (1.0 - np.interp(front.uv[:, 0], torn.x, torn.free(t)))
        lifted = _inside(points[FRONT], normals[FRONT], points[BACK], normals[BACK], self.apart, (front.uv, back.uv))
        points[FRONT] = points[FRONT] + (1.0 - held)[:, None] * (lifted - points[FRONT])
        for p, (part, half) in enumerate(zip(self.pieces, (SIDE_M, SIDE_M, STRIP_M))):
            margin = half + CLEAR_M[p]
            move = self.hands.push(t, points[p], margin)
            if move.any():
                average, fixed = part.fine
                for _ in range(10):
                    move = np.where(fixed[:, None], move, 0.5 * (move + average @ move))
                    move += self.hands.push(t, points[p] + move, margin)
                points[p] = points[p] + move
            normals[p] = _vertex_normals(points[p], part.triangles)


def _inside(points, normals, other, outside, need, patterns=None):
    """Points of one layer kept at least ``need`` (m) inside the other, whose normals are ``outside``. Only where the two
    face each other, not across a fold; with both ``patterns`` (m), only where these lie within 45 mm."""
    distance, k = cKDTree(other).query(points, distance_upper_bound=0.006, workers=-1)
    near = np.isfinite(distance)
    k = np.where(near, k, 0)
    up = -outside[k]
    near &= (up * normals).sum(axis=1) > 0.3
    if patterns is not None:
        near &= np.linalg.norm(patterns[0] - patterns[1][k], axis=1) < 0.045
    short = np.maximum(need - ((points - other[k]) * up).sum(axis=1), 0.0)
    return points + np.where(near, short, 0.0)[:, None] * up
