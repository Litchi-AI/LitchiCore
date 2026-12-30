"""Elastic triangular sheet with runtime, finite-kerf mesh surgery.

There are no authored cracks or fragment bodies. A convex cutting volume clips
the *current* triangles, including their interiors. New material coordinates,
positions and velocities are interpolated on the parent triangle. Constraints,
lumped masses and connected components are rebuilt from the surviving mesh.
The sheet uses projective edge elasticity and quadratic hinge bending, solved
implicitly in double precision on CUDA. ElasticSheet retains host clipping
for reference tests. SheetBatch uses independent CUDA geometry and dynamics.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .sheet_response import SheetState


def triangle_areas(points, faces):
    tri = points[faces]
    a, b = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
    return np.abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])*.5


def triangulate_boundary(indices, records):
    """Triangulate a convex clipped polygon using Qhull's robust predicates."""
    from scipy.spatial import Delaunay
    indices = np.asarray(list(dict.fromkeys(indices)), int)
    if len(indices) < 3:
        return []
    points = np.asarray([records[i][:2] for i in indices])
    if len(indices) < 3 or np.linalg.matrix_rank(points-points.mean(0), tol=1e-10) < 2:
        return []
    triangles = np.array([[0, 1, 2]]) if len(indices) == 3 else Delaunay(points).simplices
    result = []
    for tri in triangles:
        a, b = points[tri[1]]-points[tri[0]], points[tri[2]]-points[tri[0]]
        area2 = a[0]*b[1]-a[1]*b[0]
        if abs(area2) > 2e-16:
            result.append(indices[tri if area2 > 0 else tri[::-1]].tolist())
    return result


class SheetGeometry:
    """Static mesh setup and host geometry for rendering a selected world."""

    def __init__(self, material, uv, faces, center, rotation, timestep, *, pinned, device="cuda"):
        """Build a flat sheet from rest coordinates (m) and a pin predicate in rest space.

        Re-evaluate pinned(uv) after each cut so new boundary vertices obey the
        same fixture conditions. Convex cutting half-spaces use world coordinates.
        """
        self.device = str(device)
        self._dirty = False
        self.cfg = material
        self.h = float(timestep)
        self.uv = np.array(uv, dtype=float, copy=True)
        indices = np.asarray(faces)
        if (self.uv.ndim != 2 or self.uv.shape[1] != 2 or not np.isfinite(self.uv).all()
                or indices.ndim != 2 or indices.shape[1] != 3 or not len(indices)
                or not np.issubdtype(indices.dtype, np.integer)
                or indices.min() < 0 or indices.max() >= len(self.uv)):
            raise ValueError("provide finite planar rest coordinates and valid triangle indices")
        self.faces = indices.astype(np.int32, copy=True)
        positive = ('mesh_pitch_m', 'thickness_m', 'density_kg_m3', 'young_modulus_Pa')
        if any(not np.isfinite(material[k]) or material[k] <= 0 for k in positive):
            raise ValueError("mesh scale, thickness, density and elastic modulus must be finite and positive")
        if not 0 <= material['poisson_ratio'] < .5 or not np.isfinite(self.h) or self.h <= 0:
            raise ValueError("sheet requires 0 <= Poisson ratio < .5 and a positive finite timestep")
        if int(material.get('elastic_iterations', 5)) < 1:
            raise ValueError("sheet needs positive elastic iterations")
        self._pin_region = pinned
        self.center, self.rotation = np.asarray(center, float), np.asarray(rotation, float)
        if (self.center.shape != (3,) or not np.isfinite(self.center).all() or
                self.rotation.shape != (3, 3) or not np.isfinite(self.rotation).all()):
            raise ValueError("a finite 3D centre and 3x3 rotation are required")
        self.x = self.rest_world(self.uv)
        self.v = np.zeros_like(self.x)
        self.initial_area = float(triangle_areas(self.uv, self.faces).sum())
        self.removed_area = 0.
        self.surgeries = 0
        self.cleanup_area = 0.
        self.initial_mass = self.initial_area*material['density_kg_m3']*material['thickness_m']
        self.resolved_mass = material['density_kg_m3']*material['thickness_m']**3

    def rest_world(self, uv):
        return np.column_stack((uv, np.zeros(len(uv)))) @ self.rotation.T+self.center

    def vertex_normals(self):
        tri = self.x[self.faces]
        normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        vertex_normal = np.zeros_like(self.x)
        for corner in range(3):
            np.add.at(vertex_normal, self.faces[:, corner], normal)
        vertex_normal /= np.maximum(np.linalg.norm(vertex_normal, axis=1, keepdims=True), 1e-30)
        return vertex_normal

    def surface_mesh(self):
        """Render both physical shell faces and the newly exposed cut rims."""
        vertex_normal = self.vertex_normals()
        offset = vertex_normal*self.cfg['thickness_m']*.5
        vertices = np.vstack((self.x+offset, self.x-offset))
        n = len(self.x)
        edges = np.vstack((self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]))
        _, first, count = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
        a, b = edges[first[count == 1]].T
        sides = np.vstack((np.column_stack((b, a, a+n)), np.column_stack((b, a+n, b+n))))
        faces = np.vstack((self.faces, self.faces[:, ::-1]+n, sides)).astype(np.int32)
        return vertices, faces


class ElasticSheet(SheetGeometry):
    """Single-mesh reference with Qhull surgery and CUDA elastic response."""

    def __init__(self, material, uv, faces, center, rotation, timestep, *, pinned, device="cuda"):
        super().__init__(material, uv, faces, center, rotation, timestep, pinned=pinned, device=device)
        self._rebuild()
        self.initial_mass = float(self.mass.sum())

    def _rebuild(self):
        n = len(self.x)
        area = triangle_areas(self.uv, self.faces)
        self.mass = np.zeros(n)
        rho_t = self.cfg['density_kg_m3']*self.cfg['thickness_m']
        np.add.at(self.mass, self.faces.ravel(), np.repeat(area*rho_t/3, 3))
        rows = np.repeat(self.faces, 3, axis=1).ravel()
        cols = np.tile(self.faces, (1, 3)).ravel()
        element = np.tile(np.eye(3)+1, (len(area), 1, 1))*area[:, None, None]*rho_t/12
        self.mass_matrix = sparse.coo_matrix((element.ravel(), (rows, cols)), shape=(n, n)).tocsr()
        if np.any(self.mass <= 0) or np.any(area <= 0):
            raise RuntimeError('mesh surgery produced a degenerate material element')
        self.pinned = np.asarray(self._pin_region(self.uv), dtype=bool)
        if self.pinned.shape != (n,):
            raise ValueError("the pin region must supply one boolean per vertex")
        self.fixed = np.flatnonzero(self.pinned)
        self.free = np.flatnonzero(~self.pinned)
        hinges = defaultdict(list)
        for a, b, c in self.faces:
            for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
                hinges[tuple(sorted((int(i), int(j))))].append(int(k))
        if any(len(opposite) > 2 for opposite in hinges.values()):
            raise RuntimeError('cut generated a nonmanifold material edge')
        self.edges = np.asarray(list(hinges), dtype=np.int32)
        i, j = self.edges.T
        lengths = np.linalg.norm(self.uv[i]-self.uv[j], axis=1)
        self.lengths = lengths
        count = len(i)
        incidence = sparse.coo_matrix((np.tile([-1., 1.], count),
            (np.repeat(np.arange(count), 2), self.edges.ravel())), shape=(count, n)).tocsr()
        # A triangular membrane spring discretization. Bending uses the
        # difference of the two adjacent triangle slopes; it vanishes for
        # every affine flat embedding, including a freely rotated sheet.
        # Sub-thickness slivers are outside thin-plate resolution. Bound their
        # unresolved elastic frequencies without changing ordinary elements.
        # The bound is material/length based, independent of the timestep.
        frequency_sq = self.cfg['young_modulus_Pa']/self.cfg['density_kg_m3']/(self.cfg['thickness_m']*.5)**2
        self.edge_k = np.minimum(self.cfg['young_modulus_Pa']*self.cfg['thickness_m']*.5,
                                 np.minimum(self.mass[i], self.mass[j])*frequency_sq)
        nominal_k = self.cfg['young_modulus_Pa']*self.cfg['thickness_m']*.5
        self.resolved_edges = ((self.lengths >= self.cfg['thickness_m']*.5)
                               & (self.edge_k >= nominal_k*(1-1e-12)))
        self.rhs_edges = incidence.T @ sparse.diags(self.edge_k*self.lengths)
        K = incidence.T @ sparse.diags(self.edge_k) @ incidence
        D = (self.cfg['young_modulus_Pa']*self.cfg['thickness_m']**3
             /(12*(1-self.cfg['poisson_ratio']**2)))
        rows, cols, vals, weights = [], [], [], []
        for (a, b), opposite in hinges.items():
            if len(opposite) != 2:
                continue
            c, d = opposite
            edge = self.uv[b]-self.uv[a]
            length = np.linalg.norm(edge)
            tangent = edge/length
            normal = np.array([-tangent[1], tangent[0]])
            uc, ud = ((self.uv[[c, d]]-self.uv[a]) @ tangent)/length
            hc, hd = np.abs((self.uv[[c, d]]-self.uv[a]) @ normal)
            if min(hc, hd) < 1e-12:
                # A numerically collinear boundary sliver carries membrane
                # connectivity, but has no resolved plate-bending stencil.
                continue
            row = len(weights)
            rows.extend([row]*4)
            cols.extend([a, b, c, d])
            # Kirchhoff thin-plate curvature is invalid below the material's
            # thickness. Regularize the whole slope stencil (preserving its
            # affine nullspace), so arbitrarily located cuts cannot create
            # unbounded bending stiffness in a vanishing sliver.
            minimum = self.cfg['thickness_m']*.5
            scale = min(1., min(hc, hd)/minimum)
            stencil = scale*np.array([-(1-uc)/hc-(1-ud)/hd, -uc/hc-ud/hd, 1/hc, 1/hd])
            vals.extend(stencil)
            weights.append(min(D*length/max(hc+hd, minimum),
                               self.mass[[a, b, c, d]].min()*frequency_sq/np.max(stencil**2)))
        B = sparse.coo_matrix((vals, (rows, cols)), shape=(len(weights), n)).tocsr()
        K += B.T @ sparse.diags(weights) @ B
        # Consistent triangular mass preserves the integrals of linear and
        # angular momentum when a parent triangle is geometrically subdivided.
        self.inertial = self.mass_matrix/self.h**2
        A = (K+self.inertial).tocsc()
        self.free_matrix = A[self.free][:, self.free].tocsc()
        self.fixed_matrix = A[self.free][:, self.fixed]
        # Mass scaling keeps newly emerged microscopic chips from making the
        # full system ill-conditioned relative to the main sheet.
        self.solve_scale = self.h/np.sqrt(self.mass[self.free])
        self.free_index = np.full(n, -1, dtype=int)
        self.free_index[self.free] = np.arange(len(self.free))
        graph = sparse.coo_matrix((np.ones(count*2),
            (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
        self.component_count, self.labels = connected_components(graph, directed=False)
        self.anchored_labels = np.unique(self.labels[self.fixed])
        self.detached = ~np.isin(self.labels, self.anchored_labels)
        self.component_mass = np.bincount(self.labels, weights=self.mass)
        self.resolved_mass = self.cfg['density_kg_m3']*self.cfg['thickness_m']**3
        self.rigid_chips = []
        for label in np.flatnonzero(self.component_mass < self.resolved_mass):
            if label in self.anchored_labels:
                continue
            indices = np.flatnonzero(self.labels == label)
            weight = self.mass[indices]/self.component_mass[label]
            reference = self.rest_world(self.uv[indices])
            reference -= weight @ reference
            self.rigid_chips.append((indices, weight, reference))

        self.state = SheetState(self, self.device)

    def _observe(self):
        if self._dirty:
            self._positions, self._velocities = self.state.observe()
            self._dirty = False

    @property
    def x(self):
        """Host mirror for observation and discrete topology changes."""
        self._observe()
        return self._positions

    @x.setter
    def x(self, value):
        self._positions = value

    @property
    def v(self):
        self._observe()
        return self._velocities

    @v.setter
    def v(self, value):
        self._velocities = value

    def step(self, contact=None):
        """Advance on CUDA. Contact callbacks receive the live SheetState."""
        wrench = self.state.step(contact)
        self._dirty = True
        return wrench

    @staticmethod
    def _clip(poly, normal, offset):
        """Partition a polygon; columns are UV, world XYZ, velocity XYZ."""
        distance = poly[:, 2:5] @ normal-offset
        inside, outside = [], []
        for index in range(len(poly)):
            a, b = poly[index-1], poly[index]
            da, db = distance[index-1], distance[index]
            if (da <= 0) != (db <= 0):
                point = a+(b-a)*(da/(da-db))
                inside.append(point)
                outside.append(point)
            (inside if db <= 0 else outside).append(b)
        return np.asarray(inside), np.asarray(outside)

    def cut(self, normals, offsets, *, commit=True):
        if not commit:
            return self._cut_impl(normals, offsets, commit=False)
        self._observe()
        previous = self.__dict__.copy()
        try:
            return self._cut_impl(normals, offsets, commit=True)
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(previous)
            raise

    def _cut_impl(self, normals, offsets, *, commit=True):
        """Clip current elements, sharing vertices only by mesh provenance.

        A new point belongs to an old vertex, an old topological edge, or the
        interior of one old triangle. Coincident rest coordinates alone never
        authorize a connection across an existing crack or between fragments.
        """
        normals, offsets = np.asarray(normals), np.asarray(offsets)
        distance = self.x @ normals.T-offsets
        candidate = ~np.any(np.all(distance[self.faces] > 1e-12, axis=1), axis=1)
        if not candidate.any():
            return 0.
        records = [row.copy() for row in np.column_stack((self.uv, self.x, self.v))] if commit else []
        edge_points, face_points, polygons = defaultdict(dict), defaultdict(dict), {}
        local_points = defaultdict(dict)
        tolerance = 1e-9

        def register(fi, row):
            face = self.faces[fi]
            w = row[8:11].copy()
            w /= w.sum()
            nearest = int(np.argmin(np.linalg.norm(self.uv[face]-row[:2], axis=1)))
            if np.linalg.norm(self.uv[face[nearest]]-row[:2]) < tolerance:
                index = int(face[nearest])
                w = np.eye(3)[nearest]
            elif np.min(abs(w)) < 1e-9:
                zero = int(np.argmin(abs(w)))
                ends = [k for k in range(3) if k != zero]
                va, vb = sorted(int(face[k]) for k in ends)
                ia, ib = int(np.flatnonzero(face == va)[0]), int(np.flatnonzero(face == vb)[0])
                alpha = w[ib]/(w[ia]+w[ib])
                quantum = min(1., tolerance/max(np.linalg.norm(self.uv[vb]-self.uv[va]), tolerance))
                slot = int(np.rint(alpha/quantum))
                alpha = float(np.clip(slot*quantum, 0., 1.))
                if alpha <= 1e-12 or alpha >= 1-1e-12:
                    index = va if alpha <= 1e-12 else vb
                    w = np.eye(3)[ia if index == va else ib]
                else:
                    key = (va, vb)
                    if slot not in edge_points[key]:
                        index = len(records)
                        records.append((1-alpha)*np.r_[self.uv[va], self.x[va], self.v[va]]
                                       +alpha*np.r_[self.uv[vb], self.x[vb], self.v[vb]])
                        edge_points[key][slot] = (index, alpha)
                    index, alpha = edge_points[key][slot]
                    w = np.zeros(3)
                    w[ia], w[ib] = 1-alpha, alpha
            else:
                key = tuple(np.rint(row[:2]/tolerance).astype(np.int64))
                if key not in face_points[fi]:
                    index = len(records)
                    records.append(row[:8].copy())
                    face_points[fi][key] = (index, w.copy())
                index, w = face_points[fi][key]
            local_points[fi][index] = w
            return index

        removed = 0.
        for fi in np.flatnonzero(candidate):
            face = self.faces[fi]
            poly = np.column_stack((self.uv[face], self.x[face], self.v[face], np.eye(3)))
            retained = []
            for normal, offset in zip(normals, offsets):
                poly, outside = self._clip(poly, normal, offset)
                if commit and len(outside) >= 3:
                    retained.append([register(int(fi), row) for row in outside])
                if len(poly) < 3:
                    break
            if len(poly) >= 3:
                uv = poly[:, :2]
                removed += abs(np.sum(uv[:, 0]*np.roll(uv[:, 1], -1)-uv[:, 1]*np.roll(uv[:, 0], -1)))*.5
            if commit:
                polygons[int(fi)] = retained
        if removed < 1e-15 or not commit:
            return float(removed) if removed >= 1e-15 else 0.

        faces = []
        for fi, face in enumerate(self.faces):
            face_edges = ((face[0], face[1]), (face[1], face[2]), (face[2], face[0]))
            if fi not in polygons and not any(tuple(sorted((int(a), int(b)))) in edge_points
                                             for a, b in face_edges):
                faces.append(face.tolist())
                continue
            points = local_points[fi]
            for k, vertex in enumerate(face):
                points[int(vertex)] = np.eye(3)[k]
            # Propagate a neighbour's edge split using the original edge id.
            for va, vb in face_edges:
                va, vb = sorted((int(va), int(vb)))
                ia, ib = int(np.flatnonzero(face == va)[0]), int(np.flatnonzero(face == vb)[0])
                for index, alpha in edge_points.get((va, vb), {}).values():
                    w = np.zeros(3)
                    w[ia], w[ib] = 1-alpha, alpha
                    points[index] = w
            candidates = np.asarray(list(points), int)
            coords = np.asarray([records[i][:2] for i in candidates])
            for polygon in polygons.get(fi, [face.tolist()]):
                polygon = list(dict.fromkeys(polygon))
                if len(polygon) < 3:
                    continue
                boundary = []
                for va, vb in zip(polygon, np.roll(polygon, -1)):
                    a, b = records[va][:2], records[vb][:2]
                    edge = b-a
                    l2 = float(edge @ edge)
                    if l2 < 1e-24:
                        continue
                    t = (coords-a) @ edge/l2
                    error = np.linalg.norm(coords-a-t[:, None]*edge, axis=1)
                    between = (t > 1e-9) & (t < 1-1e-9) & (error < tolerance*.02)
                    boundary.append(va)
                    boundary.extend(candidates[between][np.argsort(t[between])].tolist())
                if len(boundary) == 3:
                    faces.append(boundary)
                elif len(boundary) > 3:
                    faces.extend(triangulate_boundary(boundary, records))
        faces = np.asarray(faces, dtype=np.int32)
        if not len(faces):
            raise RuntimeError('cut consumed the entire sheet')
        state = np.asarray(records)
        faces = faces[triangle_areas(state[:, :2], faces) > 1e-16]
        _, unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        faces = faces[unique]
        used, inverse = np.unique(faces, return_inverse=True)
        state, faces = state[used], inverse.reshape(-1, 3).astype(np.int32)
        previous = self.uv, self.x, self.v, self.faces
        old_area = triangle_areas(self.uv, self.faces).sum()
        self.uv, self.x, self.v = state[:, :2], state[:, 2:5], state[:, 5:8]
        self.faces = faces
        self._repair_singular_edges()
        self._condition_mesh()
        self._repair_singular_edges()
        actual = float(old_area-triangle_areas(self.uv, self.faces).sum())
        error = actual-removed
        if abs(error) > 1e-10:
            raise RuntimeError(f'mesh cleanup exceeded geometric area tolerance: {error}')
        if actual <= 0:
            self.uv, self.x, self.v, self.faces = previous
            return 0.
        self.cleanup_area += error
        self.removed_area += actual
        self.surgeries += 1
        self._rebuild()
        return actual

    def _repair_singular_edges(self):
        """Remove only microscopic overlapping slivers at numerical cut joins.

        A material edge has at most one triangle on each UV side. Keep the
        largest triangle on each side; an excess triangle may be removed only
        within the explicit per-operation geometric area tolerance. Its area
        and mass enter the same cutting-work and conservation accounting.
        """
        faces = self.faces
        all_edges = np.sort(np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
        edges, counts = np.unique(all_edges, axis=0, return_counts=True)
        remove = set()
        for a, b in edges[counts > 2]:
            adjacent = np.flatnonzero(np.sum(np.isin(faces, [a, b]), axis=1) == 2)
            opposite = np.array([next(k for k in faces[i] if k not in (a, b)) for i in adjacent])
            edge, delta = self.uv[b]-self.uv[a], self.uv[opposite]-self.uv[a]
            signed = edge[0]*delta[:, 1]-edge[1]*delta[:, 0]
            for sign in (-1, 1):
                side = np.flatnonzero(sign*signed > 0)
                if len(side) > 1:
                    keep = side[np.argmax(abs(signed[side]))]
                    for row in side[side != keep]:
                        if abs(signed[row])*.5 > 1e-10:
                            raise RuntimeError('nonmanifold cut exceeds geometric cleanup tolerance')
                        remove.add(int(adjacent[row]))
        if remove:
            keep = np.ones(len(faces), bool)
            keep[list(remove)] = False
            self.faces = faces[keep]
            used, inverse = np.unique(self.faces, return_inverse=True)
            self.uv, self.x, self.v = self.uv[used], self.x[used], self.v[used]
            self.faces = inverse.reshape(-1, 3).astype(np.int32)

    def _condition_mesh(self):
        """Collapse short interior edges onto the exact new crack boundary.

        Keep boundary points fixed. This removes slivers where a cut passes
        very close to an old grid vertex, without snapping the crack to that
        grid or reconnecting its two banks. Link and orientation checks retain
        the material topology. A linear field transfers exactly on collapse.
        """
        threshold = self.cfg.get('minimum_interior_edge_m', self.cfg['mesh_pitch_m']*.08)
        for _ in range(8):
            faces = self.faces
            all_edges = np.sort(np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
            edges, counts = np.unique(all_edges, axis=0, return_counts=True)
            boundary = np.unique(edges[counts == 1])
            is_boundary = np.zeros(len(self.x), bool)
            is_boundary[boundary] = True
            short = np.linalg.norm(self.uv[edges[:, 0]]-self.uv[edges[:, 1]], axis=1) < threshold
            candidates = edges[short & ~(is_boundary[edges[:, 0]] & is_boundary[edges[:, 1]])]
            if not len(candidates):
                break
            changed = False
            touched = set()
            incident = [[] for _ in self.x]
            for fi, face in enumerate(faces):
                for vertex in face:
                    incident[vertex].append(fi)
            replacement = np.arange(len(self.x))
            for a, b in candidates:
                if int(a) in touched or int(b) in touched:
                    continue
                keep, drop = (b, a) if is_boundary[b] else (a, b)
                neighbour_a = set(faces[incident[a]].ravel())-{int(a)}
                neighbour_b = set(faces[incident[b]].ravel())-{int(b)}
                if len(neighbour_a & neighbour_b) != 2:
                    continue
                trial = faces[incident[drop]].copy()
                trial[trial == drop] = keep
                valid = (trial[:, 0] != trial[:, 1]) & (trial[:, 1] != trial[:, 2]) & (trial[:, 2] != trial[:, 0])
                p = self.uv[trial[valid]]
                e, f = p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]
                if np.any(e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0] < 1e-20):
                    continue
                replacement[drop] = keep
                touched.update(neighbour_a | neighbour_b | {int(a), int(b)})
                changed = True
            faces = replacement[faces]
            valid = ((faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2])
                     & (faces[:, 2] != faces[:, 0]))
            self.faces = faces[valid]
            if not changed:
                break
        used, inverse = np.unique(self.faces, return_inverse=True)
        self.uv, self.x, self.v = self.uv[used], self.x[used], self.v[used]
        self.faces = inverse.reshape(-1, 3).astype(np.int32)
