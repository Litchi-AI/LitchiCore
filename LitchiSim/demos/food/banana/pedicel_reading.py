"""Measure the order of neck rupture and body splitting on the undeformed peel."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _section(vertices, faces, axis, offset):
    """Intersect a plane with the rest skin. Return one segment per cut triangle."""
    height = vertices @ axis - offset
    signed = height[faces]
    ids = np.flatnonzero((signed.min(axis=1) < 0) & (signed.max(axis=1) >= 0))
    local, corner = np.where((signed[ids] < 0) != (np.roll(signed[ids], -1, axis=1) < 0))
    row = ids[local]
    first = faces[row, corner]
    last = faces[row, (corner+1) % 3]
    u = -height[first] / (height[last]-height[first])
    points = vertices[first] + u[:, None]*(vertices[last]-vertices[first])
    return points.reshape(-1, 2, 3), 3*row+corner, 3*row+(corner+1) % 3, u


class PedicelReading:
    def __init__(self, vertices, faces, flesh, topology, fibers, origin, axis, tissue):
        self.first_break = np.full(len(topology["edge_faces"]), np.inf)
        self.edges = topology["original_ids"][topology["pairs"][:, 0]].reshape(-1, 2)
        self.vertex_count = len(vertices)
        self.length = topology["edge_lengths"]
        direction = (vertices[self.edges[:, 1]]-vertices[self.edges[:, 0]]) / self.length[:, None]
        stations = (vertices-origin) @ axis
        edge_station = stations[self.edges].mean(axis=1)
        half_width = tissue["half_width_m"] + tissue["transition_m"]
        self.neck = np.abs(edge_station-tissue["center_m"]) <= half_width
        self.transverse = np.abs(direction @ axis) < .55

        # Estimate the centerline locally. Angular spans are sampled in rest space,
        # so a free flap turning in the camera cannot increase measured coverage.
        basis = np.linalg.svd(axis[None, :], full_matrices=True)[2][1:]
        lo = max(stations.min(), tissue["center_m"] - 2*half_width)
        hi = min(stations.max(), tissue["center_m"] + 2*half_width)
        if hi <= lo:
            # A collar placed outside the skin has no local transverse cracks.
            lo, hi = stations.min(), stations.max()
        levels = np.linspace(lo, hi, 19)[1:-1]
        centers = []
        for level in levels:
            segment, *_ = _section(vertices, faces, axis, origin.dot(axis)+level)
            length = np.linalg.norm(segment[:, 1]-segment[:, 0], axis=1)
            centers.append(np.average(segment.mean(axis=1), weights=length, axis=0) @ basis.T)
        xy = vertices @ basis.T - np.column_stack([np.interp(stations, levels, c) for c in np.asarray(centers).T])
        a, b = np.arctan2(xy[:, 1], xy[:, 0])[self.edges].T
        span = (b-a+np.pi) % (2*np.pi) - np.pi
        samples = np.deg2rad(np.arange(-179.5, 180.))
        delta = (samples[None, :]-(a+span/2)[:, None]+np.pi) % (2*np.pi)-np.pi
        self.angular_bins = np.abs(delta) <= np.abs(span[:, None])/2

        body_axis = np.linalg.svd(flesh-flesh.mean(axis=0), full_matrices=False)[2][0]
        if body_axis.dot(axis) < 0:
            body_axis = -body_axis
        self.body_axis = body_axis
        end = (flesh @ body_axis).max()
        self.depth = end - vertices[self.edges].mean(axis=1) @ body_axis
        self.body = self.depth >= .020
        alignment = np.abs(np.einsum("ei,efi->ef", direction, fibers[topology["edge_faces"]])).mean(axis=1)
        self.longitudinal = alignment >= np.cos(np.pi/6)

        seg, self.i, self.j, self.u = _section(vertices, faces, body_axis, end-.025)
        self.segment_length = np.linalg.norm(seg[:, 1]-seg[:, 0], axis=1)
        center = np.average(seg.mean(axis=1), weights=self.segment_length, axis=0)
        basis = np.linalg.svd(body_axis[None, :], full_matrices=True)[2][1:]
        xy = (seg-center) @ basis.T
        az = np.arctan2(xy[..., 1], xy[..., 0])
        step = (az[:, 1]-az[:, 0]+np.pi) % (2*np.pi)-np.pi
        self.order = np.argsort((az[:, 0]+step/2) % (2*np.pi))
        self.flip = step < 0

    def observe(self, broken, time_s):
        self.first_break[broken & ~np.isfinite(self.first_break)] = time_s

    def _arc(self, broken):
        cut = broken & self.neck
        crossed = np.flatnonzero(cut & self.transverse)
        if not len(crossed):
            return 0., 0.
        # Multiple short branches must not count as one continuous crack.
        a, b = self.edges[cut].T
        graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(self.vertex_count, self.vertex_count))
        _, labels = connected_components(graph, directed=False)
        group = labels[self.edges[crossed, 0]]
        arc = self.angular_bins[crossed]
        return float(arc.any(axis=0).mean()), float(max(arc[group==g].any(axis=0).mean() for g in np.unique(group)))

    def reading(self, broken, displacement):
        t_neck = self.first_break[self.neck & self.transverse].min(initial=np.inf)
        t_body = self.first_break[self.body & self.longitudinal].min(initial=np.inf)
        deep = broken & self.body
        frac = self.length[deep & self.longitudinal].sum()/max(self.length[deep].sum(), 1.e-15)
        total, connected = self._arc(broken)
        before, _ = self._arc(self.first_break < t_body) if np.isfinite(t_body) else (0., 0.)

        # Interpolate material-corner displacement on the 25 mm section, including
        # the two independently moving lips at a broken edge. Reject sub-mm slivers.
        end_disp = ((1.-self.u)*displacement[self.i]+self.u*displacement[self.j]).reshape(-1, 2)
        end_disp[self.flip] = end_disp[self.flip, ::-1]
        flags = end_disp >= .004
        den = np.maximum(np.abs(end_disp[:, 1]-end_disp[:, 0]), 1.e-12)
        coverage = np.where(flags.all(axis=1), 1., np.clip((end_disp.max(axis=1)-.004)/den, 0., 1.))
        width = float(self.segment_length @ coverage)
        # Subdivide each segment into pieces above/below the threshold in perimeter order.
        parts = []
        for k in self.order:
            moving = self.segment_length[k]*coverage[k]
            fixed = self.segment_length[k]-moving
            pieces = [(True, moving), (False, fixed)]
            if not flags[k, 0]:
                pieces.reverse()
            for is_moving, length in pieces:
                if length <= 1.e-10:
                    continue
                if parts and parts[-1][0] == is_moving:
                    parts[-1][1] += length
                else:
                    parts.append([is_moving, length])
        if len(parts) > 1 and parts[0][0] == parts[-1][0]:
            parts[0][1] += parts.pop()[1]
        return dict(neck_first_cross_break_s=float(t_neck) if np.isfinite(t_neck) else None,
                    body_first_long_break_s=float(t_body) if np.isfinite(t_body) else None,
                    neck_broken_arc_fraction=total, neck_connected_crack_arc_fraction=connected,
                    neck_arc_before_body_fraction=before, body_longitudinal_crack_fraction=float(frac),
                    body_longitudinal_reach_m=float(self.depth[deep & self.longitudinal].max(initial=0.)),
                    moving_bands_at_25mm=int(sum(moving and length >= .001 for moving, length in parts)),
                    moving_width_at_25mm_m=width)
