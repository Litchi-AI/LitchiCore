"""Scores of a bag sequence on what the review looks at, per frame:

- penetration: points inside the bin or the contents (signed distance to their closed meshes by winding number,
  the contents risen as in that sequence), per collider, and the deepest one;
- crossings: collider edges through the bag's surface (the rim or a paper ball poking through the film between
  its vertices) and surface edges through a collider, which the point test misses;
- flicker: |x(f+1) - 2 x(f) + x(f-1)| per point [mm], p95 / p99, also per film band (hem h >= 0.56 m, rim zone
  0.40-0.56, body below) on the simulated film;
- speed |x(f+1) - x(f)| [mm/frame]; crumple: share of interior edges with a dihedral angle above 40 degrees;
- mouth: extent of the top boundary in x and y [mm] (the cinch); bottom: lowest point above the bin floor [mm];
- stretch: p99 of the film's edge strain against the flat rest.

    python -m demos.laboratory.trash_bag.metrics GEOMETRY.npz RECORD.npz OUT.json [--reference BAG.pc2]

``--reference`` scores the Blender bag's PC2 cache the same way (its frame 1 is the simulation's start), with the
record's contents rise.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

from . import shot
from .mesh import boundary_vertices, edges, interior_edges

BANDS = {"hem": (0.56, 1.0), "rim": (0.40, 0.56), "body": (-1.0, 0.40)}
KEY_FRAMES = (1, 48, 96, 120, 135, 150, 165, 180, 200, 216)


def read_pc2(path):
    with open(path, "rb") as fh:
        head = fh.read(32)
        n_pts = int(np.frombuffer(head[16:20], "<i4")[0])
        n_s = int(np.frombuffer(head[28:32], "<i4")[0])
        return np.frombuffer(fh.read(), dtype="<f4").reshape(n_s, n_pts, 3)


def stretch_p99(points, pairs, rest):
    """p99 of |edge| / rest - 1 over the film's edges."""
    return float(np.percentile(np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1) / rest - 1, 99))


@wp.kernel
def signed_distance(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), shift: wp.vec3, max_dist: float,
                    out: wp.array(dtype=float)):
    """Signed distance of each point to the mesh moved by shift (negative inside)."""
    i = wp.tid()
    p = pts[i] - shift
    d = max_dist
    q = wp.mesh_query_point_sign_winding_number(mesh, p, max_dist)  # the normal test flips near open edges
    if q.result:
        d = wp.length(p - wp.mesh_eval_position(mesh, q.face, q.u, q.v)) * q.sign
    out[i] = d


@wp.kernel
def crossings(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), edges: wp.array2d(dtype=int), shift: wp.vec3,
              out: wp.array(dtype=int)):
    """1 where edge e (of points shifted by shift) passes through mesh."""
    e = wp.tid()
    a = pts[edges[e, 0]] + shift
    d = pts[edges[e, 1]] + shift - a
    length = wp.length(d)
    out[e] = 0
    if length > 1.0e-9:
        if wp.mesh_query_ray(mesh, a, d / length, length).result:
            out[e] = 1


class Solids:
    """The shot's bin and contents (world, frame 1) as Warp meshes; the contents rise by dz."""

    def __init__(self, geometry, device=None):
        self.device = wp.get_device(device)
        self.items = {}
        for name in shot.SOLIDS:
            v = np.asarray(geometry[f"{name}@1:v"], np.float32)
            t = np.asarray(geometry[f"{name}@1:t"], np.int32)
            e = edges(t)
            points = wp.array(v, dtype=wp.vec3, device=self.device)
            self.items[name] = dict(points=points, lifted=name != "TB_bin", edge_count=len(e),
                                    mesh=wp.Mesh(points=points, indices=wp.array(t.flatten(), dtype=wp.int32,
                                                                                 device=self.device),
                                                 support_winding_number=True),
                                    edges=wp.array(e.astype(np.int32), dtype=int, device=self.device),
                                    hits=wp.zeros(len(e), dtype=int, device=self.device))

    def inside(self, points, dz, tolerance=0.0005):
        """(points deeper than tolerance inside any solid, deepest [m], {solid: [count, deepest mm]})."""
        pts =wp.array(np.asarray(points, np.float32), dtype=wp.vec3, device=self.device)
        dist = wp.empty(len(points), dtype=float, device=self.device)
        total, deepest, per = 0, 0.0, {}
        for name, s in self.items.items():
            shift = wp.vec3(0.0, 0.0, float(dz) if s["lifted"] else 0.0)
            wp.launch(signed_distance, dim=len(points), inputs=[s["mesh"].id, pts, shift, 0.05, dist],
                      device=self.device)
            d = dist.numpy()
            n_in = int((d < -tolerance).sum())
            total += n_in
            deepest = min(deepest, float(d.min()))
            if n_in:
                per[name.replace("TB_contents_", "").replace("TB_", "")] = [n_in, round(-float(d.min()) * 1000.0, 1)]
        return total, -deepest, per

    def crossing_counts(self, points, triangles, dz):
        """{solid: (its edges through the surface, surface edges through it)} for one frame."""
        tri =np.asarray(triangles, np.int32)
        bag_edges = edges(tri)
        bag_pts = wp.array(np.asarray(points, np.float32), dtype=wp.vec3, device=self.device)
        bag_mesh = wp.Mesh(points=bag_pts, indices=wp.array(tri.flatten(), dtype=wp.int32, device=self.device))
        bag_edges_wp = wp.array(bag_edges.astype(np.int32), dtype=int, device=self.device)
        bag_hits = wp.zeros(len(bag_edges), dtype=int, device=self.device)
        out = {}
        for name, s in self.items.items():
            rise = float(dz) if s["lifted"] else 0.0
            wp.launch(crossings, dim=s["edge_count"],
                      inputs=[bag_mesh.id, s["points"], s["edges"], wp.vec3(0.0, 0.0, rise), s["hits"]],
                      device=self.device)
            wp.launch(crossings, dim=len(bag_edges),  # the collider at its frame: shift the bag instead
                      inputs=[s["mesh"].id, bag_pts, bag_edges_wp, wp.vec3(0.0, 0.0, -rise), bag_hits],
                      device=self.device)
            poke, into = int(s["hits"].numpy().sum()), int(bag_hits.numpy().sum())
            if poke or into:
                out[name.replace("TB_contents_", "").replace("TB_", "")] = (poke, into)
        return out


def score(name, frames, tri, solids, mouth, dz, physical=None, h=None, with_crossings=True):
    """frames: (F, N, 3) world positions; mouth: vertex ids of the top boundary; dz: (F,) contents rise;
    physical, h: (F, M, 3) positions of the simulated film and each one's film height (flicker per band)."""
    quad = interior_edges(tri)
    out = dict(name=name, frames=len(frames), points=int(frames.shape[1]), per_frame=[])
    for f, x in enumerate(frames):
        inside, deepest, per_solid = solids.inside(x, dz[f])
        a, b, c, e = (x[quad[:, k]] for k in range(4))
        n1, n2 = np.cross(b - a, c - a), np.cross(e - a, b - a)
        cos = np.einsum("ij,ij->i", n1, n2) / np.maximum(np.linalg.norm(n1, axis=1) * np.linalg.norm(n2, axis=1), 1e-12)
        row = dict(frame=f + 1, inside=inside, deepest_mm=round(deepest * 1000.0, 2),
                   crumple=round(float((cos < np.cos(np.radians(40.0))).mean()), 4),
                   mouth_x_mm=round(float(np.ptp(x[mouth, 0])) * 1000.0, 1),
                   mouth_y_mm=round(float(np.ptp(x[mouth, 1])) * 1000.0, 1),
                   mouth_z_mm=round(float(x[mouth, 2].mean() - shot.FLOOR) * 1000.0, 1),
                   bottom_mm=round(float(x[:, 2].min() - shot.FLOOR) * 1000.0, 1),
                   contents_dz_mm=round(float(dz[f]) * 1000.0, 1), inside_by=per_solid)
        if with_crossings:
            cross = solids.crossing_counts(x, tri, dz[f])
            row.update(crossings=sum(p + i for p, i in cross.values()), crossings_by=cross)
        if 0 < f < len(frames) - 1:
            d2 = np.linalg.norm(frames[f + 1] - 2.0 * x + frames[f - 1], axis=1) * 1000.0
            row.update(flicker_p95=round(float(np.percentile(d2, 95)), 3), flicker_p99=round(float(np.percentile(d2, 99)), 3))
            if physical is not None:
                q2 = np.linalg.norm(physical[f + 1] - 2.0 * physical[f] + physical[f - 1], axis=1) * 1000.0
                for band, (lo, hi) in BANDS.items():
                    row[f"flicker_p95_{band}"] = round(float(np.percentile(q2[(h >= lo) & (h < hi)], 95)), 3)
        if f < len(frames) - 1:
            v = np.linalg.norm(frames[f + 1] - x, axis=1) * 1000.0
            row.update(speed_p95=round(float(np.percentile(v, 95)), 2), speed_max=round(float(v.max()), 2))
        out["per_frame"].append(row)
    rows = out["per_frame"]
    for key in ("flicker_p95", "flicker_p99", "speed_p95") + tuple(f"flicker_p95_{b}" for b in BANDS):
        vals = [r[key] for r in rows if key in r]
        if vals:
            out[key + "_median"] = round(float(np.median(vals)), 3)
            out[key + "_max"] = round(float(np.max(vals)), 3)
    out["inside_max"] = max(r["inside"] for r in rows)
    out["deepest_mm_max"] = max(r["deepest_mm"] for r in rows)
    out["crumple_mean"] = round(float(np.mean([r["crumple"] for r in rows])), 4)
    if with_crossings:
        out["crossings_total"] = sum(r["crossings"] for r in rows)
    return out


def score_record(geometry, record, device=None):
    """Scores of a render_ovrtx.py record (its render points, and its film for flicker and, every 12 frames,
    stretch)."""
    frames, base = record["points"].astype(np.float64), record["base"].astype(np.float64)
    tri = record["triangles"]
    mouth = boundary_vertices(tri)  # the top is open and the bottom is welded
    result = score("simulated", frames, tri, Solids(geometry, device), mouth, record["contents_dz"], base, record["h"])
    for k, row in enumerate(result["per_frame"]):
        if k % 12 == 0 or k == len(base) - 1:
            row["stretch_p99"] = round(stretch_p99(base[k], record["rest_pairs"], record["rest_lengths"]), 4)
    return result


def score_reference(geometry, pc2, dz, device=None):
    """The Blender bag (its PC2 cache from frame 1) scored the same way, without crossings; dz: the contents'
    rise per frame (a record's, held after its last frame)."""
    m = geometry["bag:matrix_world"]
    frames = read_pc2(pc2).astype(np.float64) @ m[:3, :3].T + m[:3, 3]
    tri = geometry["bag:t"]
    mouth = np.intersect1d(boundary_vertices(tri), np.flatnonzero(geometry["bag:h_arc"] > 0.5))
    dz = np.pad(dz, (0, max(0, len(frames) - len(dz))), mode="edge")
    return score("blender", frames, tri, Solids(geometry, device), mouth, dz, frames, geometry["bag:h_arc"],
                 with_crossings=False)


def failures(rows, verification, inside_key):
    """What a sequence must show, from per-frame rows (frame, inside, deepest_mm, mouth_x/y_mm, bottom_mm; crossings
    and stretch_p99 where scored): the mouth cinched once due, at most ``verification[inside_key]`` points inside a
    collider, no crossings, the bag above the bin floor and the hem band intact. Returns the failed checks."""
    v, out = verification, []
    closed = [r for r in rows if r["frame"] >= v["closed_from_frame"]]
    if closed:
        x, y = max(r["mouth_x_mm"] for r in closed), max(r["mouth_y_mm"] for r in closed)
        if x > v["max_closed_mouth_x_mm"] or y > v["max_closed_mouth_y_mm"]:
            out.append(f"mouth not cinched: up to {x:.0f} x {y:.0f} mm after the gather")
    inside = max(r["inside"] for r in rows)
    if inside > v[inside_key]:
        out.append(f"{inside} points inside a collider (deepest {max(r['deepest_mm'] for r in rows):.1f} mm)")
    crossings = sum(r.get("crossings", 0) for r in rows)
    if crossings > v["max_crossings"]:
        out.append(f"{crossings} surface crossings")
    bottom = min(r["bottom_mm"] for r in rows)
    if bottom < v["min_bottom_mm"]:
        out.append(f"the bag reaches {bottom:.1f} mm from the bin floor")
    stretch = max((r["stretch_p99"] for r in rows if "stretch_p99" in r), default=0.0)
    if stretch > v["max_stretch_p99"]:
        out.append(f"film strain p99 {stretch:.3f} (the hem band tore)")
    return out


def summary(result):
    """The review's key numbers of one scored sequence."""
    rows = {r["frame"]: r for r in result["per_frame"]}
    keys = ["flicker_p95_median", "flicker_p95_hem_median", "flicker_p95_rim_median", "flicker_p95_body_median",
            "speed_p95_median", "inside_max", "deepest_mm_max", "crumple_mean", "crossings_total"]
    return dict(name=result["name"], **{k: result.get(k) for k in keys},
                bottom_mm={f: rows[f]["bottom_mm"] for f in KEY_FRAMES if f in rows},
                mouth_mm={f: (rows[f]["mouth_x_mm"], rows[f]["mouth_y_mm"]) for f in (140, 150, 165, 180, 216) if f in rows})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("geometry", type=Path)
    parser.add_argument("record", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path, help="the Blender bag's PC2 cache")
    args = parser.parse_args(argv)
    wp.init()
    geometry = dict(np.load(args.geometry))
    record = np.load(args.record)
    results = [score_record(geometry, record)]
    if args.reference:
        results.append(score_reference(geometry, args.reference, record["contents_dz"]))
    args.out.write_text(json.dumps(results))
    for r in results:
        print(json.dumps(summary(r)))


if __name__ == "__main__":
    main()
