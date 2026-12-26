"""Reviewed, source-ID peel markers and rest-space core correspondence."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .geometry import BananaPrepared


@dataclass(frozen=True)
class BananaMarkers:
    root_ids: np.ndarray
    tab_ids: np.ndarray
    grip_ids: np.ndarray
    bond_ids: np.ndarray
    core_face_ids: np.ndarray
    barycentric: np.ndarray
    rest_normals: np.ndarray
    vertex_areas_m2: np.ndarray
    rest_gap_m: np.ndarray


def _ids(values, count: int, label: str) -> np.ndarray:
    ids = np.asarray(values)
    if (ids.ndim != 1 or len(ids) == 0 or ids.dtype.kind not in "iu"
            or ids.min() < 0 or ids.max() >= count or len(np.unique(ids)) != len(ids)):
        raise ValueError(f"{label} requires unique in-range vertex IDs")
    return np.sort(ids.astype(np.int32))


def _check_connected(ids: np.ndarray, faces: np.ndarray, label: str) -> None:
    selected = set(ids.tolist())
    adjacency = {int(i): set() for i in ids}
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            if u in selected and v in selected:
                adjacency[int(u)].add(int(v))
                adjacency[int(v)].add(int(u))
    visited = set()
    stack = [int(ids[0])]
    while stack:
        current = stack.pop()
        if current not in visited:
            visited.add(current)
            stack.extend(adjacency[current] - visited)
    if len(visited) != len(ids):
        raise ValueError(f"{label} must be one connected region")


def _closest_on_triangle(point: np.ndarray, triangle: np.ndarray):
    a, b, c = triangle
    ab, ac = b - a, c - a
    d00, d01, d11 = ab @ ab, ab @ ac, ac @ ac
    denom = d00 * d11 - d01 * d01
    if denom <= 1e-20:
        raise ValueError("degenerate core triangle")
    ap = point - a
    d20, d21 = ap @ ab, ap @ ac
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    bary = np.array([1.0 - v - w, v, w])
    candidates = []
    if np.all(bary >= -1e-12):
        candidates.append(bary)
    for u, v in ((0, 1), (1, 2), (2, 0)):
        edge = triangle[v] - triangle[u]
        t = np.clip(((point - triangle[u]) @ edge) / (edge @ edge), 0.0, 1.0)
        weights = np.zeros(3)
        weights[u] = 1.0 - t
        weights[v] = t
        candidates.append(weights)
    best = min(candidates, key=lambda weights: np.linalg.norm(point - weights @ triangle))
    anchor = best @ triangle
    normal = np.cross(ab, ac)
    normal /= np.linalg.norm(normal)
    return best, normal, float(np.linalg.norm(point - anchor))


def _nearest_core_faces(points: np.ndarray, core_vertices: np.ndarray,
                        core_faces: np.ndarray):
    vertex_faces = [[] for _ in core_vertices]
    for face_id, face in enumerate(core_faces):
        for vertex_id in face:
            vertex_faces[vertex_id].append(face_id)
    used_vertices = np.unique(core_faces)
    tree = cKDTree(core_vertices[used_vertices])
    face_ids, weights, normals, gaps = [], [], [], []
    for point in points:
        _, neighbors = tree.query(point, k=min(8, len(used_vertices)))
        candidates = {face for neighbor in np.atleast_1d(neighbors)
                      for face in vertex_faces[int(used_vertices[neighbor])]}
        if not candidates:
            raise ValueError("core has no candidate triangle near a bond")
        options = []
        for face in candidates:
            bary, normal, gap = _closest_on_triangle(point, core_vertices[core_faces[face]])
            options.append((gap, face, bary, normal))
        gap, face, bary, normal = min(options, key=lambda item: item[0])
        face_ids.append(face)
        weights.append(bary)
        normals.append(normal)
        gaps.append(gap)
    return (np.asarray(face_ids, dtype=np.int32), np.asarray(weights),
            np.asarray(normals), np.asarray(gaps))


def map_markers(strip_vertices: np.ndarray, strip_faces: np.ndarray,
                core_vertices: np.ndarray, core_faces: np.ndarray, *,
                root_ids, tab_ids, grip_ids, bond_ids,
                core_face_original_ids: np.ndarray | None = None) -> BananaMarkers:
    """Validate reviewed regions and map each bond to one core triangle."""
    strip_vertices = np.asarray(strip_vertices, dtype=np.float64)
    strip_faces = np.asarray(strip_faces, dtype=np.int32)
    core_vertices = np.asarray(core_vertices, dtype=np.float64)
    core_faces = np.asarray(core_faces, dtype=np.int32)
    if (strip_vertices.ndim != 2 or strip_vertices.shape[1] != 3 or
            core_vertices.ndim != 2 or core_vertices.shape[1] != 3 or
            strip_faces.ndim != 2 or strip_faces.shape[1] != 3 or
            core_faces.ndim != 2 or core_faces.shape[1] != 3 or
            not np.isfinite(strip_vertices).all() or not np.isfinite(core_vertices).all()):
        raise ValueError("strip/core require finite vertex and triangle arrays")
    count = len(strip_vertices)
    root = _ids(root_ids, count, "root")
    tab = _ids(tab_ids, count, "tab")
    grip = _ids(grip_ids, count, "grip")
    bond = _ids(bond_ids, count, "bond")
    if np.intersect1d(root, tab).size or np.intersect1d(root, bond).size:
        raise ValueError("root must not overlap tab or damageable bond region")
    if not set(grip) <= set(tab):
        raise ValueError("grip must lie in the reviewed tab region")
    for label, ids in (("root", root), ("tab", tab), ("bond", bond)):
        _check_connected(ids, strip_faces, label)
    areas = np.zeros(count, dtype=np.float64)
    triangles = strip_vertices[strip_faces]
    face_areas = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                               triangles[:, 2] - triangles[:, 0]), axis=1)
    if np.any(face_areas <= 1e-14):
        raise ValueError("degenerate strip triangle")
    np.add.at(areas, strip_faces.reshape(-1), np.repeat(face_areas / 3.0, 3))
    if np.any(areas[np.union1d(np.union1d(root, tab), bond)] <= 0):
        raise ValueError("marker has zero surface area")
    if core_faces.min() < 0 or core_faces.max() >= len(core_vertices):
        raise ValueError("core triangle vertex ID out of range")
    if core_face_original_ids is None:
        original_faces = np.arange(len(core_faces), dtype=np.int32)
    else:
        original_faces = np.asarray(core_face_original_ids, dtype=np.int32)
        if original_faces.shape != (len(core_faces),):
            raise ValueError("core face original IDs do not match faces")
    local_faces, weights, normals, gaps = _nearest_core_faces(
        strip_vertices[bond], core_vertices, core_faces)
    return BananaMarkers(root, tab, grip, bond, original_faces[local_faces],
                         weights, normals, areas, gaps)


def load_reviewed_roles(path: Path, *, metric_sha256: str,
                        peel_topology_sha256: str) -> dict:
    roles = json.loads(Path(path).read_text(encoding="utf-8"))
    if (roles.get("metric_sha256") != metric_sha256
            or roles.get("peel_topology_sha256") != peel_topology_sha256):
        raise ValueError("reviewed roles identity does not match metric scene and peel topology")
    if roles.get("reviewed") is not True:
        raise ValueError("marker roles require explicit visual review")
    return roles


def build_markers(prepared: BananaPrepared, *, reviewed_roles: Path) -> BananaMarkers:
    prepared.metric_scene.verify_identity()
    mesh = prepared.prepared.meshes["peel_piece"]
    roles = load_reviewed_roles(reviewed_roles,
                                metric_sha256=prepared.metric_scene.metric_sha256,
                                peel_topology_sha256=mesh.topology_sha256)
    body = prepared.prepared.meshes["body"]
    core = set(prepared.body_components[0].tolist())
    mask = np.asarray([set(face) <= core for face in body.triangles])
    return map_markers(prepared.prepared.initial_vertices("peel_piece"), mesh.triangles,
                       prepared.prepared.initial_vertices("body"), body.triangles[mask],
                       root_ids=roles["root_ids"], tab_ids=roles["tab_ids"],
                       grip_ids=roles["grip_ids"], bond_ids=roles["bond_ids"],
                       core_face_original_ids=np.flatnonzero(mask))


def _largest_connected(ids: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, list[int]]:
    selected = set(np.asarray(ids, dtype=int).tolist())
    adjacency = {int(i): set() for i in selected}
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            if u in selected and v in selected:
                adjacency[int(u)].add(int(v))
                adjacency[int(v)].add(int(u))
    groups = []
    while adjacency:
        seed = next(iter(adjacency))
        seen, stack = set(), [seed]
        while stack:
            vertex = stack.pop()
            if vertex not in seen:
                seen.add(vertex)
                stack.extend(adjacency[vertex] - seen)
        groups.append(sorted(seen))
        for vertex in seen:
            del adjacency[vertex]
    groups.sort(key=lambda values: (-len(values), values[0]))
    return (np.asarray(groups[0], dtype=np.int32) if groups else np.empty(0, dtype=np.int32),
            [len(group) for group in groups])


def suggest_regions(strip_vertices: np.ndarray, strip_faces: np.ndarray,
                    core_vertices: np.ndarray, core_faces: np.ndarray,
                    displacement_hint_m: np.ndarray, *,
                    max_core_gap_m: float = .005) -> dict:
    """Produce review candidates only; no physics code consumes these directly."""
    from .geometry import boundary_edges

    strip = np.asarray(strip_vertices, dtype=np.float64)
    faces = np.asarray(strip_faces, dtype=np.int32)
    hint = np.asarray(displacement_hint_m, dtype=np.float64)
    if (hint.shape != (len(strip),) or not np.isfinite(hint).all()
            or max_core_gap_m <= 0):
        raise ValueError("marker suggestion requires finite shape displacement and positive gap")
    boundary = np.unique(boundary_edges(faces))
    root_seed = int(boundary[np.argmin(hint[boundary])])
    tab_seed = int(np.argmax(hint))
    edge_pairs = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                                         faces[:, [2, 0]])), axis=1)
    edge_pairs = np.unique(edge_pairs, axis=0)
    weight = np.linalg.norm(strip[edge_pairs[:, 0]] - strip[edge_pairs[:, 1]], axis=1)
    graph = coo_matrix((np.r_[weight, weight],
                        (np.r_[edge_pairs[:, 0], edge_pairs[:, 1]],
                         np.r_[edge_pairs[:, 1], edge_pairs[:, 0]])),
                       shape=(len(strip), len(strip))).tocsr()
    from_root = dijkstra(graph, indices=root_seed)
    from_tab = dijkstra(graph, indices=tab_seed)
    span = float(np.max(from_root[np.isfinite(from_root)]))
    root_candidates = np.flatnonzero(from_root <= 0.12 * span)
    tab_candidates = np.flatnonzero(from_tab <= 0.12 * span)
    root, root_islands = _largest_connected(root_candidates, faces)
    tab, tab_islands = _largest_connected(tab_candidates, faces)
    core_gap = _nearest_core_faces(strip, np.asarray(core_vertices),
                                   np.asarray(core_faces))[3]
    eligible = np.flatnonzero((core_gap <= max_core_gap_m)
                              & (from_root < .85 * span)
                              & ~np.isin(np.arange(len(strip)), np.r_[root, tab]))
    bond, bond_islands = _largest_connected(eligible, faces)
    if not len(root) or not len(tab) or not len(bond) or np.intersect1d(root, tab).size:
        raise ValueError("marker suggestion has ambiguous root, tab, or bond region")
    return {"reviewed": False, "root_ids": root.tolist(), "tab_ids": tab.tolist(),
            "grip_ids": tab.tolist(), "bond_ids": bond.tolist(),
            "root_seed": root_seed, "tab_seed": tab_seed,
            "max_core_gap_m": max_core_gap_m,
            "candidate_island_sizes": {"root": root_islands, "tab": tab_islands,
                                       "bond": bond_islands}}


def suggest_markers(prepared: BananaPrepared, *, output_dir: Path) -> tuple[Path, Path]:
    """Write an unreviewed JSON and two-view colored geometry overlay."""
    from PIL import Image, ImageDraw

    prepared.metric_scene.verify_identity()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    body = prepared.prepared.meshes["body"]
    peel = prepared.prepared.meshes["peel_piece"]
    body_world = prepared.prepared.initial_vertices("body")
    strip_world = prepared.prepared.initial_vertices("peel_piece")
    core_ids = prepared.body_components[0]
    core_world = body_world[core_ids]
    remap = np.full(len(body_world), -1, dtype=np.int32)
    remap[core_ids] = np.arange(len(core_ids))
    mask = np.all(remap[body.triangles] >= 0, axis=1)
    core_faces = remap[body.triangles[mask]]
    result = suggest_regions(strip_world, peel.triangles, core_world, core_faces,
                             prepared.peel_displacement_hint_m)
    result.update(metric_sha256=prepared.metric_scene.metric_sha256,
                  peel_topology_sha256=peel.topology_sha256)
    path = output_dir / "candidate_markers.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    center = strip_world.mean(axis=0)
    _, _, basis = np.linalg.svd(strip_world - center, full_matrices=False)
    image = Image.new("RGB", (1200, 620), "#f8fafc")
    draw = ImageDraw.Draw(image)
    groups = [(core_world, "#a0aab7", 2), (strip_world, "#3d86ba", 2),
              (strip_world[result["bond_ids"]], "#edaa32", 5),
              (strip_world[result["root_ids"]], "#d33c43", 6),
              (strip_world[result["tab_ids"]], "#268c55", 6)]
    for panel, axes in enumerate(((basis[0], basis[1]), (basis[0], basis[2]))):
        projections = [((points - center) @ np.column_stack(axes)) for points, _, _ in groups]
        joined = np.vstack(projections[:2])
        lo, hi = joined.min(axis=0), joined.max(axis=0)
        scale = min(520 / max(hi[0] - lo[0], 1e-8), 500 / max(hi[1] - lo[1], 1e-8))
        x0 = 40 + panel * 600
        draw.text((x0, 12), "peel markers: gray core, blue strip, red root, green tab, orange bond",
                  fill="#17202b")
        for points, color, radius in zip(projections,
                                         (entry[1] for entry in groups),
                                         (entry[2] for entry in groups)):
            for x, y in points:
                px = int(x0 + 260 + (x - (lo[0] + hi[0]) / 2) * scale)
                py = int(340 - (y - (lo[1] + hi[1]) / 2) * scale)
                draw.ellipse((px-radius, py-radius, px+radius, py+radius), fill=color)
    preview = output_dir / "candidate_markers.png"
    image.save(preview)
    return path, preview
