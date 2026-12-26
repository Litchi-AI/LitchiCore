"""Original-ID banana mesh topology and metric-scene preparation."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

from litchisim import blender as blender_api
from litchisim.blender.data import SceneData, world_vertices
from litchisim.blender.exchange import PreparedSimulation
from .bindings import build_binding
from .metric_scene import MetricScene


def connected_components(vertex_count: int, triangles: np.ndarray) -> tuple[np.ndarray, ...]:
    """Triangle adjacency components in original mesh vertex IDs."""
    faces = np.asarray(triangles, dtype=np.int64)
    if vertex_count < 1 or faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError("mesh requires vertices and triangle faces")
    if faces.min() < 0 or faces.max() >= vertex_count:
        raise ValueError("triangle vertex ID out of range")
    parent = np.arange(vertex_count)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in faces:
        ra = find(a)
        parent[find(b)] = ra
        parent[find(c)] = ra
    groups = {}
    for vertex in range(vertex_count):
        groups.setdefault(find(vertex), []).append(vertex)
    return tuple(np.asarray(ids, dtype=np.int32) for ids in
                 sorted(groups.values(), key=lambda ids: (-len(ids), ids[0])))


def boundary_edges(triangles: np.ndarray) -> np.ndarray:
    faces = np.asarray(triangles, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("triangles must have shape (N, 3)")
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                                    faces[:, [2, 0]])), axis=1)
    unique, count = np.unique(edges, axis=0, return_counts=True)
    if np.any(count > 2):
        raise ValueError("nonmanifold edge appears in more than two triangles")
    return unique[count == 1].astype(np.int32)


def verify_reference_extents(scene_vertices: np.ndarray,
                             official_vertices: np.ndarray) -> np.ndarray:
    """Compare imported Panda link size with its repository visual OBJ."""
    scene = np.asarray(scene_vertices, dtype=float)
    official = np.asarray(official_vertices, dtype=float)
    if (scene.ndim != 2 or official.ndim != 2 or scene.shape[1] != 3
            or official.shape[1] != 3 or not np.isfinite(scene).all()
            or not np.isfinite(official).all()):
        raise ValueError("Panda reference requires finite 3D vertices")
    reference = np.sort(np.ptp(official, axis=0))
    if np.any(reference <= 0):
        raise ValueError("official Panda reference has zero extent")
    ratios = np.sort(np.ptp(scene, axis=0)) / reference
    if np.max(np.abs(ratios-1)) >= .01:
        raise ValueError(f"official Panda link size mismatch: {ratios}")
    return ratios


def validate_surface_topology(vertices: np.ndarray, faces: np.ndarray, *,
                              closed: bool) -> dict:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or
            faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or
            not np.isfinite(vertices).all() or faces.min() < 0 or
            faces.max() >= len(vertices)):
        raise ValueError("surface vertices/faces are invalid")
    triangle = vertices[faces]
    areas = .5 * np.linalg.norm(np.cross(triangle[:, 1]-triangle[:, 0],
                                         triangle[:, 2]-triangle[:, 0]), axis=1)
    if np.min(areas) <= 1e-14:
        raise ValueError("surface contains degenerate triangles")
    edge = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                                   faces[:, [2, 0]])), axis=1)
    _, counts = np.unique(edge, axis=0, return_counts=True)
    if np.max(counts) > 2:
        raise ValueError("surface contains nonmanifold edges")
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if not mesh.is_winding_consistent:
        raise ValueError("surface has inconsistent face winding")
    if closed and not mesh.is_watertight:
        raise ValueError("closed core is not watertight")
    if closed and mesh.volume <= 0:
        raise ValueError("closed core has inverted face winding")
    return {"watertight": bool(mesh.is_watertight),
            "min_triangle_area_m2": float(areas.min()),
            "volume_m3": float(mesh.volume) if closed else None}


@dataclass
class BananaPrepared:
    metric_scene: MetricScene
    prepared: PreparedSimulation
    body_components: tuple[np.ndarray, ...]
    peel_boundary_edges: np.ndarray
    geometry_qa: dict
    calibration: Mapping
    peel_displacement_hint_m: np.ndarray
    boundary_visuals: SceneData
    reference_peel_world_m: np.ndarray
    reference_body_world_m: np.ndarray | None = None


def prepare_banana(metric_scene: MetricScene, *, calibration: Mapping,
                   blender: Path) -> BananaPrepared:
    metric_scene.verify_identity()
    binding = build_binding(meters_per_unit=1.0)
    prepared = blender_api.prepare_simulation(
        metric_scene.path, binding=binding, frames="complete",
        objects=("body", "peel_piece"), geometry="base", blender=blender)
    body, peel = prepared.meshes["body"], prepared.meshes["peel_piece"]
    components = connected_components(body.vertices.shape[1], body.triangles)
    if [len(part) for part in components] != [3842, 3089, 4]:
        raise ValueError("banana body components differ from audited source")
    peel_parts = connected_components(peel.vertices.shape[1], peel.triangles)
    if len(peel_parts) != 1 or len(peel_parts[0]) != 1495:
        raise ValueError("banana peel topology differs from audited source")
    peel_boundary = boundary_edges(peel.triangles)
    if len(peel_boundary) != 106:
        raise ValueError("banana peel boundary differs from audited source")
    topology = {}
    body_world = prepared.initial_vertices("body")
    for label, ids, closed in (("fruit_core", components[0], True),
                               ("remaining_skin", components[1], False)):
        remap = np.full(len(body_world), -1, dtype=np.int32)
        remap[ids] = np.arange(len(ids))
        local = remap[body.triangles]
        local = local[np.all(local >= 0, axis=1)]
        topology[label] = validate_surface_topology(body_world[ids], local, closed=closed)
    topology["peel_piece"] = validate_surface_topology(
        prepared.initial_vertices("peel_piece"), peel.triangles, closed=False)
    reference_links = blender_api.read(
        metric_scene.path, frames=(0,),
        objects=("Link-0.001", "Link-0.002", "Link-1.001", "Link-1.002"),
        geometry="base", blender=blender)
    official_link = (Path(__file__).resolve().parents[3] /
                     "data/runtime/robots/franka_panda/meshes/visual/link1.obj")
    official_vertices = trimesh.load_mesh(official_link, process=False).vertices
    panda_ratios = []
    for name in ("Link-1.001", "Link-1.002"):
        panda_ratios.extend(verify_reference_extents(
            reference_links.objects[name].vertices[0], official_vertices).tolist())
    base_centers = [world_vertices(reference_links.objects[name], 0).mean(axis=0)
                    for name in ("Link-0.001", "Link-0.002")]
    overlap = float(metric_scene.qa["source_contact_overlap_m"])
    qa = {"component_sizes": [len(v) for v in components],
          "peel_boundary_edges": len(peel_boundary),
          "core_watertight": topology["fruit_core"]["watertight"],
          "surface_topology": topology,
          "panda_reference_extent_ratios": panda_ratios,
          "panda_base_link_center_separation_m": float(np.linalg.norm(base_centers[0]-base_centers[1])),
          "source_contact_overlap_m": overlap,
          "contact_ready": False}
    reference = blender_api.read(metric_scene.path, frames="complete",
                                 objects=("xiangjiaopi", "xiangjiaopi.001"), geometry="evaluated",
                                 blender=blender)
    strip_track = reference.objects["xiangjiaopi.001"]
    displacement = np.linalg.norm(strip_track.vertices[-1] - strip_track.vertices[0], axis=1)
    reference_peel_world = np.stack(
        [world_vertices(strip_track, index) for index in range(len(reference.frames))])
    body_track = reference.objects["xiangjiaopi"]
    reference_body_world = np.stack(
        [world_vertices(body_track, index) for index in range(len(reference.frames))])
    visuals = blender_api.read(
        metric_scene.path, frames=(0, 75, 180, 230, 354), geometry="evaluated",
        objects=("SHARPA__visual__left_thumb_DP__left_thumb_DP__geom_2",
                 "SHARPA__visual__left_index_DP__left_index_elastomer_visual",
                 "SHARPA__visual__left_hand_C_MC__left_hand_C_MC_visual",
                 "SHARPA__visual__left_thumb_DP__left_thumb_DP__geom_2.001",
                 "SHARPA__visual__left_index_DP__left_index_elastomer_visual.001",
                 "SHARPA__visual__left_hand_C_MC__left_hand_C_MC_visual.001",
                 "Extruded.001", "Extruded.002", "Plane"), blender=blender)
    return BananaPrepared(metric_scene, prepared, components, peel_boundary, qa,
                          calibration, displacement, visuals, reference_peel_world,
                          reference_body_world)


def _aabb(points: np.ndarray) -> dict:
    return {"min_m": points.min(axis=0).tolist(),
            "max_m": points.max(axis=0).tolist(),
            "dimensions_m": np.ptp(points, axis=0).tolist()}


def _fruit_shape_estimate(core: np.ndarray) -> dict:
    """Approximate curved mesh centerline and middle-section perimeter."""
    center = core.mean(axis=0)
    _, _, basis = np.linalg.svd(core-center, full_matrices=False)
    longitudinal = (core-center) @ basis[0]
    edges = np.linspace(longitudinal.min(), longitudinal.max(), 33)
    centroids = []
    girths = []
    for low, high in zip(edges[:-1], edges[1:]):
        section = core[(longitudinal >= low) & (longitudinal < high)]
        if len(section) < 6:
            continue
        centroids.append(section.mean(axis=0))
        if low >= edges[10] and high <= edges[22]:
            plane = (section-center) @ basis[1:].T
            girths.append(float(ConvexHull(plane).area))
    if len(centroids) < 10 or not girths:
        raise ValueError("fruit mesh is too sparse for curved-length/girth estimate")
    return {"curve_length_m": float(np.linalg.norm(np.diff(centroids, axis=0), axis=1).sum()),
            "mid_girth_m": float(np.median(girths)),
            "method": "32 PCA-axis surface slices; centerline centroid sum and median midsection 2D convex-hull perimeter; mesh estimate, not a target-fruit measurement"}


def write_geometry_manifest(prepared: BananaPrepared, output_dir: Path) -> tuple[Path, Path]:
    """Persist reviewed original-ID component roles and a two-view role preview."""
    from PIL import Image, ImageDraw

    prepared.metric_scene.verify_identity()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "geometry_roles.json"
    preview = output_dir / "geometry_components.png"
    if path.exists() or preview.exists():
        raise FileExistsError("geometry role manifest/preview already exists")
    body = prepared.prepared.meshes["body"]
    peel = prepared.prepared.meshes["peel_piece"]
    body_world = prepared.prepared.initial_vertices("body")
    strip_world = prepared.prepared.initial_vertices("peel_piece")
    labels = ("fruit_core", "remaining_skin", "render_only_quad")
    components = {}
    for label, ids in zip(labels, prepared.body_components):
        selected = np.isin(body.triangles, ids).all(axis=1)
        points = body_world[ids]
        components[label] = {"vertex_ids": ids.tolist(),
                             "vertex_count": len(ids),
                             "face_count": int(selected.sum()),
                             "aabb": _aabb(points)}
    frame0 = prepared.boundary_visuals.frames.index(0)
    supports = {alias: _aabb(world_vertices(prepared.boundary_visuals.objects[obj], frame0))
                for alias, obj in (("tabletop", "Extruded.001"),
                                   ("table_leg", "Extruded.002"), ("plate", "Plane"))}
    supports["table_foot_to_top_m"] = (
        supports["tabletop"]["max_m"][2]-supports["table_leg"]["min_m"][2])
    motion = prepared.prepared.motion.motion
    motion0 = motion.frames.index(0)
    right_base = motion.get_pose("right_base")[0][motion0]
    left_base = motion.get_pose("left_base")[0][motion0]
    manifest = {
        "raw_source_sha256": prepared.metric_scene.raw_sha256,
        "metric_scene_sha256": prepared.metric_scene.metric_sha256,
        "banana_mesh_identity": prepared.metric_scene.qa["banana_mesh_identity"],
        "scale_factor": prepared.metric_scene.scale,
        "units": {"length": "m", "time": "s", "coordinates": "right-handed Z-up"},
        "frames": [int(prepared.prepared.frames[0]), int(prepared.prepared.frames[-1])],
        "roles": {"dynamic": ["peel_piece"],
                  "kinematic": ["fruit_core", "remaining_skin", "Panda.001", "Panda.002",
                                "SHARPA_WAVE_RIG", "SHARPA_WAVE_RIG.001"],
                  "static": ["tabletop", "plate"],
                  "render_only": ["render_only_quad", "MetricOverviewCamera", "MetricPeelCloseupCamera"],
                  "unused": ["27 hidden source SHARPA_COLLISION meshes"]},
        "body_components": components,
        "peel_piece": {"vertex_ids": list(range(len(strip_world))),
                       "vertex_count": len(strip_world),
                       "face_count": len(peel.triangles),
                       "boundary_edge_count": len(prepared.peel_boundary_edges),
                       "aabb": _aabb(strip_world)},
        "fruit_shape_mesh_estimate": _fruit_shape_estimate(body_world[prepared.body_components[0]]),
        "supports": supports,
        "panda_rig_origin_separation_m": float(np.linalg.norm(right_base-left_base)),
        "panda_base_link_center_separation_m":
            prepared.geometry_qa["panda_base_link_center_separation_m"],
        "geometry_qa": prepared.geometry_qa,
        "calibration": dict(prepared.calibration),
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    center = body_world[prepared.body_components[0]].mean(axis=0)
    _, _, basis = np.linalg.svd(body_world[prepared.body_components[0]]-center,
                                full_matrices=False)
    groups = [(body_world[prepared.body_components[0]], "#718096", "closed fruit core"),
              (body_world[prepared.body_components[1]], "#d38b20", "remaining skin"),
              (body_world[prepared.body_components[2]], "#be477e", "render-only quad"),
              (strip_world, "#157f96", "dynamic peel strip")]
    canvas = Image.new("RGB", (1200, 940), "#f8fafc")
    draw = ImageDraw.Draw(canvas)
    for panel in range(4):
        axes = (basis[0], basis[1]) if panel < 2 else (basis[0], basis[2])
        projection = [(points-center) @ np.column_stack(axes) for points, _, _ in groups]
        joined = np.vstack(projection)
        lo, hi = joined.min(axis=0), joined.max(axis=0)
        scale = min(535/max(hi[0]-lo[0], 1e-9), 405/max(hi[1]-lo[1], 1e-9))
        x0 = 10+(panel % 2)*600
        y0 = 10+(panel // 2)*465
        draw.rectangle((x0, y0, x0+580, y0+445), outline="#bdc6d0")
        draw.text((x0+12, y0+10), f"{groups[panel][2]}: {len(groups[panel][0])} original vertices",
                  fill="#17202b")
        for index in [item for item in range(4) if item != panel] + [panel]:
            points = projection[index]
            color = groups[index][1] if index == panel else "#d5dbe2"
            radius = 5 if index == panel and index == 2 else 2 if index == panel else 1
            for x, y in points:
                px = int(x0+290+(x-(lo[0]+hi[0])/2)*scale)
                py = int(y0+235-(y-(lo[1]+hi[1])/2)*scale)
                draw.ellipse((px-radius, py-radius, px+radius, py+radius), fill=color)
    canvas.save(preview)
    return path, preview
