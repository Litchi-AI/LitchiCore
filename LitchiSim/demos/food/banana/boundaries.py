"""1:1 official Sharpa collision meshes driven by authored Blender bones."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree, ConvexHull
from scipy.spatial.transform import Rotation, Slerp
import trimesh

from litchisim.blender.data import world_vertices
from litchisim.blender.exchange import rigid_poses
from litchisim import blender as blender_api
from litchisim.engine.backend.newton_deformable_surface import BoxColliderSpec, MeshColliderSpec
from .geometry import BananaPrepared
from .markers import BananaMarkers


OFFICIAL_MJCF = (Path(__file__).resolve().parents[3] / "data/runtime/robots/"
                 "sharpa_wave_official/wave_01/left_sharpa_wave/left_sharpa_wave_with_flange.xml")
VISUAL_SCALE = 0.4474842 / 0.4642478


@dataclass(frozen=True)
class OfficialGeom:
    name: str
    body: str
    mesh_path: Path
    body_from_geom: np.ndarray


def _pose_matrix(position, quaternion_xyzw) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(quaternion_xyzw).as_matrix()
    matrix[:3, 3] = position
    return matrix


def load_official_collision_geoms(mjcf: Path = OFFICIAL_MJCF) -> dict[str, OfficialGeom]:
    """Read contype=1 per-link mesh assets and local geom transforms."""
    mjcf = Path(mjcf).resolve()
    root = ET.parse(mjcf).getroot()
    meshes = {node.attrib["name"]: mjcf.parent / "meshes" / node.attrib["file"]
              for node in root.findall("./asset/mesh")}
    result = {}
    for body in root.findall(".//worldbody//body"):
        for geom in body.findall("geom"):
            if geom.get("contype") != "1" or geom.get("type") != "mesh":
                continue
            name = geom.get("name")
            mesh_path = meshes[geom.attrib["mesh"]]
            pos = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
            wxyz = np.fromstring(geom.get("quat", "1 0 0 0"), sep=" ")
            transform = _pose_matrix(pos, wxyz[[1, 2, 3, 0]])
            result[name] = OfficialGeom(name, body.attrib["name"], mesh_path, transform)
    return result


def verify_visual_collision_frame(collision: OfficialGeom, visual_file: str,
                                  mjcf: Path = OFFICIAL_MJCF) -> None:
    """Require the fitted visual STL and physical STL to share a geom frame."""
    root = ET.parse(mjcf).getroot()
    mesh_files = {item.attrib["name"]: Path(item.attrib["file"]).name.lower()
                  for item in root.findall("./asset/mesh")}
    for body in root.findall(".//worldbody//body"):
        if body.get("name") != collision.body:
            continue
        for geom in body.findall("geom"):
            if (geom.get("contype") == "0" and geom.get("type") == "mesh"
                    and mesh_files.get(geom.get("mesh")) == visual_file.lower()):
                pos = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
                wxyz = np.fromstring(geom.get("quat", "1 0 0 0"), sep=" ")
                visual_transform = _pose_matrix(pos, wxyz[[1, 2, 3, 0]])
                if not np.allclose(visual_transform, collision.body_from_geom, atol=1e-6):
                    raise ValueError(f"{collision.name}: visual/collision MJCF frame mismatch")
                return
    raise ValueError(f"{collision.name}: matching official visual geom not found")


@dataclass(frozen=True)
class LinkCalibration:
    link_from_mesh: np.ndarray
    visual_scale: float
    fit_rms_m: float


def fit_visual_link(official_vertices: np.ndarray, observed_visual_vertices: np.ndarray,
                    world_from_link: np.ndarray, *, expected_visual_scale: float = VISUAL_SCALE,
                    paired_prefix: int | None = None) -> LinkCalibration:
    """Use identical STL vertex ordering to fit one rest bone-to-mesh transform."""
    official = np.asarray(official_vertices, dtype=np.float64)
    observed = np.asarray(observed_visual_vertices, dtype=np.float64)
    if paired_prefix is None and len(official) != len(observed):
        raise ValueError("visual STL and Blender mesh vertex count differ")
    count = len(official) if paired_prefix is None else paired_prefix
    if count < 4 or count > min(len(official), len(observed)):
        raise ValueError("visual fit requires at least four paired vertices")
    x, y = official[:count], observed[:count]
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    a, b = x - xm, y - ym
    u, singular, vt = np.linalg.svd(a.T @ b)
    sign = np.linalg.det(u @ vt)
    row_rotation = u @ np.diag([1.0, 1.0, sign]) @ vt
    scale = float(np.dot(singular, [1.0, 1.0, sign]) / np.sum(a*a))
    translation = ym - scale * xm @ row_rotation
    fitted = scale * x @ row_rotation + translation
    rms = float(np.sqrt(np.mean(np.sum((fitted-y)**2, axis=1))))
    if (abs(scale / expected_visual_scale - 1.0) > .01 or rms > 1e-5):
        raise ValueError(f"visual-to-official hand alignment failed: scale={scale}, rms={rms} m")
    world_from_mesh = np.eye(4)
    world_from_mesh[:3, :3] = row_rotation.T
    world_from_mesh[:3, 3] = translation
    link_from_mesh = np.linalg.inv(world_from_link) @ world_from_mesh
    return LinkCalibration(link_from_mesh, scale, rms)


def fit_visual_link_unordered(official_vertices: np.ndarray,
                              observed_visual_vertices: np.ndarray,
                              world_from_link: np.ndarray, *,
                              expected_visual_scale: float = VISUAL_SCALE) -> LinkCalibration:
    """Rigid ICP fallback when a Blender import changes STL vertex ordering."""
    source = np.asarray(official_vertices, dtype=np.float64)*expected_visual_scale
    target = np.asarray(observed_visual_vertices, dtype=np.float64)
    if (source.ndim != 2 or target.ndim != 2 or source.shape[1] != 3
            or target.shape[1] != 3 or min(len(source), len(target)) < 4
            or not np.isfinite(source).all() or not np.isfinite(target).all()):
        raise ValueError("unordered visual fit requires two finite point clouds")
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    source_basis = np.linalg.eigh((source-source_center).T @ (source-source_center))[1][:, ::-1]
    target_basis = np.linalg.eigh((target-target_center).T @ (target-target_center))[1][:, ::-1]
    starts = []
    for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        row_rotation = source_basis @ np.diag(signs) @ target_basis.T
        if np.linalg.det(row_rotation) > 0:
            starts.append(row_rotation)
        else:
            starts.append(source_basis @ np.diag(signs) @
                          np.diag([1., 1., -1.]) @ target_basis.T)
    count = min(500, len(source), len(target))
    u, _, vt = np.linalg.svd((source[:count]-source[:count].mean(axis=0)).T @
                             (target[:count]-target[:count].mean(axis=0)))
    starts.append(u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt)
    tree = cKDTree(target)
    best = None
    for initial in starts:
        rotation = initial
        translation = target_center-source_center @ rotation
        for _ in range(40):
            _, nearest = tree.query(source @ rotation+translation)
            paired = target[nearest]
            xc, yc = source_center, paired.mean(axis=0)
            u, _, vt = np.linalg.svd((source-xc).T @ (paired-yc))
            next_rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
            next_translation = yc-xc @ next_rotation
            change = np.linalg.norm(next_translation-translation)+np.linalg.norm(next_rotation-rotation)
            rotation, translation = next_rotation, next_translation
            if change < 1e-12:
                break
        residual = tree.query(source @ rotation+translation)[0]
        score = float(np.sqrt(np.mean(residual**2)))
        if best is None or score < best[0]:
            best = (score, rotation, translation)
    score, rotation, translation = best
    if score > .0002:
        raise ValueError(f"unordered visual fit residual {score:.6f} m exceeds 0.2 mm")
    world_from_mesh = np.eye(4)
    world_from_mesh[:3, :3] = rotation.T
    world_from_mesh[:3, 3] = translation
    return LinkCalibration(np.linalg.inv(world_from_link) @ world_from_mesh,
                           expected_visual_scale, score)


def validate_overlay(proxy_vertices: np.ndarray, visual_vertices: np.ndarray, *,
                     max_error_m: float = .002) -> float:
    proxy = np.asarray(proxy_vertices, dtype=float)
    visual = np.asarray(visual_vertices, dtype=float)
    if proxy.shape != visual.shape or proxy.ndim != 2 or proxy.shape[1] != 3:
        raise ValueError("overlay requires matching proxy and visual vertices")
    error = float(np.linalg.norm(proxy-visual, axis=1).max())
    if error > max_error_m:
        raise ValueError(f"fingertip overlay error {error:.6f} m exceeds {max_error_m:.6f} m")
    return error


def mesh_penetration(points: np.ndarray, surface_vertices: np.ndarray,
                     surface_faces: np.ndarray) -> dict:
    """Measure signed interior depth against a closed, outward-facing triangle mesh.

    Ray parity identifies interior proxy vertices. A centroid/radius bound then
    finds their exact nearest surface triangle without an optional R-tree.
    """
    points = np.asarray(points, dtype=np.float64)
    surface = trimesh.Trimesh(vertices=np.asarray(surface_vertices, dtype=np.float64),
                              faces=np.asarray(surface_faces, dtype=np.int32), process=False)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("contact points must be finite 3D vertices")
    if not surface.is_watertight or not surface.is_winding_consistent or surface.volume <= 0:
        raise ValueError("core collider requires closed outward-facing triangles")
    lo, hi = surface.bounds
    candidate = points[np.all((points > lo) & (points < hi), axis=1)]
    if not len(candidate):
        return {"inside_vertex_count": 0, "max_penetration_m": 0.0}
    triangles = surface.triangles
    origin, edge1, edge2 = triangles[:, 0], triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]
    direction = np.array([1.0, .17320508075688773, .07106781186547524])
    direction /= np.linalg.norm(direction)
    pvec = np.cross(direction, edge2)
    det = np.einsum("ij,ij->i", edge1, pvec)
    valid = np.abs(det) > 1e-14
    inverse = np.zeros_like(det)
    inverse[valid] = 1.0 / det[valid]
    interior_parts = []
    for start in range(0, len(candidate), 32):
        chunk = candidate[start:start+32]
        tvec = chunk[:, None, :] - origin[None, :, :]
        u = np.einsum("bfi,fi->bf", tvec, pvec) * inverse
        qvec = np.cross(tvec, edge1[None, :, :])
        v = np.einsum("i,bfi->bf", direction, qvec) * inverse
        t = np.einsum("fi,bfi->bf", edge2, qvec) * inverse
        hits = valid[None, :] & (u >= 0) & (v >= 0) & (u+v <= 1) & (t > 1e-10)
        interior_parts.append(chunk[np.count_nonzero(hits, axis=1) % 2 == 1])
    inside = np.concatenate(interior_parts) if interior_parts else np.empty((0, 3))
    if not len(inside):
        return {"inside_vertex_count": 0, "max_penetration_m": 0.0}
    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles-centers[:, None, :], axis=2).max(axis=1)
    max_radius = float(radii.max())
    center_tree = cKDTree(centers)
    vertex_tree = cKDTree(surface.vertices)
    deepest = 0.0
    for point in inside:
        upper = float(vertex_tree.query(point)[0])
        candidates = np.asarray(center_tree.query_ball_point(point, upper+max_radius), dtype=int)
        lower = np.linalg.norm(centers[candidates]-point, axis=1)-radii[candidates]
        candidates = candidates[lower <= upper+1e-12]
        nearest = trimesh.triangles.closest_point(
            triangles[candidates], np.broadcast_to(point, (len(candidates), 3)))
        deepest = max(deepest, float(np.linalg.norm(nearest-point, axis=1).min()))
    return {"inside_vertex_count": int(len(inside)), "max_penetration_m": deepest}


def scan_two_finger_gap(tab_world_m: np.ndarray, times_s: np.ndarray,
                        thumb: tuple["PoseTrack", np.ndarray],
                        index: tuple["PoseTrack", np.ndarray], *,
                        threshold_m: float = .003) -> dict:
    """Find the closest simultaneous thumb/index approach over the full timeline."""
    tab = np.asarray(tab_world_m, dtype=np.float64)
    times = np.asarray(times_s, dtype=np.float64)
    if (tab.ndim != 3 or tab.shape[0] != len(times) or tab.shape[2] != 3
            or tab.shape[1] == 0 or not np.isfinite(tab).all()
            or not np.isfinite(times).all() or threshold_m <= 0):
        raise ValueError("pinch scan needs finite frame-aligned tab vertices")
    best = None
    for sample, time_s in zip(tab, times):
        distances = []
        for track, mesh_vertices in (thumb, index):
            position, quat = track.pose_at(float(time_s))
            world = Rotation.from_quat(quat).apply(mesh_vertices) + position
            distances.append(float(cKDTree(world).query(sample)[0].min()))
        score = max(distances)
        if best is None or score < best[0]:
            best = (score, float(time_s), distances)
    return {"ready": best[0] <= threshold_m,
            "best_max_gap_m": best[0], "best_time_s": best[1],
            "thumb_gap_m": best[2][0], "index_gap_m": best[2][1],
            "threshold_m": threshold_m}


def apply_reviewed_contact_offsets(boxes: dict[str, BoxColliderSpec], *,
                                   banana_min_z_m: float, correction: dict | None,
                                   clearance_m: float = .0005):
    """Only a sourced support-height correction can unlock static contact."""
    shifted = dict(boxes)
    if correction is not None:
        if correction.get("reviewed") is not True or not correction.get("evidence"):
            raise ValueError("contact correction requires reviewed measurement evidence")
        for name in ("table", "plate"):
            key = f"{name}_top_delta_m"
            delta = correction.get(key)
            if delta is None or not np.isfinite(delta) or delta > 0:
                raise ValueError(f"contact correction requires finite downward {key}")
            old = shifted[name]
            shifted[name] = replace(old, position=(old.position[0], old.position[1],
                                                   old.position[2] + float(delta)))
    gaps = {name: float(banana_min_z_m - (box.position[2] + box.half_extents[2]))
            for name, box in shifted.items()}
    qa = {"support_gap_m": gaps,
          "contact_ready": correction is not None and all(gap >= clearance_m for gap in gaps.values()),
          "contact_correction_evidence": None if correction is None else correction["evidence"]}
    return shifted, qa


@dataclass(frozen=True)
class PoseTrack:
    times: np.ndarray
    positions: np.ndarray
    quaternions_xyzw: np.ndarray
    link_from_mesh: np.ndarray

    def pose_at(self, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        times = np.asarray(self.times, dtype=float)
        if times.ndim != 1 or len(times) < 2 or time_s < times[0] or time_s > times[-1]:
            raise ValueError("boundary time outside sampled trajectory")
        positions = np.asarray(self.positions, dtype=float)
        quats = np.asarray(self.quaternions_xyzw, dtype=float)
        if positions.shape != (len(times), 3) or quats.shape != (len(times), 4):
            raise ValueError("boundary pose track shape mismatch")
        right = int(np.searchsorted(times, time_s, side="right"))
        left = min(max(right - 1, 0), len(times) - 2)
        right = left + 1
        alpha = (time_s-times[left]) / (times[right]-times[left])
        position = (1-alpha)*positions[left] + alpha*positions[right]
        rotation = Slerp(times[left:right+1], Rotation.from_quat(quats[left:right+1]))([time_s])[0]
        world_from_mesh = _pose_matrix(position, rotation.as_quat()) @ self.link_from_mesh
        return world_from_mesh[:3, 3], Rotation.from_matrix(world_from_mesh[:3, :3]).as_quat()


@dataclass
class BananaBoundaries:
    tracks: dict[str, PoseTrack]
    meshes: dict[str, tuple[np.ndarray, np.ndarray]]
    qa: dict
    static_boxes: dict[str, BoxColliderSpec] = field(default_factory=dict)

    def pose_at(self, alias: str, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        return self.tracks[alias].pose_at(time_s)

    def collider_specs(self) -> list[MeshColliderSpec | BoxColliderSpec]:
        if not self.qa.get("contact_ready", False):
            raise ValueError(self.qa.get("contact_gate_reason",
                                         "contact boundaries require a reviewed table/plate correction"))
        first_time = next(iter(self.tracks.values())).times[0]
        colliders = []
        for alias, (vertices, faces) in self.meshes.items():
            position, quaternion = self.pose_at(alias, float(first_time))
            colliders.append(MeshColliderSpec(alias, vertices, faces,
                tuple(position), tuple(quaternion), kinematic=True))
        colliders.extend(self.static_boxes.values())
        return colliders


def _visual_mesh(name: str, prepared: BananaPrepared, frame: int):
    data = prepared.boundary_visuals
    index = data.frames.index(frame)
    return world_vertices(data.objects[name], index)


def build_boundaries(prepared: BananaPrepared, markers: BananaMarkers) -> BananaBoundaries:
    """Fit both 1:1 left-hand-model proxy sets and a prescribed fruit core."""
    if not isinstance(markers, BananaMarkers):
        raise TypeError("reviewed BananaMarkers are required")
    prepared.metric_scene.verify_identity()
    official = load_official_collision_geoms()
    source = OFFICIAL_MJCF.parent / "meshes"
    parts = {
        "thumb_tip": ("left_thumb_DP", "left_thumb_elastomer", "elastomer_HB1_TH.STL",
                      "SHARPA__visual__left_thumb_DP__left_thumb_DP__geom_2"),
        "index_tip": ("left_index_DP", "left_index_elastomer", "elastomer_HB1_4F.STL",
                      "SHARPA__visual__left_index_DP__left_index_elastomer_visual"),
        "palm": ("left_hand_C_MC", "left_hand_C_MC", "left_hand_C_MC_visual_.STL",
                 "SHARPA__visual__left_hand_C_MC__left_hand_C_MC_visual"),
    }
    motion = prepared.prepared.motion.motion
    times = prepared.prepared.times
    tracks = {}
    meshes = {}
    overlays = {}
    for side, suffix in (("right", ""), ("left", ".001")):
        for part, (bone, geom_name, visual_file, visual_base) in parts.items():
            alias = f"{side}_{part}"
            geom = official[geom_name]
            if geom.body != bone:
                raise ValueError(f"{geom_name}: MJCF collision body differs from bound bone")
            verify_visual_collision_frame(geom, visual_file)
            positions, quats = motion.get_pose(alias)
            fit_index = motion.frames.index(0)
            bone0 = _pose_matrix(positions[fit_index], quats[fit_index])
            official_visual = trimesh.load_mesh(source / visual_file, process=True)
            visual_name = visual_base + suffix
            observed = _visual_mesh(visual_name, prepared, 0)
            calibration = fit_visual_link(official_visual.vertices, observed, bone0,
                                           paired_prefix=500 if part == "palm" else None)
            track = PoseTrack(times, positions, quats, calibration.link_from_mesh)
            tracks[alias] = track
            collision = trimesh.load_mesh(geom.mesh_path, process=True)
            if not collision.is_watertight:
                raise ValueError(f"{geom_name}: official collision mesh is not watertight")
            meshes[alias] = (np.asarray(collision.vertices * calibration.visual_scale,
                                      dtype=np.float32),
                             np.asarray(collision.faces, dtype=np.int32))
            errors = {}
            for frame in prepared.boundary_visuals.frames:
                sample_time = float(times[motion.frames.index(frame)])
                position, quaternion = track.pose_at(sample_time)
                predicted = Rotation.from_quat(quaternion).apply(
                    official_visual.vertices * calibration.visual_scale) + position
                visual = _visual_mesh(visual_name, prepared, frame)
                if part != "palm":
                    errors[str(frame)] = validate_overlay(predicted, visual)
                else:
                    errors[str(frame)] = float(cKDTree(predicted).query(visual)[0].max())
            overlays[alias] = errors
    body = prepared.prepared.meshes["body"]
    positions, quats, _ = rigid_poses(body)
    core0_world = prepared.prepared.initial_vertices("body")[prepared.body_components[0]]
    core0_pose = _pose_matrix(positions[0], quats[0])
    core_local = (np.linalg.inv(core0_pose) @ np.c_[core0_world, np.ones(len(core0_world))].T).T[:, :3]
    remap = np.full(body.vertices.shape[1], -1, dtype=np.int32)
    remap[prepared.body_components[0]] = np.arange(len(core_local))
    mask = np.all(remap[body.triangles] >= 0, axis=1)
    tracks["fruit_core"] = PoseTrack(times, positions, quats, np.eye(4))
    meshes["fruit_core"] = (core_local.astype(np.float32), remap[body.triangles[mask]])
    boxes = {}
    for alias, object_name in (("table", "Extruded.001"), ("plate", "Plane")):
        points = _visual_mesh(object_name, prepared, 0)
        lo, hi = points.min(axis=0), points.max(axis=0)
        boxes[alias] = BoxColliderSpec(alias, tuple((hi-lo)/2),
                                       tuple((hi+lo)/2), kinematic=False)
    frame0 = prepared.prepared.frames.index(0)
    banana_min_z = min(float(world_vertices(prepared.prepared.meshes[alias], frame0)[:, 2].min())
                       for alias in ("body", "peel_piece"))
    boxes, contact_qa = apply_reviewed_contact_offsets(
        boxes, banana_min_z_m=banana_min_z,
        correction=prepared.calibration.get("reviewed_contact_correction"))
    penetration = {}
    max_penetration = 0.0
    for frame in prepared.boundary_visuals.frames:
        sample_time = float(times[motion.frames.index(frame)])
        core_position, core_quaternion = tracks["fruit_core"].pose_at(sample_time)
        core_vertices = Rotation.from_quat(core_quaternion).apply(core_local) + core_position
        frame_measurements = {}
        for alias in tracks:
            if alias == "fruit_core":
                continue
            position, quaternion = tracks[alias].pose_at(sample_time)
            proxy = Rotation.from_quat(quaternion).apply(meshes[alias][0]) + position
            measurement = mesh_penetration(proxy, core_vertices, meshes["fruit_core"][1])
            frame_measurements[alias] = measurement
            max_penetration = max(max_penetration, measurement["max_penetration_m"])
        penetration[str(frame)] = frame_measurements
    pinch = {}
    for side in ("right", "left"):
        tab = prepared.reference_peel_world_m[:, markers.tab_ids]
        pinch[side] = scan_two_finger_gap(tab, times,
            (tracks[f"{side}_thumb_tip"], meshes[f"{side}_thumb_tip"][0]),
            (tracks[f"{side}_index_tip"], meshes[f"{side}_index_tip"][0]))
        pinch[side]["best_frame"] = int(motion.frames[np.argmin(np.abs(times-pinch[side]["best_time_s"]))])
    contact_ready = contact_qa["contact_ready"] and max_penetration <= .001
    gate_reason = ("contact boundaries require a reviewed table/plate correction"
                   if not contact_qa["contact_ready"] else
                   f"hand/core penetration {max_penetration:.6f} m exceeds 0.001000 m"
                   if max_penetration > .001 else None)
    qa = {"overlay_max_error_m": overlays,
          "source_contact_overlap_m": prepared.geometry_qa["source_contact_overlap_m"],
          "model_chirality": {"right": "official left model", "left": "official left model"},
          **contact_qa,
          "hand_core_penetration_m": penetration,
          "max_hand_core_penetration_m": max_penetration,
          "two_finger_tab_scan": pinch,
          "grip_kinematics_ready": pinch["right"]["ready"],
          "contact_ready": contact_ready,
          "contact_gate_reason": gate_reason}
    return BananaBoundaries(tracks, meshes, qa, boxes)


def add_full_hand_colliders(prepared: BananaPrepared, boundaries: BananaBoundaries,
                            *, blender: Path) -> BananaBoundaries:
    """Fit every official hand collision link to the corresponding visible mesh.

    This derives rigid transforms from the source scene and keeps the original
    bone trajectories; it does not silently repair an intersecting trajectory.
    """
    scene_objects = blender_api.inspect(prepared.metric_scene.path, blender=blender)["objects"]
    visible_names = [item["name"] for item in scene_objects
                     if item["type"] == "MESH" and item["name"].startswith("SHARPA__visual__")]
    official = load_official_collision_geoms()
    mjcf_root = ET.parse(OFFICIAL_MJCF).getroot()
    asset_files = {node.get("name"): node.get("file") for node in mjcf_root.findall("./asset/mesh")}
    bodies = {node.get("name"): node for node in mjcf_root.findall(".//worldbody//body")}

    def visual_for(geom: OfficialGeom) -> tuple[str, str]:
        body = bodies[geom.body]
        if geom.name == "left_thumb_elastomer":
            visual_geom = None
            visual_file = "elastomer_HB1_TH.STL"
            prefix = f"SHARPA__visual__{geom.body}__{geom.body}__geom_2"
        else:
            visual_geom = geom.name + "_visual"
            matching = [node for node in body.findall("geom") if node.get("name") == visual_geom]
            if len(matching) != 1:
                raise ValueError(f"{geom.name}: unique official visual counterpart missing")
            visual_file = Path(asset_files[matching[0].get("mesh")]).name
            prefix = f"SHARPA__visual__{geom.body}__{visual_geom}"
        matches = sorted(name for name in visible_names if name.startswith(prefix[:60]))
        if len(matches) != 2:
            raise ValueError(f"{geom.name}: expected two Blender visual instances, got {matches}")
        verify_visual_collision_frame(geom, visual_file)
        return visual_file, matches

    selections = {}
    for geom in official.values():
        if geom.name in ("left_hand_C_MC", "left_thumb_elastomer", "left_index_elastomer"):
            continue
        visual_file, pair = visual_for(geom)
        for side, visual_name in zip(("right", "left"), pair):
            selections[(side, geom.name)] = (geom, visual_file, visual_name)
    observed = blender_api.read(prepared.metric_scene.path, frames=(0,),
                                objects=tuple(sorted({item[2] for item in selections.values()})),
                                geometry="evaluated", blender=blender)
    motion = prepared.prepared.motion.motion
    fit_errors = {}
    rebuilt = []
    tracks = dict(boundaries.tracks)
    meshes = dict(boundaries.meshes)
    for (side, geom_name), (geom, visual_file, visual_name) in selections.items():
        pose_alias = f"{side}_link_{geom.body}"
        if geom.body == "left_hand_C_MC":
            pose_alias = f"{side}_palm"
        positions, quaternions = motion.get_pose(pose_alias)
        first = motion.frames.index(0)
        bone0 = _pose_matrix(positions[first], quaternions[first])
        visual_stl = trimesh.load_mesh(OFFICIAL_MJCF.parent / "meshes" / visual_file,
                                       process=True)
        actual = world_vertices(observed.objects[visual_name], 0)
        pair_count = (None if len(visual_stl.vertices) == len(actual)
                      else min(500, len(visual_stl.vertices), len(actual)))
        try:
            calibration = fit_visual_link(visual_stl.vertices, actual, bone0,
                                          paired_prefix=pair_count)
        except ValueError:
            try:
                calibration = fit_visual_link_unordered(visual_stl.vertices, actual, bone0)
            except ValueError as exc:
                raise ValueError(f"{side}/{geom_name}/{visual_name}: official visual "
                                 f"{len(visual_stl.vertices)} vertices, Blender "
                                 f"{len(actual)}") from exc
        collision = trimesh.load_mesh(geom.mesh_path, process=True)
        if not collision.is_watertight:
            hull = ConvexHull(collision.vertices)
            collision = trimesh.Trimesh(vertices=collision.vertices,
                                        faces=hull.simplices, process=True)
            collision.fix_normals()
            if not collision.is_watertight or collision.volume <= 0:
                raise ValueError(f"{geom_name}: watertight collision rebuild failed")
            rebuilt.append(f"{side}_geom_{geom_name}")
        alias = f"{side}_geom_{geom_name}"
        tracks[alias] = PoseTrack(prepared.prepared.times, positions, quaternions,
                                  calibration.link_from_mesh)
        meshes[alias] = (np.asarray(collision.vertices * calibration.visual_scale,
                                  dtype=np.float32),
                         np.asarray(collision.faces, dtype=np.int32))
        fit_errors[alias] = calibration.fit_rms_m
    qa = dict(boundaries.qa)
    qa["full_hand_fit_rms_m"] = fit_errors
    qa["full_hand_convex_hull_rebuilt"] = rebuilt
    qa["full_hand_collision_count"] = len(fit_errors) + 6
    return BananaBoundaries(tracks, meshes, qa, boundaries.static_boxes)
