"""Fit the compliant white pith and its breakable bonds to the unloaded flesh."""
import numpy as np
import trimesh


def flesh_interface(vertices, normals, core, core_faces, layer, skin_thickness):
    """Return inner-face offsets, contact clearances, bonded area weights and added mass."""
    full = float(layer["full_contact_distance_m"])
    fade = float(layer["contact_transition_m"])
    free = float(layer["free_pith_depth_m"])
    density = float(layer["density_kg_m3"])
    values = np.asarray([full, fade, free, density])
    if not np.isfinite(values).all() or values.min() <= 0 or free < skin_thickness/2:
        raise ValueError("expected positive pith dimensions and density, with clearance for the outer skin")
    flesh = trimesh.Trimesh(core, core_faces, process=False)
    closest, distances, _ = trimesh.proximity.closest_point(flesh, vertices)
    # The stalk extends past the end of the flesh. The pith becomes a free
    # lining there, and the contact area tapers to zero over the same region.
    u = np.clip((distances-full)/fade, 0., 1.)
    weight = 1.-u*u*(3.-2.*u)
    offsets = weight[:, None]*(closest-vertices) - (1.-weight[:, None])*free*normals
    clearance = weight*distances + (1.-weight)*free
    extra_mass = density*np.maximum(np.linalg.norm(offsets, axis=1)-skin_thickness/2, 0.)
    return offsets, clearance, weight, extra_mass


def exposed_flesh(flesh, body_axis, surfaces):
    """Measure exposed fruit using outward rays from three samples on each flesh triangle."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    depth = (flesh.vertices @ body_axis).max() - flesh.triangles_center @ body_axis
    body = (depth > .010) & (flesh.area_faces > 1.e-12)
    triangles = flesh.triangles[body]
    # Three-point triangle quadrature. Start just inside the flesh to allow
    # for small contact indentations in the compliant foundation.
    centroids = triangles.mean(axis=1, keepdims=True)
    origins = (0.5 * triangles + 0.5 * centroids).reshape(-1, 3)
    normals = np.repeat(flesh.face_normals[body], 3, axis=0)
    origins -= 0.0005 * normals

    triangles = np.concatenate([points.reshape(-1, 3, 3) for points in surfaces])
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    vertices = triangles[(cross * cross).sum(axis=1) > 1.e-24].reshape(-1, 3)
    skin = trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3), process=False)
    # Chunk the CPU ray queries to bound temporary triangle-intersection storage.
    hidden = np.empty(len(origins), dtype=bool)
    for start in range(0, len(origins), 768):
        chunk = slice(start, start + 768)
        hidden[chunk] = skin.ray.intersects_any(origins[chunk], normals[chunk])
    visible_area = np.zeros(len(flesh.faces))
    visible_area[body] = (~hidden).reshape(-1, 3).mean(axis=1) * flesh.area_faces[body]
    exposed = visible_area.sum()

    largest = 0.
    if exposed > 0.:
        adjacent = flesh.face_adjacency
        pairs = adjacent[(visible_area[adjacent] > 0.).all(axis=1)]
        graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(visible_area), len(visible_area)))
        _, labels = connected_components(graph, directed=False)
        largest = np.bincount(labels, weights=visible_area).max() / exposed
    return dict(exposed_flesh_area_m2=float(exposed),
                exposed_flesh_area_fraction=float(exposed / flesh.area_faces[body].sum()),
                largest_exposed_patch_fraction=float(largest))


def surface_fit(core, core_faces, direction, pose, quat, outer, inner, walls, ids, reference, report):
    """Run the original ray coverage and triangle proximity tests on a snapshot."""
    from scipy.spatial.transform import Rotation

    to_local = Rotation.from_quat(quat).inv()
    flesh = trimesh.Trimesh(core, core_faces, process=False)
    surfaces = [to_local.apply(layer - pose) for layer in (outer, inner, walls)]
    report.update(exposed_flesh(flesh, direction, surfaces))
    if not np.any(ids):
        return {**report, "attached_inner_gap_p95_m": None, "attached_inner_penetration_p95_m": None,
                "attached_peel_thickness_median_m": None}
    inner_tri = inner.reshape(-1,3,3)[ids]
    outer_tri = outer.reshape(-1,3,3)[ids]
    center = inner_tri.mean(axis=1)
    center = to_local.apply(center-pose)
    closest, _, face = trimesh.proximity.closest_point(flesh, center)
    signed = np.einsum("ij,ij->i",center-closest,flesh.face_normals[face])
    # Area-weighted quantiles avoid the dense end caps dominating the measurements.
    area = np.linalg.norm(np.cross(reference[:,1]-reference[:,0], reference[:,2]-reference[:,0]),axis=1)
    def quantile(values, fraction):
        order = np.argsort(values)
        return float(values[order[np.searchsorted(np.cumsum(area[order]), fraction*area.sum())]])
    gap = quantile(np.maximum(signed,0.), .95)
    penetration = quantile(np.maximum(-signed,0.), .95)
    thickness = quantile(np.linalg.norm(inner_tri-outer_tri,axis=2).mean(axis=1), .50)
    return {**report, "attached_inner_gap_p95_m": gap,
            "attached_inner_penetration_p95_m": penetration, "attached_peel_thickness_median_m": thickness}
