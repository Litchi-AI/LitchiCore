"""Sparse, curvature-dependent pressure footprints for resolved Newton forces."""
from dataclasses import dataclass
import math

import numpy as np
import warp as wp


@dataclass(frozen=True)
class MeshContactPatchConfig:
    """Effective contact parameters for a convex fingertip and a smooth indenter.

    effective_modulus_pa includes both materials. pad_radius_m is the local
    radius of the fingertip. max_semiaxis_m bounds the small-contact model.
    """

    effective_modulus_pa: float = 4.0e6
    pad_radius_m: float = 0.012
    max_semiaxis_m: float = 0.005
    sample_pairs: int = 32

    def __post_init__(self):
        for value in (self.effective_modulus_pa, self.pad_radius_m, self.max_semiaxis_m):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError("contact patch dimensions and modulus must be positive and finite")
        if type(self.sample_pairs) is not int or self.sample_pairs < 1:
            raise ValueError("sample_pairs must be a positive integer")

    def disk_samples(self):
        # P(r) = 1 - (1-r²)^(3/2) for p(r) proportional to sqrt(1-r²).
        # Pair each point with its negative to preserve the first force moment.
        k = np.arange(self.sample_pairs, dtype=np.float64)
        r = np.sqrt(1.0 - (1.0 - (k + 0.5) / len(k)) ** (2.0 / 3.0))
        angle = k * math.pi * (math.sqrt(5.0) - 1.0) / 2.0
        xy = np.column_stack((r * np.cos(angle), r * np.sin(angle)))
        return np.concatenate((xy, -xy)).astype(np.float32)


def _face_curvature(vertices, triangles):
    """Fit the symmetric derivative of the vertex normal in each face plane."""
    points, vertex_ids = np.unique(vertices, axis=0, return_inverse=True)
    faces = vertex_ids.reshape(-1)[triangles]
    xyz = points[faces]
    edge1, edge2 = xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]
    area_normals = np.cross(edge1, edge2)
    # Closed collision meshes can have either global winding.
    if np.sum((xyz[:, 0] - points.mean(axis=0)) * area_normals) < 0:
        area_normals *= -1

    def unit(vectors):
        return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-20)

    vertex_normals = np.zeros_like(points)
    for corner in range(3):
        np.add.at(vertex_normals, faces[:, corner], area_normals)
    normals = unit(vertex_normals)[faces]
    u = unit(edge1)
    v = np.cross(unit(area_normals), u)
    basis = np.stack((u, v), axis=2)
    edges = np.stack((edge1, edge2), axis=1) @ basis
    differences = (normals[:, 1:] - normals[:, :1]) @ basis
    operator = np.linalg.pinv(edges, rcond=1e-6) @ differences
    values, directions = np.linalg.eigh(0.5 * (operator + operator.transpose(0, 2, 1)))
    # Concave and degenerate directions use the pad-against-plane radius.
    return np.maximum(values, 0.0), (basis @ directions)[:, :, 0]


class MeshCurvatureTable:
    """Static collision geometry shared by instances at the same metric scale."""

    def __init__(self, model, counterpart_bodies):
        sources = getattr(model, "shape_source", ())
        count = model.shape_body.shape[0]
        ids = np.zeros(count, dtype=np.uint64)
        offsets = np.full(count, -1, dtype=np.int32)
        curvature, axes = [], []
        cache = {}
        self.meshes = []
        size = 0
        if any(hasattr(source, "vertices") for source in sources):
            bodies = model.shape_body.numpy()
            scales = model.shape_scale.numpy()
            selected = np.isin(bodies, counterpart_bodies)
            if getattr(model, "shape_flags", None) is not None:
                from newton import ShapeFlags
                selected &= (model.shape_flags.numpy() & int(ShapeFlags.COLLIDE_SHAPES)) != 0
            for i in np.flatnonzero(selected):
                source = sources[i]
                if not hasattr(source, "vertices") or not hasattr(source, "indices"):
                    continue
                key = (id(source), tuple(scales[i]))
                if key not in cache:
                    points = np.asarray(source.vertices, dtype=np.float64) * scales[i]
                    faces = np.asarray(source.indices, dtype=np.int32).reshape(-1, 3)
                    values, directions = _face_curvature(points, faces)
                    mesh = wp.Mesh(
                        points=wp.array(points, dtype=wp.vec3, device=model.device),
                        indices=wp.array(faces.ravel(), dtype=int, device=model.device),
                    )
                    self.meshes.append(mesh)
                    cache[key] = (mesh.id, size)
                    size += len(faces)
                    curvature.append(values)
                    axes.append(directions)
                ids[i], offsets[i] = cache[key]
        self.ids = wp.array(ids, dtype=wp.uint64, device=model.device)
        self.offsets = wp.array(offsets, dtype=int, device=model.device)
        self.curvatures = wp.array(np.concatenate(curvature) if curvature else np.empty((0, 2)),
                                   dtype=wp.vec2, device=model.device)
        self.axes = wp.array(np.concatenate(axes) if axes else np.empty((0, 3)),
                             dtype=wp.vec3, device=model.device)


@wp.func
def _contact_face(shape: int, point_body: wp.vec3, transforms: wp.array(dtype=wp.transform),
                  mesh_ids: wp.array(dtype=wp.uint64), offsets: wp.array(dtype=int)):
    if shape >= 0 and offsets[shape] >= 0:
        point = wp.transform_point(wp.transform_inverse(transforms[shape]), point_body)
        query = wp.mesh_query_point_no_sign(mesh_ids[shape], point, 1.0e6)
        if query.result:
            return offsets[shape] + query.face
    return -1


@wp.kernel(enable_backward=False)
def find_contact_faces(count: wp.array(dtype=int), shape0: wp.array(dtype=int),
                       shape1: wp.array(dtype=int), point0: wp.array(dtype=wp.vec3),
                       point1: wp.array(dtype=wp.vec3), transforms: wp.array(dtype=wp.transform),
                       mesh_ids: wp.array(dtype=wp.uint64), offsets: wp.array(dtype=int),
                       faces: wp.array(dtype=wp.vec2i)):
    i = wp.tid()
    if i < count[0]:
        faces[i] = wp.vec2i(_contact_face(shape0[i], point0[i], transforms, mesh_ids, offsets),
                            _contact_face(shape1[i], point1[i], transforms, mesh_ids, offsets))


@wp.func
def ellipsoid_curvature(point: wp.vec3, radii: wp.vec3):
    """Principal curvatures of the implicit ellipsoid at the projected contact."""
    inverse = wp.vec3(1.0 / radii[0], 1.0 / radii[1], 1.0 / radii[2])
    diagonal = wp.cw_mul(inverse, inverse)
    axis = wp.vec3(1.0, 0.0, 0.0)
    values = wp.vec2(0.0)
    distance = wp.length(wp.cw_mul(point, inverse))
    if distance > 1.0e-8:
        gradient = wp.cw_mul(point / distance, diagonal)
        normal = wp.normalize(gradient)
        if wp.abs(normal[0]) > 0.9:
            axis = wp.vec3(0.0, 1.0, 0.0)
        u = wp.normalize(axis - wp.dot(axis, normal) * normal)
        v = wp.cross(normal, u)
        h = diagonal / wp.length(gradient)
        a = wp.dot(u, wp.cw_mul(h, u))
        b = wp.dot(u, wp.cw_mul(h, v))
        c = wp.dot(v, wp.cw_mul(h, v))
        gap = wp.sqrt((a - c) * (a - c) + 4.0 * b * b)
        values = wp.vec2(wp.max(0.0, (a + c - gap) * 0.5), (a + c + gap) * 0.5)
        axis = u
        if gap > 1.0e-6:
            angle = 0.5 * wp.atan2(-2.0 * b, c - a)
            axis = wp.cos(angle) * u + wp.sin(angle) * v
    return values, axis


@wp.func
def patch_offset(
    sample: wp.vec2, normal: wp.vec3, axis: wp.vec3, curvature: wp.vec2,
    force_n: float, pad_radius: float, modulus: float, limit: float,
):
    # Local quadratic gaps set the aspect ratio. The Hertz sphere law sets
    # the geometric mean radius. The barrel extension is an approximation.
    r_short = 1.0 / (1.0 / pad_radius + curvature[1])
    r_long = 1.0 / (1.0 / pad_radius + curvature[0])
    long_dir = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(normal[0]) > 0.9:
        long_dir = wp.vec3(0.0, 1.0, 0.0)
    long_dir = wp.normalize(long_dir - normal * wp.dot(long_dir, normal))
    if curvature[1] > curvature[0]:
        tangent = axis - normal * wp.dot(axis, normal)
        if wp.length_sq(tangent) > 1.0e-8:
            long_dir = wp.normalize(tangent)
    a0 = wp.pow(0.75 * force_n * wp.sqrt(r_long * r_short) / modulus, 1.0 / 3.0)
    stretch = wp.pow(r_long / r_short, 0.25)
    return (long_dir * (sample[0] * wp.min(limit, a0 * stretch))
            + wp.cross(normal, long_dir) * (sample[1] * wp.min(limit, a0 / stretch)))
