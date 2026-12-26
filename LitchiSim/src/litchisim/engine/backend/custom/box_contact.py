"""CUDA validation of convex box contact witnesses before constraint assembly."""

import mujoco as mj
import numpy as np
import warp as wp
from newton.geometry import collide_box_box

from .device import cuda_device


@wp.func
def _face_depth(
    delta: wp.vec3,
    first: wp.mat33,
    extents: wp.vec3,
    second: wp.mat33,
    other: wp.vec3,
):
    # Each face normal gives an upper bound on the minimum translation.
    x = wp.transpose(first) * delta
    axes = wp.transpose(first) * second
    depth = extents - wp.abs(x)
    for j in range(3):
        depth[j] += wp.dot(wp.abs(axes[j]), other)
    return wp.min(depth[0], wp.min(depth[1], depth[2]))


@wp.func
def _bound(delta: wp.vec3, ra: wp.mat33, ha: wp.vec3, rb: wp.mat33, hb: wp.vec3):
    # Allow for float32 differences between the support and clipping paths.
    tol = 4.0e-6 * (1.0 + wp.length(delta) + wp.length(ha) + wp.length(hb))
    return (
        wp.min(_face_depth(delta, ra, ha, rb, hb), _face_depth(delta, rb, hb, ra, ha))
        + tol
    )


@wp.kernel(enable_backward=False)
def _check(
    boxes: wp.array(dtype=int),
    centers: wp.array2d(dtype=wp.vec3),
    axes: wp.array2d(dtype=wp.mat33),
    half: wp.array2d(dtype=wp.vec3),
    active: wp.array(dtype=int),
    world: wp.array(dtype=int),
    pair: wp.array(dtype=wp.vec2i),
    dist: wp.array(dtype=float),
    count: wp.array(dtype=int),
    queue: wp.array(dtype=int),
):
    j = wp.tid()
    if j >= active[0] or dist[j] >= 0.0:
        return
    a, b = pair[j][0], pair[j][1]
    # 0 = non-box, 1 = other box, 2 = selected box.
    if boxes[a] + boxes[b] < 3:
        return
    e = world[j]
    ha, hb = half[e % half.shape[0], a], half[e % half.shape[0], b]
    ra, rb = axes[e, a], axes[e, b]
    delta = centers[e, b] - centers[e, a]
    if -dist[j] > _bound(delta, ra, ha, rb, hb):
        queue[wp.atomic_add(count, 0, 1)] = j


@wp.kernel(enable_backward=False)
def _rebuild(
    count: wp.array(dtype=int),
    queue: wp.array(dtype=int),
    stride: int,
    centers: wp.array2d(dtype=wp.vec3),
    axes: wp.array2d(dtype=wp.mat33),
    half: wp.array2d(dtype=wp.vec3),
    world: wp.array(dtype=int),
    pair: wp.array(dtype=wp.vec2i),
    slot: wp.array(dtype=int),
    dist: wp.array(dtype=float),
    point: wp.array(dtype=wp.vec3),
    frame: wp.array(dtype=wp.mat33),
):
    for i in range(wp.tid(), count[0], stride):
        j = queue[i]
        e = world[j]
        a, b = pair[j][0], pair[j][1]
        h = e % half.shape[0]
        # Newton clips the oriented boxes using all face and edge axes.
        depths, points, normals = collide_box_box(
            centers[e, a],
            axes[e, a],
            half[h, a],
            centers[e, b],
            axes[e, b],
            half[h, b],
        )
        # An almost parallel clipping edge can generate an outlier on this
        # path too. Accept only geometrically possible witnesses.
        bound = _bound(
            centers[e, b] - centers[e, a],
            axes[e, a],
            half[h, a],
            axes[e, b],
            half[h, b],
        )
        valid = int(0)
        for k in range(8):
            if -bound <= depths[k] < 0.0:
                depths[valid] = depths[k]
                points[valid] = points[k]
                normals[valid] = normals[k]
                valid += 1
        # Keep the original record if the second test is inconclusive.
        if valid == 0:
            continue
        # Preserve the native manifold's slot count. Additional samples on
        # a clipped edge interpolate both position and signed gap.
        m = slot[j] % valid
        p, d = points[m], depths[m]
        if slot[j] >= valid and valid >= 2:
            u = 1.0 / float(slot[j] - valid + 2)
            p = wp.lerp(points[0], points[1], u)
            d = wp.lerp(depths[0], depths[1], u)
        normal = wp.normalize(normals[m])
        ref = wp.vec3(0.0, 1.0, 0.0)
        if wp.abs(normal[1]) >= 0.5:
            ref = wp.vec3(0.0, 0.0, 1.0)
        tangent = wp.normalize(ref - wp.dot(ref, normal) * normal)
        dist[j] = d
        point[j] = p
        frame[j] = wp.matrix_from_rows(normal, tangent, wp.cross(normal, tangent))


class BoxContacts:
    """MuJoCo Warp contactfilter callback for zero-margin box pairs.

    Select one or more box geom IDs. Pairs containing a selected box and
    another box are checked against their current poses and half-extents.
    The queue covers the original contact capacity and stays on CUDA.
    """

    def __init__(self, model, data, ids):
        device = cuda_device(data.qpos.device)
        boxes = np.asarray(model.geom_type == mj.mjtGeom.mjGEOM_BOX, np.int32)
        for i in ids:
            if i < 0 or i >= len(boxes) or boxes[i] == 0:
                raise ValueError("Expected a box geometry index")
            boxes[i] = 2
        self.boxes = wp.array(boxes, dtype=int, device=device)
        self.count = wp.zeros(1, dtype=int, device=device)
        self.queue = wp.empty(data.naconmax, dtype=int, device=device)

    def __call__(self, model, data):
        self.count.zero_()
        c = data.contact
        geom = [data.geom_xpos, data.geom_xmat, model.geom_size]
        wp.launch(
            _check,
            data.naconmax,
            inputs=[
                self.boxes,
                *geom,
                data.nacon,
                c.worldid,
                c.geom,
                c.dist,
                self.count,
                self.queue,
            ],
            device=self.count.device,
        )
        stride = min(2048, data.naconmax)
        wp.launch(
            _rebuild,
            stride,
            inputs=[
                self.count,
                self.queue,
                stride,
                *geom,
                c.worldid,
                c.geom,
                c.geomcollisionid,
                c.dist,
                c.pos,
                c.frame,
            ],
            device=self.count.device,
        )
