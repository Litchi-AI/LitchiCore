"""Device measurements and fracture decisions for independent wax-apple cuts."""

import warp as wp

from litchisim.engine.backend.custom.voxel_components import _root

from .device_control import D, Geometry, HandState, _local, _pad, _tool_pose
from .device_observe import Samples, _box_clearance
from .device_visibility import _segment, _triangle

wp.set_module_options({"enable_backward": False})


@wp.struct
class Measurements:
    center: wp.array(dtype=wp.vec3d)
    path: wp.array2d(dtype=wp.vec3d)
    edges: wp.array3d(dtype=wp.vec3)
    boxes: wp.array2d(dtype=wp.transformd)
    clearance: wp.array(dtype=D)
    closest: wp.array(dtype=D)
    support: wp.array(dtype=D)
    min_support: wp.array(dtype=D)
    grip_error: wp.array(dtype=D)
    aligned: wp.array(dtype=D)
    visible2: wp.array(dtype=D)
    first_gap: wp.array(dtype=D)
    held: wp.array(dtype=int)
    loaded: wp.array(dtype=int)
    support_lost: wp.array(dtype=int)
    seen: wp.array(dtype=int)
    peak_push: wp.array(dtype=D)
    failure: wp.array(dtype=int)
    active: wp.array(dtype=int)
    frame: wp.array(dtype=int)
    damage_frames: wp.array(dtype=int)
    check: wp.array(dtype=int)
    separated: wp.array(dtype=int)
    separation: wp.array(dtype=float)
    coverage: wp.array(dtype=int)


@wp.kernel
def reset(ids: wp.array(dtype=wp.int64), initial_center: wp.vec3d, m: Measurements):
    i = wp.tid()
    e = int(ids[i])
    m.center[e] = initial_center
    m.closest[e] = D(1.e30)
    m.min_support[e] = D(1.e30)
    m.visible2[e] = D(1.e30)
    m.first_gap[e] = D(-1.)
    m.support_lost[e] = 0
    m.seen[e] = 0
    m.peak_push[e] = D(0.)
    m.failure[e] = 0
    m.frame[e] = 0
    m.damage_frames[e] = 0
    m.separated[e] = 0
    m.separation[e] = 0.
    m.coverage[e] = 0
    m.check[e] = 0
    m.active[e] = 0


@wp.kernel
def command(m: Measurements, velocity: wp.array(dtype=wp.vec3), dt: D,
            lower: wp.vec3d, upper: wp.vec3d):
    e = wp.tid()
    if m.separated[e] != 0:
        return
    if not wp.isfinite(velocity[e]):
        m.failure[e] = 1
        return
    m.center[e] = wp.min(upper, wp.max(lower, m.center[e] + dt * wp.vec3d(velocity[e])))


@wp.kernel
def geometry(ids: wp.array(dtype=wp.int64), g: Geometry, s: Samples, m: Measurements,
             hands: wp.array(dtype=HandState), loads: wp.array2d(dtype=D),
             bodies: wp.array(dtype=wp.transform), previous: wp.array2d(dtype=D),
             tool: int, stride: int, direction: wp.vec3d):
    row, i = wp.tid()
    e = int(ids[row])
    if m.separated[e]:
        return
    left = hands[2*e]
    frame = left.frame * _local(g, left.q, s.parts[i])
    x = wp.vec3d(wp.vec3(wp.transform_get_translation(frame)))
    q = wp.normalize(wp.quatd(wp.quat(wp.transform_get_rotation(frame))))
    m.boxes[e, i] = wp.transform_inverse(wp.transformd(x, q))
    if i != 0:
        return
    now = _tool_pose(bodies[e*stride+tool])
    last = now
    if previous:
        p = 2*e
        last = wp.transformd(wp.vec3d(previous[p, 0], previous[p, 1], previous[p, 2]),
                             wp.normalize(wp.quatd(previous[p+1, 0], previous[p+1, 1],
                                                   previous[p+1, 2], previous[p+1, 3])))
    for j in range(2):
        m.path[e, j] = wp.vec3d(wp.vec3(wp.transform_point(last, s.edge[j])))
        m.path[e, 2+j] = wp.vec3d(wp.vec3(wp.transform_point(now, s.edge[j])))
    right = hands[2*e+1]
    m.held[e] = left.loaded
    m.loaded[e] = right.loaded
    m.failure[e] = m.failure[e] | left.failed | right.failed
    m.peak_push[e] = wp.max(m.peak_push[e], loads[12*e+11, 3])
    m.clearance[e] = D(1.e30)
    m.visible2[e] = D(1.e30)
    z = wp.transform_get_rotation(now)
    normal = wp.quat_rotate(z, wp.vec3d(D(1.), D(0.), D(0.)))
    along = wp.quat_rotate(z, wp.vec3d(D(0.), D(1.), D(0.)))
    m.aligned[e] = wp.abs(wp.dot(along, direction))
    mean = wp.vec3d()
    margin = D(1.e30)
    for j in range(5):
        mean += wp.transform_point(right.frame, _pad(g, right.q, j))
        tip = wp.transform_point(left.frame, _pad(g, left.q, j))
        margin = wp.min(margin, wp.abs(wp.dot(tip-wp.transform_get_translation(now), normal)))
        if j > 0 and right.load[j] > D(.1):
            m.seen[e] = m.seen[e] | (1 << j)
    m.support[e] = margin - s.thickness
    m.min_support[e] = wp.min(m.min_support[e], m.support[e])
    m.grip_error[e] = wp.length(mean/D(5.) - wp.transform_point(now, s.handle))


@wp.kernel
def clearance(ids: wp.array(dtype=wp.int64), s: Samples, m: Measurements):
    row, i, j = wp.tid()
    e = int(ids[row])
    if m.separated[e]:
        return
    gap = _box_clearance(s, i, j, m.boxes[e, i], m.path[e, 0], m.path[e, 1],
                         m.path[e, 2], m.path[e, 3])
    wp.atomic_min(m.clearance, e, gap)
    wp.atomic_min(m.closest, e, gap)


@wp.kernel
def material_edge(m: Measurements, bodies: wp.array(dtype=wp.transform), fruit: int,
                  tool: int, stride: int, profile: wp.array(dtype=wp.vec3d),
                  origin: wp.vec3d, row: int):
    e, i = wp.tid()
    obj = bodies[e*stride+fruit]
    pose = _tool_pose(bodies[e*stride+tool])
    world = wp.vec3(wp.transform_point(pose, profile[i]))
    delta = world - wp.transform_get_translation(obj)
    q = wp.normalize(wp.quatd(wp.transform_get_rotation(obj)))
    m.edges[e, row, i] = wp.vec3(wp.quat_rotate_inv(q, wp.vec3d(delta)) + origin)


@wp.kernel
def surface_distances(m: Measurements, first: int, s: Samples, vertices: wp.array(dtype=wp.vec3),
                      bodies: wp.array(dtype=wp.transform), fruit: int, tool: int, stride: int,
                      origin: wp.vec3d, points: wp.array2d(dtype=wp.vec3d),
                      keys: wp.array2d(dtype=D)):
    row, i = wp.tid()
    e = first + row
    if m.damage_frames[e] or not (m.held[e] and m.loaded[e]):
        return
    obj = _tool_pose(bodies[e*stride+fruit])
    knife = _tool_pose(bodies[e*stride+tool])
    world = wp.vec3(wp.transform_point(obj, wp.vec3d(vertices[i])-origin))
    p = wp.transform_point(wp.transform_inverse(knife), wp.vec3d(world))
    points[row, i] = p
    keys[row, i] = _segment(p, s.edge[0], s.edge[1])


@wp.kernel
def visible(m: Measurements, first: int, points: wp.array2d(dtype=wp.vec3d), keys: wp.array2d(dtype=D),
            mesh: wp.uint64, nodes: wp.array(dtype=wp.vec3d), faces: wp.array(dtype=wp.vec3i),
            limit: D, tolerance: D):
    row, i = wp.tid()
    e = first + row
    if m.damage_frames[e] or not (m.held[e] and m.loaded[e]):
        return
    distance = keys[row, i]
    if distance > limit*limit:
        return
    # Use the triangle BVH for culling only. Retest in double precision and
    # require a sample in the same nearest 32 as the native first-contact gate.
    p = points[row, i]
    q = wp.mesh_query_point_no_sign(mesh, wp.vec3(p), float(tolerance)+1.e-6)
    if not q.result:
        return
    face = faces[q.face]
    d2 = _triangle(p, nodes[face[0]], nodes[face[1]], nodes[face[2]])
    if d2 > tolerance*tolerance:
        return
    rank = int(0)
    for j in range(keys.shape[1]):
        if keys[row, j] < distance or (keys[row, j] == distance and j < i):
            rank += 1
            if rank >= 32:
                return
    wp.atomic_min(m.visible2, e, d2)


@wp.kernel
def gate(m: Measurements, overflow: wp.array(dtype=int), tolerance: D):
    e = wp.tid()
    if m.damage_frames[e] > 0 and m.separated[e] == 0 and m.held[e] == 0:
        m.support_lost[e] = 1
    contact = m.damage_frames[e] > 0 or m.visible2[e] <= tolerance*tolerance
    m.active[e] = int(contact and m.held[e] != 0 and m.loaded[e] != 0
                      and m.separated[e] == 0 and m.failure[e] == 0 and overflow[e] == 0)


@wp.kernel
def schedule(m: Measurements, status: wp.array2d(dtype=int), removed: wp.array(dtype=int),
             start: int, every: int):
    e = wp.tid()
    if m.separated[e]:
        m.check[e] = 0
        return
    if status[e, 0] > 0:
        if m.damage_frames[e] == 0:
            m.first_gap[e] = wp.sqrt(m.visible2[e])
        m.damage_frames[e] += 1
    m.check[e] = int(m.active[e] != 0 and removed[e] > 0 and (start + m.frame[e]) % every == 0)
    m.frame[e] += 1


@wp.kernel
def projection(m: Measurements, status: wp.array2d(dtype=int), body: wp.array(dtype=float),
               field: wp.array2d(dtype=float), columns: wp.array2d(dtype=int)):
    e, i = wp.tid()
    if status[e, 0] == 0 or body[i] <= 0. or field[e, i] > 0.:
        return
    if wp.atomic_cas(columns, e, i % columns.shape[1], 0, 1) == 0:
        wp.atomic_add(m.coverage, e, 1)


@wp.kernel
def components(count: wp.array(dtype=int), pairs: wp.array2d(dtype=wp.vec2i),
               tree: wp.array2d(dtype=int), ny: int, nz: int, moments: wp.array3d(dtype=int),
               bridge: wp.array(dtype=int)):
    # A Marching Cubes cell cannot bridge two components if their positive
    # corners never share a cube. Reject ambiguous diagonal connections,
    # including possible paths via tiny material islands.
    e, i = wp.tid()
    if count[e] != 2 or tree[e, i] == -1:
        return
    root = _root(tree, e, i)
    piece = int(root == pairs[e, 1][0])
    if root != pairs[e, piece][0]:
        return
    plane = ny*nz
    wp.atomic_add(moments, e, piece, 0, i // plane)
    wp.atomic_add(moments, e, piece, 1, (i // nz) % ny)
    wp.atomic_add(moments, e, piece, 2, i % nz)
    # The immutable volume has at least two exterior padding cells.
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                if wp.abs(a) + wp.abs(b) + wp.abs(c) < 2:
                    continue
                j = i + a*plane + b*nz + c
                if tree[e, j] != -1 and _root(tree, e, j) != root:
                    wp.atomic_or(bridge, e, 1 << piece)
                    return


@wp.kernel
def split(m: Measurements, first: int, count: wp.array(dtype=int), pairs: wp.array2d(dtype=wp.vec2i),
          moments: wp.array3d(dtype=int), bridge: wp.array(dtype=int), spacing: float):
    e = wp.tid()
    if count[e] == 2 and bridge[e] != 3:
        delta = wp.vec3()
        for i in range(3):
            delta[i] = float(moments[e, 0, i])/float(pairs[e, 0][1]) - float(moments[e, 1, i])/float(pairs[e, 1][1])
        m.separated[first+e] = 1
        m.separation[first+e] = wp.length(delta)*spacing
