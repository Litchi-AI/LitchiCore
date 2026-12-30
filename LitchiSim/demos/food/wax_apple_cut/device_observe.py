"""Solved contact and visual geometry diagnostics for the moving hands."""
import numpy as np
import warp as wp

from litchisim.engine.backend.custom.voxel_cut import _point_segment_distance_sq

from .device_control import D, Digits, Geometry, HandState, _local, _pad, _tool_pose

wp.set_module_options({"enable_backward": False})


@wp.struct
class Samples:
    parts: wp.array(dtype=int)
    lower: wp.array(dtype=wp.vec3d)
    upper: wp.array(dtype=wp.vec3d)
    boxes: wp.array(dtype=wp.transformd)
    distance: wp.array(dtype=D)
    tips: wp.array(dtype=wp.vec3d)
    closest: wp.array(dtype=D)
    edge_near: wp.array(dtype=float)
    path: wp.array(dtype=wp.vec3d)
    edge: wp.array(dtype=wp.vec3d)
    spacing: D
    radius: D
    thickness: D
    handle: wp.vec3d


ContactLoads = wp.types.matrix(shape=(12, 4), dtype=D)


@wp.struct
class Observation:
    loads: ContactLoads
    position: wp.vec3
    orientation: wp.quat
    left: Digits
    right: Digits
    support: D
    handle: D
    edge_gap: float
    gap: D
    nearest: int
    loaded: int
    held: int
    duration: D
    failed: int


@wp.kernel
def _prepare(g: Geometry, hands: wp.array(dtype=HandState), s: Samples,
             poses: wp.array(dtype=wp.transform), tool: int):
    j = wp.tid()
    if j < s.parts.shape[0]:
        a = hands[0]
        frame = a.frame * _local(g, a.q, s.parts[j])
        # The visible mesh uses a single precision world transform.
        x = wp.vec3d(wp.vec3(wp.transform_get_translation(frame)))
        q = wp.normalize(wp.quatd(wp.quat(wp.transform_get_rotation(frame))))
        s.boxes[j] = wp.transform_inverse(wp.transformd(x, q))
        s.distance[j] = D(1.e30)
    if j < 10:
        hand = hands[j//5]
        s.tips[j] = wp.transform_point(hand.frame, _pad(g, hand.q, j%5))
        s.closest[j] = D(1.e30)
    if j == 0:
        s.edge_near[0] = 1.e30
    if j < 2:
        edge = wp.transform_point(_tool_pose(poses[tool]), s.edge[j])
        s.path[j] = s.path[2+j]
        s.path[2+j] = wp.vec3d(wp.vec3(edge))


@wp.kernel
def _distances(s: Samples, volume: wp.array(dtype=wp.vec3), offsets: wp.array(dtype=wp.vec3d),
               pieces: wp.array(dtype=int), bodies: wp.vec2i, poses: wp.array(dtype=wp.transform),
               nodes: wp.array(dtype=wp.vec3d), tool: int):
    j, i = wp.tid()
    if j < 5 and i < volume.shape[0]:
        piece = int(0)
        if offsets.shape[0] == 2:
            piece = pieces[i]
        obj = _tool_pose(poses[bodies[piece]])
        pos = wp.transform_point(obj, wp.vec3d(volume[i])-offsets[piece])
        if j == 0:
            d2 = _point_segment_distance_sq(wp.vec3(pos), wp.vec3(s.path[2]), wp.vec3(s.path[3]))
            wp.atomic_min(s.edge_near, 0, d2)
        wp.atomic_min(s.closest, j, wp.length(wp.vec3d(wp.vec3(pos))-s.tips[j]))
    elif j >= 5 and i < nodes.shape[0]:
        local = wp.transform_point(wp.transform_inverse(_tool_pose(poses[tool])), s.tips[j])
        wp.atomic_min(s.closest, j, wp.length(local-nodes[i]))


@wp.func
def _box_clearance(s: Samples, i: int, j: int, box: wp.transformd,
                   a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
    length = wp.max(wp.length(b-a), wp.length(d-c))
    travel = wp.max(wp.length(c-a), wp.length(d-b))
    along = wp.max(1, int(wp.ceil(length/s.spacing)))
    steps = wp.max(1, int(wp.ceil(travel/s.spacing)))
    closest = D(1.e30)
    for k in range(j, along+1, 128):
        u = D(k)/D(along)
        for w in range(steps+1):
            alpha = D(w)/D(steps)
            first = a + alpha*(c-a)
            last = b + alpha*(d-b)
            q = wp.transform_point(box, first + u*(last-first))
            outside = wp.max(s.lower[i]-q, q-s.upper[i])
            signed = wp.length(wp.max(outside, wp.vec3d()))
            signed += wp.min(D(0.), wp.max(outside[0], wp.max(outside[1], outside[2])))
            closest = wp.min(closest, signed)
    return closest-s.radius


@wp.kernel
def _separation(s: Samples):
    i, j = wp.tid()
    gap = _box_clearance(s, i, j, s.boxes[i], s.path[0], s.path[1], s.path[2], s.path[3])
    wp.atomic_min(s.distance, i, gap)


@wp.kernel
def _summary(s: Samples, poses: wp.array(dtype=wp.transform), tool: int,
             states: wp.array(dtype=HandState), loads: wp.array2d(dtype=D), result: wp.array(dtype=Observation)):
    pose = _tool_pose(poses[tool])
    direction = wp.quat_rotate(wp.transform_get_rotation(pose), wp.vec3d(D(1.), D(0.), D(0.)))
    r = Observation()
    r.position = wp.transform_get_translation(poses[tool])
    r.orientation = wp.transform_get_rotation(poses[tool])
    for i in range(12):
        for j in range(4):
            r.loads[i, j] = loads[i, j]
    r.support = D(1.e30)
    mean = wp.vec3d()
    for i in range(5):
        r.left[i] = s.closest[i]
        r.right[i] = s.closest[i+5]
        mean += s.tips[i+5]
        margin = wp.abs(wp.dot(s.tips[i]-wp.transform_get_translation(pose), direction))
        r.support = wp.min(r.support, margin-s.thickness)
    r.handle = wp.length(mean/D(5.)-wp.transform_point(pose, s.handle))
    r.gap = D(1.e30)
    for j in range(s.distance.shape[0]):
        if s.distance[j] < r.gap:
            r.nearest = j
            r.gap = s.distance[j]
    r.held = states[0].loaded
    r.edge_gap = wp.sqrt(s.edge_near[0])
    r.loaded = states[1].loaded
    r.duration = states[0].duration
    r.failed = states[0].failed + 2*states[1].failed
    result[0] = r


class HandGeometry:
    def __init__(self, world, controller, edge, initial, spacing, radius):
        self.controller = controller
        self.device = d = controller.device
        self.params = s = Samples()
        parts = [p for p in world.kin.all_visual_parts if "robot/left_sharpa/" in p.name]
        if not parts or any(p.source != "hand_geom" for p in parts) or spacing <= 0. or radius < 0.:
            raise ValueError("expected left visual hand geometry and a valid swept edge")
        self.names = [p.name for p in parts]
        s.parts = wp.array([p.source_id for p in parts], dtype=int, device=d)
        s.lower = wp.array([p.vertices.min(0) for p in parts], dtype=wp.vec3d, device=d)
        s.upper = wp.array([p.vertices.max(0) for p in parts], dtype=wp.vec3d, device=d)
        s.boxes = wp.empty(len(parts), dtype=wp.transformd, device=d)
        s.distance = wp.empty(len(parts), dtype=D, device=d)
        s.tips = wp.empty(10, dtype=wp.vec3d, device=d)
        s.closest = wp.empty(10, dtype=D, device=d)
        s.edge_near = wp.empty(1, dtype=float, device=d)
        s.path = wp.array(np.vstack((initial, initial)), dtype=wp.vec3d, device=d)
        s.edge = wp.array(edge, dtype=wp.vec3d, device=d)
        s.spacing, s.radius = spacing, radius
        v = world.knife_mesh.vertices
        s.thickness = .5*float(np.ptp(v[v[:, 1] >= -.020, 0]))
        s.handle = wp.vec3d(*controller.motion.knife_handle_point_local)
        self.result = wp.empty(1, dtype=Observation, device=d)
        self.layout = None

    def measure(self, world):
        c, s, d = self.controller, self.params, self.device
        solver = world.solver
        if self.layout is not world.interval:
            self.offsets = wp.array(world.origins, dtype=wp.vec3d, device=d)
            labels = world.vertex_piece if world.separated else [0]
            self.labels = wp.array(labels, dtype=int, device=d)
            ids = [int(solver._body_indices[i]) for i in world.fruit_indices]
            self.bodies = wp.vec2i(ids[0], ids[-1])
            self.layout = world.interval
        poses = solver.state_0.body_q
        tool = int(solver._body_indices[world.knife_index])
        vertices = world.volume.device_vertices
        if not len(vertices) or (world.separated and len(self.labels) != len(vertices)):
            raise ValueError("surface and contact body labels must agree")
        wp.launch(_prepare, max(len(self.names), 10), device=d, inputs=[c.geometry, c.states, s, poses, tool])
        wp.launch(_distances, (10, max(len(vertices), len(c.nodes))), device=d,
                  inputs=[s, vertices, self.offsets, self.labels, self.bodies, poses, c.nodes, tool])
        wp.launch(_separation, (len(self.names), 128), device=d, inputs=[s])
        wp.launch(_summary, 1, device=d, inputs=[s, poses, tool, c.states, c.latest_loads, self.result])
        out = self.result.numpy()[0]
        if out["failed"]:
            raise RuntimeError(f'FR3 IK outside the calibrated tolerance, arm mask {out["failed"]}')
        if not np.isfinite(out["gap"]) or out["gap"] >= 1.e29:
            raise FloatingPointError("invalid hand clearance")
        return out
