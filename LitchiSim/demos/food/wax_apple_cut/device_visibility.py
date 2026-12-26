"""First contact against the visible triangle mesh, independent of the swept proxy."""

import numpy as np
import warp as wp

from .device_control import D, _tool_pose

wp.set_module_options({"enable_backward": False})


@wp.func
def _segment(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d):
    e = b - a
    t = wp.dot(p - a, e) / wp.max(wp.dot(e, e), D(1.e-30))
    d = p - (a + wp.clamp(t, D(0.), D(1.)) * e)
    return wp.dot(d, d)


@wp.func
def _triangle(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    # For an interior projection the closest point lies in the plane.
    # Edges cover exterior projections and all degenerate faces.
    n = wp.cross(b - a, c - a)
    n2 = wp.dot(n, n)
    if (n2 > D(1.e-36) and wp.dot(n, wp.cross(b-a, p-a)) >= D(0.)
            and wp.dot(n, wp.cross(c-b, p-b)) >= D(0.) and wp.dot(n, wp.cross(a-c, p-c)) >= D(0.)):
        z = wp.dot(n, p-a)
        return z*z / n2
    return wp.min(_segment(p, a, b), wp.min(_segment(p, b, c), _segment(p, c, a)))


@wp.kernel
def _edge_distances(vertices: wp.array(dtype=wp.vec3), origin: wp.vec3d,
                    bodies: wp.array(dtype=wp.transform), fruit: int, tool: int,
                    a: wp.vec3d, b: wp.vec3d, points: wp.array(dtype=wp.vec3d),
                    keys: wp.array(dtype=D), order: wp.array(dtype=int)):
    i = wp.tid()
    obj = _tool_pose(bodies[fruit])
    pose = _tool_pose(bodies[tool])
    world = wp.vec3(wp.transform_point(obj, wp.vec3d(vertices[i])-origin))
    point = wp.transform_point(wp.transform_inverse(pose), wp.vec3d(world))
    points[i] = point
    keys[i] = _segment(point, a, b)
    order[i] = i


@wp.kernel
def _visible(points: wp.array(dtype=wp.vec3d), nearest: wp.array(dtype=int),
             nodes: wp.array(dtype=wp.vec3d), faces: wp.array(dtype=wp.vec3i), gap2: wp.array(dtype=D)):
    i, j = wp.tid()
    p = points[nearest[i]]
    f = faces[j]
    d2 = _triangle(p, nodes[f[0]], nodes[f[1]], nodes[f[2]])
    wp.atomic_min(gap2, 0, d2)


class SurfaceContact:
    """Query only the initial unbroken volume. Keep scratch allocations through first contact."""

    def __init__(self, world, nodes, edge):
        self.nodes = nodes
        self.device = dev = nodes.device
        self.faces = wp.array(world.knife_mesh.faces, dtype=wp.vec3i, device=dev)
        self.origin = wp.vec3d(*world.initial_center)
        self.a, self.b = (wp.vec3d(*v) for v in edge)
        self.gap2 = wp.empty(1, dtype=D, device=dev)
        size = len(world.volume.device_vertices)
        if not size or not len(self.faces) or np.array_equal(edge[0], edge[1]):
            raise ValueError("expected a surface and a nonzero visible edge")
        self.keys = wp.empty(size*2, dtype=D, device=dev)
        self.order = wp.empty(size*2, dtype=int, device=dev)
        self.points = wp.empty(size, dtype=wp.vec3d, device=dev)

    def distance(self, world):
        solver = world.solver
        vertices = world.volume.device_vertices
        n = len(vertices)
        if world.separated or n != len(self.points):
            raise ValueError("first contact requires the initial unbroken mesh")
        fruit = int(solver._body_indices[world.fruit_indices[0]])
        tool = int(solver._body_indices[world.knife_index])
        wp.launch(_edge_distances, n, device=self.device, inputs=[vertices, self.origin, solver.state_0.body_q,
                  fruit, tool, self.a, self.b, self.points, self.keys, self.order])
        wp.utils.radix_sort_pairs(self.keys, self.order, n)
        self.gap2.fill_(1.e30)
        wp.launch(_visible, (min(n, 32), len(self.faces)), device=self.device,
                  inputs=[self.points, self.order, self.nodes, self.faces, self.gap2])
        value = float(self.gap2.numpy()[0])
        if not 0. <= value < 1.e30:
            raise FloatingPointError("invalid visible surface distance")
        return value**.5
