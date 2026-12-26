"""The torn strip in Newton VBD's self-contact, except against itself.

The trash bag's ``vbd_self_exclude`` takes particles from an index on out of self-contact altogether. Here the strip
(numbered last) keeps its contacts with the bag's panels and the T-shirt, and only its contacts with itself are left
out: a vertex of the strip is not tested against a triangle of the strip, nor an edge of it against another of its
edges. Peeled back on itself, the strip's own contacts were capped every step (penetration-free truncation) and its
nodes could not follow the pull (T3). The kernels are rebuilt with the trash bag's helpers and bound only to the
supplied collision detector.
"""

import newton._src.geometry.tri_mesh_collision as tri_mesh_collision

from litchisim.engine.backend.custom.thin_film_vbd import self_exclude as base
from litchisim.engine.backend.custom.thin_film_vbd.bindings import bind_method

HELPERS = """
@wp.func(module="unique")
def _excl_vertex_triangle(v: wp.int32, a: wp.int32, b: wp.int32, c: wp.int32):
    return v >= {n} and a >= {n} and b >= {n} and c >= {n}


@wp.func(module="unique")
def _excl_edge_edge(a0: wp.int32, a1: wp.int32, b0: wp.int32, b1: wp.int32):
    return a0 >= {n} and a1 >= {n} and b0 >= {n} and b1 >= {n}
"""


def configure(detector, first_strip):
    namespace = dict(base.kernels.__dict__, __name__="courier_bag_strip_contact_kernels")
    base._compile(HELPERS.format(n=int(first_strip)), "_excl_edge_edge", namespace)
    methods = (tri_mesh_collision.TriMeshCollisionDetector.vertex_triangle_collision_detection,
               tri_mesh_collision.TriMeshCollisionDetector.edge_edge_collision_detection)
    for method, (name, test, extended) in zip(methods, base.KERNELS, strict=True):
        bind_method(detector, method, **{name: base._rebuilt(getattr(base.kernels, name), test, extended, namespace)})
