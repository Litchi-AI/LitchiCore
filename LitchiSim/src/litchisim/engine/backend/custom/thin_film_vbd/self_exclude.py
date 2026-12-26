"""Particles from an index on take no part in Newton VBD's self-contact, like the Blender cloth's self-collision
vertex group (the bag's hem and the 4 cm below it were left out there): such a vertex is tested against no
triangle, a triangle whose vertices are all excluded against no vertex, an edge with both ends excluded against
no edge. bag.py numbers the film by rows from the bottom, so its top rows and the hem anchors (particles on no
triangle, else tested as vertices against the hem they sit on) form that range.

Without it, the gathered neck packs film within the contact distance, and the penetration-free truncation
scales those vertices' steps down until the hem band tears between its pins.

Newton's two detection kernels are rebuilt from their source with one more test each, then bound only to
the supplied collision detector. Other Newton detectors retain the upstream kernels.
"""

import hashlib
import inspect
import linecache
import re

import newton
import newton._src.geometry.kernels as kernels
import newton._src.geometry.tri_mesh_collision as tri_mesh_collision

from .bindings import bind_method

HELPERS = """
@wp.func(module="unique")
def _excl_vertex_triangle(v: wp.int32, a: wp.int32, b: wp.int32, c: wp.int32):
    return v >= {n} or (a >= {n} and b >= {n} and c >= {n})


@wp.func(module="unique")
def _excl_edge_edge(a0: wp.int32, a1: wp.int32, b0: wp.int32, b1: wp.int32):
    return (a0 >= {n} and a1 >= {n}) or (b0 >= {n} and b1 >= {n})
"""
# the adjacency tests each kernel skips a pair on, extended by the exclusion
VT_TEST = "vertex_adjacent_to_triangle(v_index, t1, t2, t3)"
VT_EXTENDED = "(vertex_adjacent_to_triangle(v_index, t1, t2, t3) or _excl_vertex_triangle(v_index, t1, t2, t3))"
EE_TEST = "e0_v0 == e1_v0 or e0_v0 == e1_v1 or e0_v1 == e1_v0 or e0_v1 == e1_v1"
EE_EXTENDED = f"({EE_TEST} or _excl_edge_edge(e0_v0, e0_v1, e1_v0, e1_v1))"
KERNELS = (("vertex_triangle_collision_detection_kernel", VT_TEST, VT_EXTENDED),
           ("edge_colliding_edges_detection_kernel", EE_TEST, EE_EXTENDED))


def _compile(source, name, namespace):
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    filename = f"<vbd_self_exclude:{name}:{digest}>"  # Warp reads kernel source through linecache
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    exec(compile(source, filename, "exec"), namespace)
    return namespace[name]


def _rebuilt(kernel, test, extended, namespace):
    source = inspect.getsource(kernel.func)
    name = kernel.func.__name__
    decorator = re.compile(r"^@wp\.kernel.*$", re.MULTILINE)
    if len(decorator.findall(source)) != 1 or source.count(f"def {name}(") != 1 or source.count(test) != 1:
        raise RuntimeError(f"Newton {newton.__version__}'s {name} differs from the form this patch edits")
    source = decorator.sub('@wp.kernel(module="unique", enable_backward=False)', source)
    source = source.replace(f"def {name}(", f"def _excl_{name}(").replace(test, extended)
    return _compile(source, f"_excl_{name}", namespace)


def configure(detector, first_excluded, *, stride=None):
    for name, _, _ in KERNELS:
        if not hasattr(kernels, name) or not hasattr(tri_mesh_collision, name):
            raise RuntimeError(f"Newton {newton.__version__} has no {name} in its triangle-mesh collision detector")
    namespace = dict(kernels.__dict__, __name__="vbd_self_exclude_kernels")
    # The threshold is local to one film. The detector stores flat vertex
    # indices and the Newton BVH already restricts candidates to one world.
    helpers = HELPERS
    if stride is not None:
        if not 0 <= first_excluded < stride:
            raise ValueError("hem exclusion must be inside each film")
        helpers = helpers.replace(" >= {n}", f" % {int(stride)} >= {{n}}")
    _compile(helpers.format(n=int(first_excluded)), "_excl_edge_edge", namespace)
    methods = (tri_mesh_collision.TriMeshCollisionDetector.vertex_triangle_collision_detection,
               tri_mesh_collision.TriMeshCollisionDetector.edge_edge_collision_detection)
    for method, (name, test, extended) in zip(methods, KERNELS, strict=True):
        bind_method(detector, method, **{name: _rebuilt(getattr(kernels, name), test, extended, namespace)})
