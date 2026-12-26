"""Rejoin the authored skin and construct the material axis on the intact surface."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.ndimage import gaussian_filter1d

CORE = "xiangjiaopi"
SKIN = "xiangjiaopi.001"


def edge_graph(vertices, faces):
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    lengths = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)
    return coo_matrix((lengths, edges.T), shape=(len(vertices), len(vertices))).tocsr()


def fiber_tangents(vertices, faces):
    """Fit a curved centerline to geodesic cross sections, then project onto each face."""
    graph = edge_graph(vertices, faces)
    tip = dijkstra(graph, directed=False, indices=0).argmax()
    along = dijkstra(graph, directed=False, indices=tip)
    if not np.isfinite(along).all():
        raise ValueError("banana skin must be connected")
    bins = np.minimum((along / along.max() * 36).astype(int), 35)
    occupied = np.unique(bins)
    centers = np.array([vertices[bins == i].mean(axis=0) for i in occupied])
    s = np.array([along[bins == i].mean() for i in occupied])
    tangent = np.gradient(gaussian_filter1d(centers, 1.25, axis=0, mode="nearest"), s, axis=0)
    field = np.stack([np.interp(along[faces].mean(axis=1), s, t) for t in tangent.T], axis=1)
    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    field -= np.sum(field * normal, axis=1, keepdims=True) * normal
    return field / np.maximum(np.linalg.norm(field, axis=1, keepdims=True), 1e-15)


def whole_skin(scene):
    body, body_faces = scene.mesh(CORE)
    tab, tab_faces = scene.mesh(SKIN)
    _, labels = connected_components(edge_graph(body, body_faces), directed=False)
    # The closed flesh is the only watertight component of the composite asset.
    flesh = np.zeros(len(body_faces), dtype=bool)
    for component in np.unique(labels):
        selected = labels[body_faces[:, 0]] == component
        faces = body_faces[selected]
        edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        if np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2):
            flesh |= selected
    if not np.any(flesh) or np.all(flesh):
        raise ValueError("expected closed flesh and open peel in the banana asset")
    # Weld exact rest positions across the original asset split. UVs stay per corner.
    original = np.concatenate([body[body_faces[~flesh]], tab[tab_faces]])
    vertices, indices = np.unique(original.reshape(-1, 3), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3).astype(np.int32)
    uv = np.concatenate([scene.arrays[scene.objects[CORE]["prefix"]+"_uv"][~flesh],
                         scene.arrays[scene.objects[SKIN]["prefix"]+"_uv"]])
    return vertices, faces, uv, flesh


def coarsen_skin(vertices, faces):
    """Reverse one quadrilateral subdivision level of the native banana asset."""
    from scipy.sparse.csgraph import shortest_path
    left, right = faces[::2], faces[1::2]
    if not np.array_equal(left[:, [0, 2]], right[:, :2]):
        raise ValueError("expected adjacent triangles of a subdivided quad")
    quads = np.column_stack((left, right[:, 2]))
    links = np.sort(quads[:, [[0,1],[1,2],[2,3],[3,0]]].reshape(-1,2), axis=1)
    links = np.unique(links, axis=0)
    degree = np.bincount(links.ravel())
    seed = int(np.flatnonzero(degree != 4)[0])
    def distances(edges):
        graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(vertices),len(vertices))).tocsr()
        return shortest_path(graph, directed=False, indices=seed, unweighted=True)
    even = distances(links) % 2 == 0
    opposite = np.where(even[quads[:, :1]], quads[:, [0,2]], quads[:, [1,3]])
    # On a subdivided quad, the two even corners are an old corner and a face center.
    steps = distances(opposite)
    center = np.isfinite(steps) & (np.remainder(steps, 2, where=np.isfinite(steps),
                                               out=np.zeros_like(steps)) == 1)
    around = {}
    for q in quads:
        c = int(np.flatnonzero(center[q])[0])
        a, mid, corner, prev = np.roll(q, -c)
        around.setdefault(a, {})[mid] = (corner, prev)
    coarse = []
    for ring in around.values():
        if len(ring) != 4:
            raise ValueError("invalid quad subdivision in banana skin")
        mid = next(iter(ring))
        corners = []
        for _ in range(4):
            vertex, mid = ring[mid]
            corners.append(vertex)
        coarse.extend((corners[:3], [corners[0],corners[2],corners[3]]))
    ids, remap = np.unique(coarse, return_inverse=True)
    return vertices[ids], remap.reshape(-1, 3).astype(np.int32)


def pedicel_frame(rest_skin, flesh):
    """Use the unsupported end of the rest skin to locate the flesh/stalk junction."""
    from scipy.spatial import cKDTree

    gap, nearest = cKDTree(flesh).query(rest_skin)
    tip = np.argmax(gap)
    origin = flesh[nearest[tip]]
    axis = rest_skin[tip] - origin
    length = np.linalg.norm(axis)
    if length < 1.e-8:
        raise ValueError("expected a stalk extending beyond the flesh")
    return origin, axis/length


def pedicel_ratios(stations, tissue, body_strength, body_work):
    """Blend transverse material properties over the neck, uniformly around its girth."""
    center = float(tissue["center_m"])
    half_width = float(tissue["half_width_m"])
    transition = float(tissue["transition_m"])
    neck_strength = float(tissue["cross_fiber_strength_ratio"])
    neck_work = float(tissue["cross_fiber_energy_ratio"])
    if (not np.all(np.isfinite([center, half_width, transition, neck_strength, neck_work]))
            or min(half_width, transition, neck_strength, neck_work) <= 0):
        raise ValueError("pedicel widths and material ratios must be positive and finite")
    u = np.clip((np.abs(stations-center)-half_width)/transition, 0., 1.)
    blend = u*u*(3.-2.*u)
    return (neck_strength+(body_strength-neck_strength)*blend,
            neck_work+(body_work-neck_work)*blend)
