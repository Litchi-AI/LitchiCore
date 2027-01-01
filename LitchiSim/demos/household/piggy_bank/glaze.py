"""The recorded shell and fragments: glazed outside, biscuit inside, and a dry break with a thin glaze line.

Only recorded bodies are drawn. Shapes, poses and lifetimes come from the simulation. Everything here is a surface.
"""

import json

import numpy as np
import trimesh as tm
from pxr import UsdGeom
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.solids import Part, merge, smoothstep
from litchisim.render.ovrtx.workshop import matrix

from .textures import BREAK, DEEP, EAR, EAR_TAPER, GLAZE, atlas_uv, ear_turn, noise
from .vessel import AXES, FEATURES, MID, MM, WALL, Piece, incidence, intact, unit

LINE = 0.30  # thickness of the glaze seen in a broken edge, mm
ROSE = (0.52, 0.048, 0.095)
INK = (0.012, 0.008, 0.009)


def record_pieces(data):
    return [
        Piece([np.array(f) for f in r["faces"]], r["trim"])
        for r in json.loads(str(data["mesh"]))
    ]


def moulded(a, b):
    """True for edges of the coin slot, which was glazed with the rest and is no fracture."""
    return all(abs(p[0]) < 12.05 and abs(p[1]) < 2.40 and p[2] > 0 for p in (a, b))


def outlines(piece):
    """Free edges of a piece as (break, slot) arrays of segments on the midsurface."""
    edges = [(a, b) for _, a, b in incidence(piece.faces)[1]]
    keep = np.array([moulded(a, b) for a, b in edges], bool)
    edges = np.array(edges).reshape(-1, 2, 3)
    return edges[~keep], edges[keep]


def along(edges, count):
    """Points of each edge, projected back to the ellipsoid as directions (edges, count, 3)."""
    t = np.linspace(0, 1, count)[None, :, None]
    return unit((edges[:, :1] * (1 - t) + edges[:, 1:] * t) / MID)


def seams(pieces):
    """Dense samples of every recorded crack and of the slot on the outer surface, in mm."""
    cuts = [outlines(p)[0] for p in pieces[1:]]
    crack = np.concatenate(cuts) if cuts else np.zeros((0, 2, 3))
    slot = outlines(intact())[1]
    far = np.array([[1e3, 1e3, 1e3]])
    return (
        np.vstack([(along(e, 240) * AXES).reshape(-1, 3), far]) for e in (crack, slot)
    )


def coats(data):
    """Name the glaze map of each body: ``glaze``, then ``broken``, ``broken2``... by first recorded sample.

    A fragment keeps the marks that existed when it appeared, so a later break never shows early. A body that broke
    again before the next sample is never drawn and gets None; its fragments carry its edges.
    """
    alive = np.linalg.norm(data["ceramic"][:, :, 3:], axis=2) > 0.5
    born = np.where(alive.any(0), alive.argmax(0), -1)
    names = {0: "glaze", -1: None}
    for i, sample in enumerate(np.unique(born[born > 0])):
        names[int(sample)] = f"broken{i + 1}" if i else "broken"
    return [names[int(sample)] for sample in born]


def history(pieces, names):
    """The cracks each broken glaze adds to the one before it, in order, and the slot."""
    _, slot = seams(pieces[:1])
    cracks, old = {}, np.zeros((0, 3))
    for name in dict.fromkeys(n for n in names if n not in ("glaze", None)):
        new, _ = seams([pieces[0], *(p for p, n in zip(pieces, names, strict=True) if n == name)])
        if len(old):
            # Edges inherited from an earlier break already have their marks. Samples lie within 0.1 mm of each other.
            fresh = cKDTree(old).query(new)[0] > 0.1
            fresh[-1] = True  # the far point that closes every set
            new = new[fresh]
        cracks[name] = new
        old = np.vstack([old, new])
    return cracks, slot


def skin(piece, depth, wobble):
    """One wall face as a dense mesh; the hand-finished glaze is not a perfect ellipsoid to a reflection."""
    xyz, tri = [], []
    for face in piece.faces:
        j = len(xyz)
        xyz.extend(face)
        tri.extend([[j, j + i - 1, j + i] for i in range(2, len(face))])
    v, f = np.asarray(xyz), np.asarray(tri)
    for _ in range(4):
        v, f = tm.remesh.subdivide(v, f)
    rays, radius = unit(v / MID), AXES - depth
    p, n = rays * radius, unit(rays / radius)
    if wobble:
        step = np.eye(3) * 0.4
        slope = sum(
            amp * np.stack([noise(p + d, s, 40 + i) - noise(p - d, s, 40 + i) for d in step], 1) / 0.8
            for i, (s, amp) in enumerate(((17.0, 0.075), (6.0, 0.010)))
        )
        n = unit(n - wobble * (slope - n * np.sum(slope * n, 1, keepdims=True)))
    return Part(p, f, n, atlas_uv(rays[f]))


def band(edges, outer, inner, offset):
    """The wall between two depths along free edges, flat across each edge."""
    rays = along(edges, 5)
    v = np.stack([rays * (AXES - inner), rays * (AXES - outer)], 2)  # edge, along, across
    quads = np.array([[2 * j, 2 * j + 2, 2 * j + 3, 2 * j + 1] for j in range(4)])
    corners = v.reshape(len(edges), 10, 3)
    f = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    f = (np.arange(len(edges))[:, None, None] * 10 + f).reshape(-1, 3)
    run = unit(edges[:, 1] - edges[:, 0])[:, None, None]
    n = unit(np.cross(run, unit(rays / MID)[:, :, None]))
    n = np.broadcast_to(n, v.shape).reshape(-1, 3)
    length = np.linalg.norm(np.diff(v, axis=1), axis=-1).cumsum(1)
    s = np.concatenate([np.zeros((len(edges), 1, 2)), length], 1)
    s = s + offset + 3.7 * np.arange(len(edges))[:, None, None]
    across = np.broadcast_to(np.array([inner, outer]), s.shape)
    return Part(corners.reshape(-1, 3), f, n, np.stack([s, across], -1).reshape(-1, 2) / 1e3)


def moulding(centre, radii, spin=None, taper=0.0):
    ball = tm.creation.icosphere(subdivisions=5)
    v = np.array(ball.vertices)
    v[:, :2] *= 1 - taper * v[:, 2, None]
    v = v * radii
    if spin is not None:
        v = v @ spin.T
    return v + centre, np.array(ball.faces)


def solid(v, f):
    """Smooth surface whose glaze pools into a small fillet where it meets the body."""
    n = np.array(tm.Trimesh(v, f, process=False).vertex_normals)
    proud = (np.linalg.norm(v / AXES, axis=1) - 1) * AXES.mean()
    pool = 0.65 * (1 - smoothstep(proud / 1.6))[:, None]
    return Part(v, f, unit(n * (1 - pool) + unit(v / AXES**2) * pool), v[:, :2])


def attached(v, f, sole=None):
    """Split a moulding at the middle of the wall: the glazed outside, and its flat dry root.

    A foot was also wiped clean of glaze below ``sole``, where it stood in the kiln.
    """
    level = np.linalg.norm(v / MID, axis=1)
    inside = level[f].max(1) < 1.0
    if sole is not None:
        inside |= v[f, 2].max(1) < sole
    root = v / np.minimum(level, 1.0)[:, None]
    return solid(v, f[~inside]), solid(root, f[inside])


def covers(piece, ray):
    """Whether a painted feature lies on the surviving part of the shell."""
    return any(
        min(np.cross(face, np.roll(face, -1, axis=0)) @ ray) >= -1.0e-9
        for face in piece.faces
    )


def put(sc, piece, name, look, part, tile=1.0):
    """Place a part given in pig coordinates, mm, in the frame of its body."""
    sc.put(f"{sc.parent}/{name}", part._replace(v=(part.v - piece.com) * MM), look, tile)


def shell_surface(sc, piece):
    """Glazed skin and biscuit lining; only real free edges get a glaze line and a dry break."""
    cut, slot = outlines(piece)
    put(sc, piece, "glaze", sc.coat if len(cut) else "glaze", skin(piece, 0.0, 1.0))
    lining = skin(piece, WALL, 0.0)
    lining = lining._replace(f=lining.f[:, ::-1], n=-lining.n, uv=lining.uv[:, ::-1])
    put(sc, piece, "inside", "inside", lining)
    if len(cut):
        put(sc, piece, "break", "break", band(cut, LINE, WALL, piece.com.sum()), BREAK)
        put(sc, piece, "line", "line", band(cut, 0.0, LINE, 0.0))
    if len(slot):
        put(sc, piece, "slot", "pink", band(slot, 0.0, WALL, 0.0))


def details(sc, piece):
    """Mouldings and painted eyes that belong to a piece."""
    out = {"pink": [], "rose": [], "ink": [], "white": [], "root": []}

    def add(look, *shape, sole=None, **options):
        body, root = attached(*moulding(*shape, **options), sole)
        out[look].append(body)
        if len(root.f):
            out["root"].append(root)

    for ix in piece.trim:
        kind, p, r, _ = FEATURES[ix]
        p = np.array(p, float)
        if kind == "ear":
            spin = ear_turn(p)
            add("pink", p, EAR, spin=spin, taper=EAR_TAPER)
            add("rose", p + [0, -5.3, 1.4], [8.0, 4.5, 12.8], spin=spin, taper=EAR_TAPER)
        elif kind == "snout":
            add("rose", p, r)
            for a in (-1, 1):
                out["ink"].append(solid(*moulding([7.3 * a, -84.0, -2.8], [2.6, 1.0, 4.35])))
        else:
            add("pink", p, r, sole=p[2] - 0.86 * r[2])
    for a in (-1, 1):
        x, z = 22.0 * a, 12.0
        y = -AXES[1] * np.sqrt(1 - (x / AXES[0]) ** 2 - (z / AXES[2]) ** 2)
        p = np.array([x, y, z])
        if covers(piece, p):
            add("ink", p, [4.4, 4.0, 5.05])
            out["white"].append(solid(*moulding(p + [-0.93, -3.46, 1.65], [1.16, 0.6, 1.13])))
    for look, parts in out.items():
        if parts:
            put(sc, piece, look, look, merge(parts))


def looks(sc, names=("glaze", "broken")):
    gloss = dict(specular_reflection_weight=1.0, specular_reflection_ior=1.52)
    for name in names:
        sc.look(
            name,
            diffuse_reflection_color_image=sc.map(f"{name}_color"),
            specular_reflection_roughness_image=sc.map(f"{name}_rough"),
            geometry_normal_image=sc.map(f"{name}_normal"),
            **gloss,
        )
    sc.look(
        "inside",
        diffuse_reflection_color_image=sc.map("inside_color"),
        diffuse_reflection_roughness=0.5,
        specular_reflection_weight=0.6,
        specular_reflection_roughness_image=sc.map("inside_rough"),
        geometry_normal_image=sc.map("inside_normal"),
    )
    sc.look(
        "break",
        diffuse_reflection_color_image=sc.map("break_color"),
        diffuse_reflection_roughness=0.6,
        specular_reflection_weight=0.35,
        specular_reflection_roughness=0.8,
        geometry_normal_image=sc.map("break_normal"),
    )
    # Wiped soles and the hidden roots of the mouldings: the same dry body, but smooth.
    sc.finish("root", base_color=(0.66, 0.51, 0.38), roughness=0.80, specular=0.35, smudge=0.05, mottle=0.16,
              mottle_frequency=260.0, relief_strength=0.10, relief_frequency=2200.0)
    sc.look("line", diffuse_reflection_color=DEEP, specular_reflection_roughness=0.22, **gloss)
    for name, color in (("pink", GLAZE), ("rose", ROSE), ("ink", INK), ("white", (0.80, 0.79, 0.75))):
        sc.finish(
            name,
            base_color=tuple(color),
            roughness=0.12,
            smudge=0.035,
            mottle=0.10,
            mottle_frequency=70.0,
        )


def ceramic(sc, data, frames):
    names = coats(data)
    looks(sc, [name for name in dict.fromkeys(names) if name])
    tracks = data["ceramic"][frames]
    for i, piece in enumerate(record_pieces(data)):
        q = tracks[:, i]
        alive = np.linalg.norm(q[:, 3:], axis=1) > 0.5
        if not alive.any():
            continue
        sc.parent, sc.coat = f"/World/Pottery{i}", names[i]
        xform = UsdGeom.Xform.Define(sc.s, sc.parent)
        visible, op = xform.CreateVisibilityAttr(), xform.AddTransformOp()
        for j, row in enumerate(q):
            visible.Set("inherited" if alive[j] else "invisible", j)
            if alive[j]:
                op.Set(matrix(Rotation.from_quat(row[[4, 5, 6, 3]]).as_matrix(), row[:3]), j)
        shell_surface(sc, piece)
        details(sc, piece)
