"""The finished film look: a lit kitchen and the recorded water, layered over an untouched episode."""

import math
from typing import NamedTuple

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from litchisim.render.ovrtx.film import look_at, omni_surface
from litchisim.render.ovrtx.solids import grid_faces, unit

from .aerator import ORIGIN, basin, radii
from .finishes import Finishes
from .kitchen import CENTRE, Kitchen
from .surface import empty, splat

ENV = "/World/envs/env_0"
CAMERA = f"{ENV}/camera_evaluation_camera"


class View(NamedTuple):
    """A full-frame lens on a sphere around ``target``; angles in degrees, lengths in metres."""

    azimuth: float
    elevation: float
    distance: float
    target: tuple
    focus: tuple
    lens_mm: float
    f_stop: float


VIEW = View(20.0, 27.0, 1.13, (0.0, 0.010, 0.084), (-0.06, 0.03, 0.08), 50.0, 5.6)
DETAIL = View(24.0, 40.0, 0.62, (0.050, -0.040, 0.0), (0.07, -0.03, -0.03), 50.0, 5.6)


def stream(x, d):
    """Skin of the falling jet. The kernel is long in z, as a shutter would draw the falling water."""
    if len(x) < 3:
        return empty()
    cell = 0.45 * d
    pad = np.array([7, 7, 16]) * cell
    low = x.min(0) - pad
    count = np.ceil((x.max(0) + pad - low) / cell).astype(int) + 1
    a = gaussian_filter(splat(x, low, count, cell), (1.15, 1.15, 4.5), truncate=3) * (d / cell) ** 3
    if a.max() < SKIN:
        return empty()
    v, f, n, _ = marching_cubes(a, SKIN, gradient_direction="ascent", allow_degenerate=False)
    face = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (face * n[f[:, 0]]).sum() < 0:
        n = -n
    return (v * cell + low).astype("f"), f.astype("i"), n.astype("f")


def sheet(x, d):
    """Film depth above the simulated enamel. Its edge dips under the glaze, so the shoreline follows the depth."""
    if len(x) < 2:
        return empty()
    step, edge = 0.0008, 7.0e-5
    low = np.array([-0.190, -0.215])
    shape = (476, 376)
    raw = splat(x[:, :2], low, shape, step) * d**3 / step**2
    # Sparse particles take a wide kernel and dense ones a narrow one. Every share is positive, so volume is kept.
    dense = gaussian_filter(raw, 4.5)
    middle = np.clip(dense / 3.0e-4 - 0.5, 0, 1)
    fine = middle * np.clip(dense / 8.0e-4 - 0.3, 0, 0.75)
    h = gaussian_filter(raw * (1 - middle), 8.0) + gaussian_filter(raw * (middle - fine), 4.0) + gaussian_filter(raw * fine, 1.9)
    axis = [low[k] + np.arange(shape[k]) * step for k in range(2)]
    xx, yy = np.meshgrid(*axis, indexing="ij")
    r = np.hypot(xx, (yy - CENTRE[1]) / 0.79)
    drain = np.hypot(xx, yy - CENTRE[1])
    enamel = basin(r)
    # Water crosses the metal collar around the opening before it falls away.
    collar = np.where((drain > 0.0092) & (drain < 0.0209), -0.0868, -1.0)
    # A refracted ray starts about 0.1 mm past the surface, so thinner water would look straight through the glaze.
    # The film therefore stands ``LIFT`` above it, behind a short meniscus where its depth crosses ``edge``.
    # ``steep`` turns that normal offset into height, or the grid would cut through the glaze on the bowl wall.
    steep = np.sqrt(1 + sum(np.square(np.gradient(enamel, step)))).clip(1, 6)
    skin = h + LIFT * steep * np.tanh((h - edge) / 2.0e-5)
    z = np.maximum(enamel, collar) + skin
    slope = np.gradient(gaussian_filter(enamel, 9) + gaussian_filter(skin, 0.8), step)
    n = unit(np.dstack([-slope[0], -slope[1], np.ones(shape)]))
    wet = (h > 0.2 * edge) & (r < 0.179) & (drain > 0.0092)
    f = grid_faces(*shape)[:, ::-1]
    f = f[wet.ravel()[f].any(1) & (drain.ravel()[f] > 0.0088).all(1)]
    if not len(f):
        return empty()
    keep, f = np.unique(f, return_inverse=True)
    v = np.dstack([xx, yy, z]).reshape(-1, 3)[keep]
    return v.astype("f"), f.reshape(-1, 3).astype("i"), n.reshape(-1, 3)[keep].astype("f")


def ball(level):
    """Unit icosphere."""
    g = (1 + 5**0.5) / 2
    v = [(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g)]
    v = unit(np.array(v + [(0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)], float))
    f = "0 11 5 0 5 1 0 1 7 0 7 10 0 10 11 1 5 9 5 11 4 11 10 2 10 7 6 7 1 8 3 9 4 3 4 2 3 2 6 3 6 8 3 8 9 4 9 5 2 4 11 6 2 10 8 6 7 9 8 1"
    f = np.array(f.split(), int).reshape(-1, 3)
    for _ in range(level):
        a, b, c = f.T
        n = len(v)
        edges, back = np.unique(np.sort(np.r_[np.c_[a, b], np.c_[b, c], np.c_[c, a]], 1), axis=0, return_inverse=True)
        v = np.vstack([v, unit(v[edges].mean(1))])
        ab, bc, ca = n + back.reshape(3, -1)
        f = np.vstack([np.c_[a, ab, ca], np.c_[b, bc, ab], np.c_[c, ca, bc], np.c_[ab, bc, ca]])
    return v.astype("f"), f.astype("i")


SKIN = 0.40  # density of the jet surface; its mesh then holds about the recorded volume
LIFT = 3.0e-4  # display offset of the sheet and its froth above the glaze
BEAD, FROTH = ball(2), ball(0)
SCATTER = np.random.default_rng(418).standard_normal((4096, 14, 4))


def balls(x, radius, shape):
    if not len(x):
        return empty()
    v, f = shape
    points = x[:, None] + np.broadcast_to(radius, len(x))[:, None, None] * v
    faces = f + np.arange(len(x))[:, None, None] * len(v)
    n = unit(v / np.square(v).max(0))
    return points.reshape(-1, 3).astype("f"), faces.reshape(-1, 3).astype("i"), np.tile(n, (len(x), 1)).astype("f")


def merge(parts):
    start = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    v, f, n = zip(*parts)
    return np.concatenate(v), np.concatenate([a + k for a, k in zip(f, start)]).astype("i"), np.concatenate(n)


def water(path, d):
    """Jet, sheet, free drops and entrained gas of one recorded frame, ``d`` being the particle spacing."""
    with np.load(path) as f:
        x, gas, ids = f["pos"], f["phase"], f["ids"]
    if not len(x):
        return [empty()] * 4
    r = radii(x)
    above = x[:, 2] - basin(r)
    column = np.linalg.norm(x[:, :2] - ORIGIN[:2], axis=1) < 0.018
    jet = column & (above > 0.0008) & (x[:, 2] > -0.068)
    wet = ~jet & (above < 0.0033) & (r < 0.178)
    free = ~jet & ~wet & (r < 0.32)
    # Split each packet's recorded gas volume into bubbles of about the recorded 0.16 mm radius.
    froth = []
    airy = (gas[:, 3] > 0.0008) & (r < 0.181)
    for part, count, reach, lift in (
        (airy & jet, 7, (0.35, 0.35, 0.9), 0.0),
        (airy & ~jet, 14, (1.9, 1.9, 0.12), LIFT),
    ):
        draw = SCATTER[ids[part] % len(SCATTER), :count]
        share = np.exp(1.1 * draw[..., 3])
        size = np.cbrt(gas[part, 3, None] * d**3 * share / share.sum(1, keepdims=True) * 3 / (4 * np.pi))
        seat = x[part] + np.c_[np.zeros((part.sum(), 2)), gas[part, 2] + lift]
        seat = seat[:, None] + np.clip(draw[..., :3], -2, 2) * np.array(reach) * d
        froth.append((seat.reshape(-1, 3), size.ravel()))
    streak = FROTH[0] * [0.69, 0.69, 2.1], FROTH[1]  # falling bubbles smear along z at equal volume
    froth = [balls(*part, shape) for part, shape in zip(froth, (streak, FROTH)) if len(part[0])]
    froth = merge(froth) if froth else empty()
    return [stream(x[jet], d), sheet(x[wet], d), balls(x[free], 0.62 * d, BEAD), froth]


def pose(stage, view):
    """Override the captured camera with a photographic lens."""
    a, b = math.radians(view.azimuth), math.radians(view.elevation)
    ray = np.array([-math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b), math.sin(b)])
    eye = np.array(view.target) + ray * view.distance
    frame = look_at(eye, view.target)
    camera = stage.GetPrimAtPath(CAMERA)
    camera.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*eye))
    turn = Gf.Matrix4d(frame.T.tolist()).ExtractRotationQuat()
    camera.GetAttribute("xformOp:orient").Set(turn)
    lens = UsdGeom.Camera(camera)
    lens.CreateHorizontalApertureAttr().Set(36.0)
    lens.CreateVerticalApertureAttr().Set(20.25)
    lens.CreateFocalLengthAttr().Set(view.lens_mm)
    lens.CreateFStopAttr().Set(100.0 * view.f_stop)
    lens.CreateFocusDistanceAttr().Set(float((eye - np.array(view.focus)) @ frame[:3, 2]))


def write(mesh, part, code):
    v, f, n = part
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v)), code)
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(n)), code)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(f), 3, "i")), code)
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel())), code)
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([v.min(0), v.max(0)])), code)


def compose(episode, output, data, frames, spacing, fps, *, view=VIEW, scatter=True):
    """Write a render-only layer above ``episode``; time code ``i`` shows recorded frame ``frames[i]``."""
    stage = Usd.Stage.CreateNew(str(output))
    layer = stage.GetRootLayer()
    layer.subLayerPaths = [str(episode)]
    stage.SetFramesPerSecond(fps)
    stage.SetTimeCodesPerSecond(fps)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    kitchen = Kitchen(stage, Finishes(stage, output.parent / "maps"))
    kitchen.fixture(ENV)
    kitchen.shell()
    kitchen.room()
    kitchen.hand(ENV)
    kitchen.props()
    kitchen.lights()
    pose(stage, view)

    clear = omni_surface(
        stage,
        "/FaucetWater/Water",
        diffuse_reflection_weight=0.0,
        specular_reflection_roughness=0.015,
        specular_reflection_ior=1.333,
        enable_specular_transmission=True,
        specular_transmission_weight=1.0,
        specular_transmission_color=(0.985, 0.995, 0.995),
    )
    air = omni_surface(
        stage,
        "/FaucetWater/EntrainedAir",
        diffuse_reflection_color=(0.80, 0.84, 0.85),
        specular_reflection_roughness=0.2,
    )
    meshes = []
    for name, material in (("Jet", clear), ("Sheet", clear), ("Droplets", clear), ("Bubbles", air)):
        mesh = UsdGeom.Mesh.Define(stage, f"/FaucetWater/{name}")
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.SetNormalsInterpolation("vertex")
        for create in (mesh.CreatePointsAttr, mesh.CreateNormalsAttr, mesh.CreateExtentAttr):
            create()
        mesh.CreateFaceVertexCountsAttr()
        mesh.CreateFaceVertexIndicesAttr()
        # The path tracer has no caustics; clear water would otherwise cast an opaque shadow.
        shade = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool)
        shade.Set(material is clear)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        meshes.append(mesh)
    if not scatter:
        meshes.pop().GetPrim().SetActive(False)
    for code, frame in enumerate(frames):
        for mesh, part in zip(meshes, water(data / f"{frame:03d}.npz", spacing)):
            write(mesh, part, code)
    layer.subLayerPaths = []  # render_usd puts this layer above the episode
    layer.Save()
    return kitchen
