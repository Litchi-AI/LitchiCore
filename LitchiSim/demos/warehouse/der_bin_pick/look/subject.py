"""New surfaces for the recorded robot, connector, cables and tray.

Every skin reuses the recorded points and moves with the recorded prim, so shapes, poses and timing stay as solved.
"""

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import set_points
from litchisim.render.ovrtx.solids import Part, creased, grid_faces, unit

from ..bench import TRAY
from . import maps

# Paint classes of the Panda meshes, told apart by vertex colour (linear RGB).
PAINT = {
    "shell": (1.0, 1.0, 1.0),
    "cast": (0.55, 0.55, 0.55),
    "joint": (0.25, 0.25, 0.25),
    "accent": (0.0, 0.5, 0.8),
    "signal": (0.0, 1.0, 0.0),
}
SKINS = {
    "plug/shell": "nylon",
    "plug/ferrule": "tin",
    "plug/contact": "gold",
    "plug/latch": "latch",
    "pad_0": "rubber",
    "pad_1": "rubber",
    "bench/tray": "tray",
    "bench/trim": "rim",
    "bench/bumpers": "corner",
    "bench/grab": "corner",
    "bench/panda_plinth": "graphite",
    "bench/studs": "steel",
    "bench/toolstrip": "graphite",
    "bench/track": "machined",
}
# The first cable end belongs to the connector; sleeves then alternate between far and near ends.
END_SLEEVES = ((None, 0), (2, 1), (4, 3), (6, 5))
JACKETS = "orange", "black", "teal", "navy"


class Record:
    """The captured stage, with rigid poses and cable centrelines per frame."""

    def __init__(self, folder, report):
        data = np.load(folder / "trajectory.npz")
        self.stage = Usd.Stage.Open(str(folder / "episode.usdc"))
        self.paths = report["mesh_paths"]
        self.names = list(self.paths)
        self.lines, self.poses = data["cable_points"], data["mesh_poses"]
        self.frames, self.fps = len(self.lines), report["fps"]

    def pose(self, name):
        """Positions (frames, 3) and rotation matrices (frames, 3, 3) of one rigid part."""
        rows = self.poses[:, self.names.index(name)]
        return rows[:, :3], Rotation.from_quat(rows[:, 3:]).as_matrix()

    def mesh(self, name):
        mesh = UsdGeom.Mesh(self.stage.GetPrimAtPath(f"{self.paths[name]}/Geometry"))
        colors = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor").Get()
        faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        return np.array(mesh.GetPointsAttr().Get(), float), faces, None if colors is None else np.array(colors)


def hide(scene, path):
    UsdGeom.Imageable(scene.stage.OverridePrim(path)).CreateVisibilityAttr("invisible")


def skin(scene, record, name, finish, part):
    root = record.paths[name]
    hide(scene, f"{root}/Geometry")
    scene.add(finish, part, path=f"{root}/{finish}")


def robot(scene, record):
    names, tones = list(PAINT), np.array(list(PAINT.values()))
    for name in record.names:
        if not name.startswith("robot/"):
            continue
        v, f, colors = record.mesh(name)
        coarse = len(f) < 1000 and "finger" not in name
        part = creased(v, f, 62.0 if coarse else 35.0)
        if "finger" in name:
            kind = np.full(len(part.f), "machined")
        elif coarse:
            kind = np.full(len(part.f), "cast")
        else:
            # ``creased`` drops slivers, so look the colours up by position.
            order = {tuple(p): c for p, c in zip(np.round(v, 7), colors[:, :3])}
            tone = np.array([order[tuple(p)] for p in np.round(part.v, 7)]).reshape(-1, 3, 3).mean(1)
            kind = np.array(names)[np.linalg.norm(tone[:, None] - tones, axis=2).argmin(1)]
        for finish in np.unique(kind):
            keep = part.f[kind == finish].ravel()
            piece = Part(part.v[keep], np.arange(len(keep)).reshape(-1, 3), part.n[keep], part.uv[keep])
            skin(scene, record, name, finish, piece)


def fittings(scene, record):
    for name, finish in SKINS.items():
        skin(scene, record, name, finish, creased(*record.mesh(name)[:2], 30.0))
    for name in record.names:
        if name.startswith(("sleeve_", "ring_")):
            part = creased(*record.mesh(name)[:2], 30.0)
            skin(scene, record, name, "shrink" if name.startswith("sleeve_") else "tin", part)
    # The liner and the lead support are two boxes of one recorded mesh.
    v, f, _ = record.mesh("bench/pad")
    corner = np.array([TRAY[0], TRAY[1]]) - np.array(maps.LINER) / 2
    sheet = creased(v, f[: len(f) // 2], 30.0)
    skin(scene, record, "bench/pad", "liner", sheet._replace(uv=(sheet.v[:, :2] - corner) / maps.LINER))
    skin(scene, record, "bench/pad", "support", creased(v, f[len(f) // 2 :], 30.0))


def spline(points, steps):
    """The renderer's clamped uniform cubic B-spline through (frames, points, 3) controls."""
    p = np.pad(points, ((0, 0), (2, 2), (0, 0)), mode="edge")
    t = (np.arange(steps) / steps)[None, None, :, None]
    a, b, c, d = (p[:, k : p.shape[1] - 3 + k, None] for k in range(4))
    curve = (a * (1 - t) ** 3 + b * (3 * t**3 - 6 * t**2 + 4)) / 6
    curve = curve + (c * (-3 * t**3 + 3 * t**2 + 3 * t + 1) + d * t**3) / 6
    return np.concatenate([curve.reshape(len(p), -1, 3), points[:, -1:]], axis=1)


def carried_frames(curve, start, end):
    """Material x axes (frames, rings, 3) along each centreline.

    ``start`` is the x axis of the rigid part at the first ring. ``end`` is that of the part on the last ring; its
    turn since frame 0 is spread evenly along the lead.
    """
    tangent = unit(np.gradient(curve, axis=1))
    x = np.empty_like(curve)
    x[:, 0] = unit(start - tangent[:, 0] * (start * tangent[:, 0]).sum(1, keepdims=True))
    for k in range(1, curve.shape[1]):
        x[:, k] = unit(x[:, k - 1] - tangent[:, k] * (x[:, k - 1] * tangent[:, k]).sum(1, keepdims=True))
    y = np.cross(tangent, x)
    angle = np.unwrap(np.arctan2((end * y[:, -1]).sum(1), (end * x[:, -1]).sum(1)))
    turn = ((angle - angle[0])[:, None] * np.linspace(0, 1, curve.shape[1]))[..., None]
    return tangent, x * np.cos(turn) + y * np.sin(turn)


def cables(scene, record, turn=-1 / 6):
    """Sweep each centreline at the physical radius, with map coordinates fixed to the jacket.

    ``turn`` rolls the print, in turns; the default shows it to the film camera.
    """
    width = UsdGeom.BasisCurves(record.stage.GetPrimAtPath("/World/rope_00")).GetWidthsAttr().Get()
    radius = float(width[0]) / 2
    for k, (near, far) in enumerate(END_SLEEVES):
        steps, sections = (5, 40) if k == 0 else (3, 28)
        curve = spline(record.lines[:, k].astype(float), steps)
        start = record.pose("plug/shell")[1][:, :, 1] if near is None else record.pose(f"sleeve_{near}")[1][:, :, 0]
        tangent, x = carried_frames(curve, start, record.pose(f"sleeve_{far}")[1][:, :, 0])
        angle = np.linspace(0, 2 * np.pi, sections + 1)[:, None]
        side = np.cross(x, tangent)  # turns so that (length, angle, outward) is right-handed
        n = x[:, :, None] * np.cos(angle) + side[:, :, None] * np.sin(angle)
        v = curve[:, :, None] + radius * n
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve[0], axis=0), axis=1))]
        uv = np.dstack(np.broadcast_arrays(length[:, None] / maps.PRINT, angle[:, 0] / (2 * np.pi) + turn))
        hide(scene, f"/World/rope_{k:02d}")
        faces = grid_faces(curve.shape[1], sections + 1)
        part = Part(v[0].reshape(-1, 3), faces, n[0].reshape(-1, 3), uv.reshape(-1, 2))
        mesh = scene.add(JACKETS[k], part, path=f"/World/Station/Cable{k}")
        for frame in range(record.frames):
            set_points(mesh, v[frame].reshape(-1, 3), n[frame], frame)
