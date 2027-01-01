"""Render the glue-two-boards shot with OVRTX.

    litchisim demo render glue-two-boards --out DIR [--record RUN_DIR] [--width 1920] [--samples 64]
    python -m demos.industrial.glue_two_boards.render_ovrtx --out DIR [--record RUN_DIR] [--still FRAME]

Without ``--record`` the shot is simulated first (as ``litchisim run glue-two-boards``). The stage replays the
record exactly. The robot comes from the shared dual-FR3/Sharpa visual meshes posed by the recorded joints. Board B
and the bottle use their recorded poses. The glue is the surface of the recorded MPM particles (the shared
``render.reconstruct.reconstruct_frame``, then Taubin smoothing for display). The workshop around the bench is
the render-only environment layer ``render.ovrtx.environment`` (CC0 Poly Haven HDRI and textures, see
``data/runtime/glue_two_boards/SOURCES.md``). Output: ``DIR/glue-two-boards.mp4`` (1920 x 1080, 25 fps).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import yaml

from .cell import robot_kinematics
from . import workshop

ROOT = Path(__file__).resolve().parents[3]
MEDIA = "glue-two-boards.mp4"
TEX = ROOT / "data/runtime/glue_two_boards/textures"


# ---------------------------------------------------------------- simulation
def simulate(config: Path, out: Path) -> None:
    """The same headless run as `litchisim run glue-two-boards`, writing its record to ``out``."""
    from litchisim.engine.runner import main as run
    from .scene import build

    run(build, demo_name="glue_two_boards", argv=["--config", str(config), "--headless", "--set", f"output.dir={out}"])


# ---------------------------------------------------------------- glue surface
_SURF = {}


def _surface(job):
    from litchisim.render.reconstruct import reconstruct_frame
    import trimesh
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    points, p = job
    if len(points) < 8:
        return None
    # Disjoint kernel supports can be reconstructed independently. This avoids
    # allocating a dense grid through the empty space between a bead and drips.
    # Conservatively group occupied cells instead of materializing hundreds
    # of redundant neighbor edges per particle. Any overlapping particle
    # supports remain in the same group; reconstruction still uses every
    # original particle. Joining nearby disjoint groups is harmless.
    cells, particle_cell = np.unique(np.floor(points/p["h"]).astype(np.int64),
                                    axis=0, return_inverse=True)
    centers = (cells+.5)*p["h"]
    pairs = cKDTree(centers).query_pairs((2+np.sqrt(3))*p["h"], output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs), np.uint8), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(cells), len(cells)))
    count, cell_labels = connected_components(graph, directed=False)
    labels = cell_labels[particle_cell]
    vertices, faces, offset = [], [], 0
    for component in range(count):
        cloud = points[labels == component].astype(np.float64)
        mesh = reconstruct_frame(cloud, particle_radius=p["r"], voxel_size=p["voxel"],
                                 h_support=p["h"], iso_value=p["iso"], pad=2 * p["h"],
                                 grid_origin=np.zeros(3))
        if mesh is None or len(mesh.faces) == 0:
            continue
        # Use a numeric, deduplicated adjacency. Trimesh's default boolean
        # COO normalization can lose duplicate-edge weights at merged marching
        # cubes vertices, giving non-unit rows and pulling vertices toward the
        # world origin. That creates centimetre-long spikes from sub-mm faces.
        edges = mesh.edges_unique
        row, col = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
        adjacency = coo_matrix((np.ones(len(row)), (row, col)),
                               shape=(len(mesh.vertices), len(mesh.vertices))).tocsr()
        sums = np.asarray(adjacency.sum(axis=1)).ravel()
        isolated = np.flatnonzero(sums == 0)
        if len(isolated):
            adjacency += coo_matrix((np.ones(len(isolated)), (isolated, isolated)),
                                    shape=adjacency.shape).tocsr()
            sums[isolated] = 1
        laplacian = adjacency.multiply((1 / sums)[:, None])
        trimesh.smoothing.filter_taubin(mesh, iterations=p["smooth"], laplacian_operator=laplacian)
        vertices.append(np.asarray(mesh.vertices, np.float32))
        faces.append(np.asarray(mesh.faces, np.int32) + offset)
        offset += len(mesh.vertices)
    return (np.concatenate(vertices), np.concatenate(faces)) if vertices else None


def glue_surfaces(rec: dict, cfg: dict, frames) -> list:
    """One (vertices, faces) or None per frame."""
    look = cfg["render"]["look"]["glue"]
    s = float(cfg["glue"]["spacing"])
    h = float(look["support"])
    if h < 2 * s:
        raise ValueError("glue reconstruction support must be at least twice particle spacing")
    # the kernel sum deep inside a lattice of the particle spacing sets the iso level
    radius_cells = int(np.ceil(h / s))
    g = np.arange(-radius_cells, radius_cells + 1) * s
    lat = np.stack(np.meshgrid(g, g, g), -1).reshape(-1, 3)
    t = np.linalg.norm(lat, axis=1) / h
    inside = float((((1 - t) ** 4) * (1 + 4 * t))[t < 1].sum())
    p = dict(r=0.5 * s, voxel=float(look["voxel"]), h=h, iso=float(look["iso"]) * inside, smooth=int(look["smooth"]))
    offsets = np.r_[0, np.cumsum(rec["glue_counts"])]
    jobs = [(rec["glue"][offsets[f]:offsets[f + 1]], p) for f in frames]
    with ProcessPoolExecutor(max_workers=int(look["workers"])) as pool:
        return list(pool.map(_surface, jobs, chunksize=2))


def film_surface(rec, cfg, frame):
    """Display the solved depth-averaged liquid volume, not an added bead."""
    from scipy.spatial.transform import Rotation
    from .film import Film

    volume = rec["film"][frame]
    if not np.any(volume):
        return None
    film = Film(cfg["scene"], cfg["glue"]["viscosity"], cfg["glue"]["spacing"])
    pose = rec["board"][frame]
    rotation = Rotation.from_quat(pose[3:])
    if "lower_board" in rec:
        lower = rec["lower_board"][frame]
        inv = Rotation.from_quat(lower[3:]).inv()
        pose = np.r_[film.c + inv.apply(pose[:3]-lower[:3]), (inv*rotation).as_quat()]
        rotation = inv*rotation
    h, width, centers = film.geometry(pose[:3], rotation)
    normal = rotation.as_matrix()[:, 2]
    vertices, faces = [], []
    triangles = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],
                          [0,1,5],[0,5,4],[1,2,6],[1,6,5],
                          [2,3,7],[2,7,6],[3,0,4],[3,4,7]], np.int32)
    for j in np.flatnonzero((volume > 0) & (h > 0) & (width > 0)):
        wet = min(width[j], volume[j]/(h[j]*film.dy))
        x0, x1 = centers[j,0]-wet/2, centers[j,0]+wet/2
        y0, y1 = film.y[j]-film.dy/2, film.y[j]+film.dy/2
        xy = np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
        z = pose[2]+(-film.hb[2]-(xy[:,0]-pose[0])*normal[0]
                     -(xy[:,1]-pose[1])*normal[1])/normal[2]
        vertices.append(np.r_[np.c_[xy,np.full(4,film.top)],np.c_[xy,z]])
        faces.append(triangles+8*(len(vertices)-1))
    if not vertices:
        return None
    from trimesh.remesh import subdivide_to_size
    v, f = subdivide_to_size(np.concatenate(vertices), np.concatenate(faces), max_edge=0.002)
    return v.astype(np.float32), f.astype(np.int32)


def edge_surface(volume, board):
    """Join the recorded side-strip volumes with quarter-round, volume-preserving sections."""
    if not np.any(volume):
        return None
    c = np.asarray(board["center"])
    half = np.asarray(board["size"])/2
    dy = 2*half[1]/len(volume)
    theta = np.linspace(0, np.pi/2, 13)
    # Use the area of the actual polygon in the mesh.
    area = .5*np.sin(np.diff(theta)).sum()
    unit_x = np.r_[0., np.cos(theta)]
    unit_z = np.r_[0., -np.sin(theta)]
    ring = np.arange(len(unit_x))
    following = np.roll(ring, -1)
    vertices, faces = [], []
    offset = 0
    for side, sign in enumerate((-1, 1)):
        wet = volume[:, side] > 0
        starts = np.flatnonzero(wet & ~np.r_[False, wet[:-1]])
        ends = np.flatnonzero(wet & ~np.r_[wet[1:], False]) + 1
        for start, end in zip(starts, ends):
            square = volume[start:end, side]/(dy*area)
            boundary = np.sqrt(np.r_[0., np.minimum(square[1:], square[:-1]), 0.])
            lo, hi = boundary[:-1], boundary[1:]
            # Integral of r(y)^2 over two linear half-strips is the recorded volume / area.
            mid = (np.sqrt((lo+hi)**2 + 8*(6*square-lo**2-hi**2)) - lo-hi)/4
            radius = np.empty(2*len(mid)+1)
            radius[::2], radius[1::2] = boundary, mid
            y = c[1]-half[1] + dy*(start + .5*np.arange(len(radius)))
            x = c[0] + sign*(half[0] + radius[:, None]*unit_x)
            z = c[2]+half[2] + radius[:, None]*unit_z
            vertices.append(np.stack((x, np.broadcast_to(y[:, None], x.shape), z), axis=-1).reshape(-1, 3))
            first = offset + np.arange(len(radius)-1)[:, None]*len(ring)
            a, b = first+ring, first+following
            lower = np.stack((a, b, b+len(ring)), axis=-1)[1:]
            upper = np.stack((a, b+len(ring), a+len(ring)), axis=-1)[:-1]
            tris = np.concatenate((lower.reshape(-1, 3), upper.reshape(-1, 3)))
            faces.append(tris if sign > 0 else tris[:, ::-1])
            offset += len(radius)*len(ring)
    return np.concatenate(vertices).astype(np.float32), np.concatenate(faces).astype(np.int32)


def _frame_surface(stage, path, surface, material, frame, *, to_world=None):
    """Keep topology and points immutable; only visibility changes per frame.

    USD may deduplicate equal point arrays independently of topology samples.
    A separate prim prevents interpolation between unrelated vertex indices,
    including fractional sample times in the renderer.
    """
    from pxr import UsdGeom
    from demos.household.courier_bag.export_replay import _mesh, _vertex_normals

    if surface is None:
        return
    v, f = surface
    if to_world is not None:
        # The renderer streams one immutable surface per frame. An invisible
        # mesh can retain its parent's transform from the start of the chunk.
        # Bake this frame's wood motion before authoring the world-space mesh.
        v = (v @ to_world[:3, :3].T + to_world[:3, 3]).astype(np.float32)
    mesh = _mesh(stage, f"{path}/frame_{frame:04d}", f, material, v,
                 normals=_vertex_normals(v.astype(np.float64), f))
    vis = mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    vis.Set(UsdGeom.Tokens.invisible, frame - 1)
    # A render time converted from seconds can lie just below an integer
    # time code. Center the visibility interval on its intended sample.
    vis.Set(UsdGeom.Tokens.inherited, frame - .5)
    vis.Set(UsdGeom.Tokens.invisible, frame + .5)


# ---------------------------------------------------------------- robot
def robot_poses(kin, rec: dict, frames) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    names = [str(n) for n in rec["joint_names"]]
    col = {n: i for i, n in enumerate(names)}
    arm = {s: [col[f"{s}_fr3v2_joint{i}"] for i in range(1, 8)] for s in ("left", "right")}
    parts = kin.all_visual_parts
    out = np.zeros((len(frames), len(parts), 4, 4), np.float32)
    for k, f in enumerate(frames):
        q = rec["q"][f].astype(np.float64)
        kin.set_dual_arm_q(q[arm["left"]], q[arm["right"]])
        left = np.zeros(kin.hand.nq)
        for n, a in kin._hand_qadr.items():
            left[a] = q[col[n]]
        right = np.zeros(kin.right_hand.nq)
        for n, a in kin._right_hand_qadr.items():
            right[a] = q[col[n]]
        kin.set_dual_hand_q(left, right)
        for j, part in enumerate(parts):
            p, quat = kin.visual_pose(part)
            out[k, j, :3, :3] = Rotation.from_quat(quat).as_matrix()
            out[k, j, :3, 3] = p
            out[k, j, 3, 3] = 1.0
    return out


# ---------------------------------------------------------------- stage
def _pose_matrix(row) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    M = np.eye(4)
    M[:3, :3] = Rotation.from_quat(row[3:7]).as_matrix()
    M[:3, 3] = row[:3]
    return M


def _tex(name):
    d = TEX / name
    return dict(albedo=(d / f"{name}_diff_2k.jpg", None, None),
                roughness=(d / f"{name}_rough_2k.jpg", None, None),
                normal=(d / f"{name}_nor_gl_2k.jpg", (2.0, 2.0, 2.0, 1.0), (-1.0, -1.0, -1.0, 0.0)))


def _cylinder(stage, path, radius0, radius1, z0, z1, material, n=48):
    """A closed (frustum) cylinder along local z."""
    from demos.household.courier_bag.export_replay import _mesh

    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring0 = np.c_[radius0 * np.cos(a), radius0 * np.sin(a), np.full(n, z0)]
    ring1 = np.c_[radius1 * np.cos(a), radius1 * np.sin(a), np.full(n, z1)]
    pts = np.r_[ring0, ring1, [[0, 0, z0], [0, 0, z1]]]
    tri = []
    for i in range(n):
        j = (i + 1) % n
        tri += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    st = np.c_[np.r_[a, a, 0, 0] / (2 * np.pi), np.r_[np.zeros(n), np.ones(n), 0, 1]]
    return _mesh(stage, path, np.array(tri), material, pts, st=st)


def update_look(stage, cfg: dict, rec: dict, frames) -> None:
    """Author cameras and task fill light without changing recorded geometry."""
    from pxr import Gf, UsdGeom, UsdLux
    look = cfg["render"]["look"]
    for name, cam in look["cameras"].items():
        camera = UsdGeom.Camera.Define(stage, f"/World/{name.capitalize()}Camera")
        camera.CreateShutterOpenAttr(0.0)
        camera.CreateShutterCloseAttr(0.0)
        # USD optical lengths are tenths of a scene unit, not millimetres.
        # This stage uses metres: 1 mm = 0.01 camera units.
        camera.CreateHorizontalApertureAttr(0.36)
        camera.CreateVerticalApertureAttr(0.2025)
        camera.CreateFocalLengthAttr(0.01 * float(cam["focal_length_mm"]))
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50.0))
        camera.CreateFStopAttr(float(cam["f_stop"]))
        camera.CreateFocusDistanceAttr(float(np.linalg.norm(np.subtract(cam["target"], cam["position"]))))
        op = camera.MakeMatrixXform()
        for k, f in enumerate(frames):
            u = np.clip((float(rec["t"][f]) - cam["close_start"]) /
                        max(cam["close_end"] - cam["close_start"], 1e-6), 0, 1)
            u = u ** 3 * (10 - 15 * u + 6 * u * u)
            position = (1 - u) * np.asarray(cam["position"]) + u * np.asarray(cam["close_position"])
            target = (1 - u) * np.asarray(cam["target"]) + u * np.asarray(cam["close_target"])
            focal = (1 - u) * cam["focal_length_mm"] + u * cam["close_focal_length_mm"]
            if ("jaw_open" in rec and rec["jaw_open"][f] > 0 and "lift_position" in cam):
                position, target = np.asarray(cam["lift_position"]), np.asarray(cam["lift_target"])
                focal = cam["lift_focal_length_mm"]
            view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
            op.Set(view.GetInverse(), k)
            camera.GetFocalLengthAttr().Set(0.01 * float(focal), k)
            camera.GetFocusDistanceAttr().Set(float(np.linalg.norm(target - position)), k)

    fill = UsdLux.RectLight.Define(stage, "/World/JointFill")
    fill.CreateWidthAttr(0.5)
    fill.CreateHeightAttr(0.5)
    fill.CreateIntensityAttr(3000.0)
    fill.CreateColorAttr(Gf.Vec3f(1.0, 0.99, 0.96))
    board = cfg["scene"]["board_a"]
    center = np.asarray(board["center"], float)
    position = center+[-.4, -.07, .35]
    target = center+[0, 0, board["size"][2]/2+.03]
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    fill.MakeMatrixXform().Set(view.GetInverse())

    # A broad rear softbox reveals the wet seam only in the close shot.
    rear = UsdLux.RectLight.Define(stage, "/World/RearJointFill")
    rear.CreateWidthAttr(0.6)
    rear.CreateHeightAttr(0.4)
    rear.CreateColorAttr(Gf.Vec3f(1.0, 0.99, 0.96))
    intensity = rear.CreateIntensityAttr(0.0)
    close_start = look["cameras"]["main"]["close_start"]
    for k, f in enumerate(frames):
        intensity.Set(2200.0 if float(rec["t"][f]) > close_start else 0.0, k)
    position = center + [-0.35, -0.15, 0.22]
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    rear.MakeMatrixXform().Set(view.GetInverse())


def write_stage(cfg: dict, rec: dict, kin, frames, path: Path, *, fps: float) -> int:
    maps = workshop.finish_maps(path.parent, TEX / "coated_pine")
    return _write_stage(cfg, rec, kin, frames, path, fps=fps, maps=maps)


def _write_stage(cfg, rec, kin, frames, path, *, fps, maps):
    from pxr import Gf, Usd, UsdGeom
    from demos.household.courier_bag.export_replay import _material, _mesh, _xform_samples
    from demos.household.courier_bag.render_look import _box

    sc, look = cfg["scene"], cfg["render"]["look"]
    n = len(frames)
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n - 1)
    update_look(stage, cfg, rec, frames)

    bench = _material(stage, "Bench", textures=_tex("plywood"))
    pine = _material(stage, "Pine", textures=maps["pine"])
    jaw = _material(stage, "Jaw", textures=_tex("plywood"))
    steel = _material(stage, "Steel", color=(0.64, 0.65, 0.66), roughness=0.26, metallic=1.0)
    iron = _material(stage, "Iron", color=(0.135, 0.14, 0.15), roughness=0.34, metallic=0.56)
    b = sc["bench"]
    _box(stage, "/World/Bench/top", (b["x"][0], b["y"][0], -0.05), (b["x"][1], b["y"][1], 0.0), bench,
         tile=float(look["bench_tile"]))
    a, v = sc["board_a"], sc["vise"]
    ca, sa = np.asarray(a["center"], float), np.asarray(a["size"], float)
    ax0, ax1 = ca[0] - sa[0] / 2, ca[0] + sa[0] / 2
    L, t, hj = v["jaw_length"], v["jaw_thickness"], v["jaw_height"]
    base_z = v["base_z"]
    _box(stage, "/World/Vise/rear", (ax0 - t, -L / 2, base_z), (ax0, L / 2, base_z+hj), jaw, tile=0.3)
    jaw_root = "/World/Vise"
    lower_root = "/World"
    board_motion = [None]*n
    if "lower_board" in rec:
        board_motion = [_pose_matrix(rec["lower_board"][f]) for f in frames]
        for tr in board_motion:
            tr[:3, 3] -= tr[:3, :3]@ca
        lower_root = "/World/LowerBoardFrame"
        _xform_samples(stage, lower_root, board_motion, range(n))
        jaw_root = "/World/Vise/MovingJaw"
        shifts = [np.eye(4) for _ in frames]
        for tr, f in zip(shifts, frames):
            tr[0, 3] = rec["jaw_open"][f]
        _xform_samples(stage, jaw_root, shifts, range(n))
    _box(stage, jaw_root+"/front", (ax1, -L / 2, base_z), (ax1 + t, L / 2, base_z+hj), jaw, tile=0.3)
    for k, y in enumerate(v["screw_y"]):
        x0, x1 = ax0 - t - v["screw_overhang"], ax1 + t + v["screw_overhang"]
        shaft = _xform_samples(stage, f"{jaw_root}/screw_{k}", [np.array([[0, 0, 1, x0], [0, 1, 0, y],
                                                                        [-1, 0, 0, v["screw_z"]], [0, 0, 0, 1]])], [0])
        _cylinder(stage, f"{shaft.GetPath()}/mesh", v["screw_radius"], v["screw_radius"], 0.0, x1 + 0.02 - x0, steel)
        wheel = _xform_samples(stage, f"{jaw_root}/wheel_{k}", [np.array([[0, 0, 1, x1 + 0.02], [0, 1, 0, y],
                                                                         [-1, 0, 0, v["screw_z"]], [0, 0, 0, 1]])], [0])
        _cylinder(stage, f"{wheel.GetPath()}/mesh", 0.02, 0.02, 0.0, 0.022, iron)
    board = _box(stage, lower_root+"/BoardA", ca - sa / 2, ca + sa / 2, pine, tile=0.6)
    workshop.pine_uv(board, False)
    for fixture in sc["guides"]:
        c, s = np.asarray(fixture["center"]), np.asarray(fixture["size"]) / 2
        _box(stage, f"/World/Fixture/{fixture['name']}", c - s, c + s, jaw, tile=0.3)
    sb = np.asarray(sc["board_b"]["size"], float) / 2
    xf = _xform_samples(stage, "/World/BoardB", [_pose_matrix(rec["board"][f]) for f in frames], range(n))
    board = _box(stage, f"{xf.GetPath()}/mesh", -sb, sb, pine, tile=0.6)
    workshop.pine_uv(board, True)

    # the glue bottle: cream squeeze body, red cap and spout (body frame: +z to the nozzle)
    bo = sc["bottle"]
    body = _material(stage, "BottleBody", color=(0.86, 0.82, 0.70), roughness=0.45)
    label = _material(stage, "BottleLabel", roughness=0.5,
                      textures={"albedo": (TEX.parent / "bottle_label.png", None, None)})
    cap = _material(stage, "BottleCap", color=(0.63, 0.065, 0.04), roughness=0.39, textures=maps["cap"])
    nozzle = _material(stage, "Spout", color=(0.68, 0.064, 0.04), roughness=0.32)
    xf = _xform_samples(stage, "/World/Bottle", [_pose_matrix(rec["bottle"][f]) for f in frames], range(n))
    z0, z1, r = bo["body_z"][0], bo["body_z"][1], bo["radius"]
    _cylinder(stage, f"{xf.GetPath()}/body", r, r, z0, z1, body)
    _cylinder(stage, f"{xf.GetPath()}/label", r + 0.0004, r + 0.0004, z0 + 0.02, z1 - 0.025, label)
    _cylinder(stage, f"{xf.GetPath()}/shoulder", r, bo["cap_radius"], z1, z1 + 0.012, body)
    _cylinder(stage, f"{xf.GetPath()}/cap", bo["cap_radius"], bo["cap_radius"], z1 + 0.012, z1 + 0.026, cap)
    _cylinder(stage, f"{xf.GetPath()}/spout", 0.0065, 0.0016, z1 + 0.026, bo["tip_z"], nozzle)

    # glue
    g = look["glue"]
    glue = _material(stage, "Glue", color=tuple(g["color"]), roughness=float(g["roughness"]),
                     clearcoat=float(g["clearcoat"]))
    # Opaque wet emulsion: a short scattering length softens the cream surface
    # without turning the bead into clear resin. Keep PreviewSurface fallback.
    from pxr import Sdf, UsdShade
    from demos.household.courier_bag.export_replay import _linear
    shader = UsdShade.Shader.Define(stage, "/World/Looks/Glue/WetPVA")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath("OmniSurface.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniSurface", "mdl")
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for name, value in {"diffuse_reflection_weight": 1.0, "specular_reflection_weight": 1.0,
                        "coat_weight": float(g["clearcoat"]), "coat_roughness": 0.35 * float(g["roughness"]),
                        "specular_reflection_roughness": float(g["roughness"]),
                        "subsurface_weight": 0.12, "subsurface_scale": 0.0002}.items():
        shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(value)
    shader.CreateInput("enable_diffuse_transmission", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("enable_specular_transmission", Sdf.ValueTypeNames.Bool).Set(False)
    for name in ("diffuse_reflection_color", "subsurface_transmission_color", "subsurface_scattering_color"):
        shader.CreateInput(name, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, _linear(g["color"]))))
    glue.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    glue.CreateVolumeOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    surfaces = glue_surfaces(rec, cfg, frames)
    for k, s in enumerate(surfaces):
        _frame_surface(stage, "/World/Glue", s, glue, k)

    for k, frame in enumerate(frames):
        _frame_surface(stage, "/World/WetFilm", film_surface(rec, cfg, frame), glue, k, to_world=board_motion[k])
        if "wet_edge" in rec:
            surface = edge_surface(rec["wet_edge"][frame], cfg["scene"]["board_a"])
            _frame_surface(stage, "/World/WetEdge", surface, glue, k, to_world=board_motion[k])

    # robot: painted white FR3 links, dark joint covers, light grey Sharpa shells, black elastomer pads
    white = _material(stage, "FR3_white", color=(0.85, 0.85, 0.84), textures=maps["satin"], clearcoat=0.21)
    dark = _material(stage, "FR3_dark", color=(0.073, 0.076, 0.086), textures=maps["satin"])
    base = _material(stage, "Carrier", color=(0.2, 0.2, 0.21), roughness=0.4, metallic=0.5)
    shell = _material(stage, "Hand_shell", color=(0.75, 0.765, 0.78), textures=maps["satin"])
    rubber = _material(stage, "Hand_rubber", color=(0.035, 0.035, 0.04), roughness=0.7)
    poses = robot_poses(kin, rec, frames)
    for k, part in enumerate(kin.all_visual_parts):
        c = np.asarray(part.vertex_colors[0][:3], float) if len(part.vertex_colors) else np.ones(3)
        if "elastomer" in part.name or (c[1] > 0.9 and c[0] < 0.3):
            mat = rubber
        elif "_sharpa/" in part.name:
            mat = shell if c.mean() > 0.3 else dark
        elif "dual_arm_base" in part.name:
            mat = base
        else:
            mat = white if c.mean() > 0.5 else dark
        name = part.name.replace("robot/", "").replace("/", "_")
        xf = _xform_samples(stage, f"/World/Robot/{name}", poses[:, k], range(n))
        axes = np.argsort(np.ptp(part.vertices, axis=0))[-2:]
        st = part.vertices[:, axes] / 0.13 if mat in (white, dark, shell) else None
        _mesh(stage, f"{xf.GetPath()}/mesh", part.faces, mat, part.vertices, st=st)
    stage.GetRootLayer().Save()
    return n


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--config", type=Path, help="use the supplied shot and camera settings")
    parser.add_argument("--record", type=Path, help="a run directory (or its record.npz); default: simulate first")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--samples", type=int, help="path-tracing samples per pixel (default render.look.samples)")
    parser.add_argument("--still", type=int, help="render this one frame to still.png")
    parser.add_argument("--frames", help="START:END (inclusive) frames to put on the stage")
    parser.add_argument("--step", type=int, default=1, help="use every N-th recorded frame (previews)")
    parser.add_argument("--chunk-frames", type=int, default=32,
                        help="limit immutable surface geometry resident in each render worker")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--python", type=Path)
    parser.add_argument("--ffmpeg", type=Path)
    args = parser.parse_args(argv)
    config = args.config or ROOT / "configs" / "glue_two_boards.yaml"
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    look = cfg["render"]["look"]
    # The release framing belongs to the stock film only. A supplied run
    # config, like the public stage writer, uses its own recorded camera.
    if args.config is None:
        look["cameras"]["main"].update(
            position=[1.065, 0.27, 0.61], target=[0.486, 0.016, 0.363], focal_length_mm=46,
            close_position=[0.155, 0.398, 0.399], close_target=[0.495, 0.054, 0.331],
            close_focal_length_mm=54,
            lift_position=[1.105, -0.153, 0.364], lift_target=[0.5, 0.027, 0.352],
            lift_focal_length_mm=43,
        )
    samples = args.samples or int(look["samples"])
    out = args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    if args.record is None:
        simulate(config, out / "sim")
        source = out / "sim/record.npz"
    else:
        source = args.record.expanduser().resolve()
        source = source if source.is_file() else source / "record.npz"
    rec = dict(np.load(source))
    total = len(rec["t"])
    lo, hi = 0, total - 1
    if args.frames:
        a, b = (int(x) for x in args.frames.split(":"))
        lo, hi = max(lo, a), min(hi, b)
    frames = [args.still] if args.still is not None else list(range(lo, hi + 1, max(args.step, 1)))
    kin = robot_kinematics(cfg)
    fps = float(rec["fps"]) / max(args.step, 1) if args.still is None else float(rec["fps"])
    if args.no_render:
        write_stage(cfg, rec, kin, frames, out / "stage.usdc", fps=fps)
        return 0
    from litchisim.render.ovrtx.stage import environment_options, render_usd
    from litchisim.render.video import _ffmpeg_executable

    environment = environment_options(cfg)
    if environment.get("environment") == TEX.parent / "workshop.usda":
        environment["environment"] = workshop.shop_layer(
            out, environment["environment"], _tex("plywood"), _cylinder, fps)
    height = 2 * round(args.width * 9 / 32)
    if args.chunk_frames < 1:
        raise ValueError("--chunk-frames must be positive")
    n = len(frames)
    rgb = out / "render_main/rgb"
    rgb.mkdir(parents=True)
    maps = workshop.finish_maps(out, TEX / "coated_pine")
    for start in range(0, n, args.chunk_frames):
        selected = frames[start:start + args.chunk_frames]
        chunk = out / f"chunk_{start:04d}"
        chunk.mkdir()
        # Preroll with actual preceding states after each worker restart.
        warm = frames[max(0, start - 2):start]
        count = _write_stage(cfg, rec, kin, warm + selected, chunk / "stage.usdc", fps=fps, maps=maps)
        print(f"stage: frames {start} through {start + len(selected) - 1}", flush=True)
        render_usd(chunk / "stage.usdc", chunk / "render", start=0, end=count - 1, fps=fps,
                       resolution=(args.width, height), samples=samples, denoise=True, camera_name="MainCamera",
                       device=args.device, python=args.python, ffmpeg=args.ffmpeg,
                       write_png=True, path_tracing_caches=False, **environment)
        pngs = sorted((chunk / "render/rgb").glob("*.png"))
        if len(pngs) != count:
            raise RuntimeError(f"{chunk} produced {len(pngs)} of {count} frames")
        for k, source_png in enumerate(pngs[len(warm):]):
            shutil.copy2(source_png, rgb / f"{start + k:06d}.png")
    if args.still is not None:
        pngs = sorted((out / "render_main" / "rgb").glob("*.png"))
        shutil.copy2(pngs[-1], out / "still.png")
        return 0
    ffmpeg = str(args.ffmpeg) if args.ffmpeg else _ffmpeg_executable(None)
    # Encode from lossless frames: the shared worker's preview MP4 is CRF 18.
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps),
                    "-i", str(out / "render_main/rgb/%06d.png"), "-frames:v", str(n),
                    "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(out / MEDIA)], check=True)
    print(out / MEDIA, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
