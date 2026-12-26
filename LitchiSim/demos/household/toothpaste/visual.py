"""Replay solved motions, tube strain and the moving MPM isosurface."""

from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from demos.household.bead_sweeping.visual import render
from demos.household.courier_bag.export_replay import _points, _vertex_normals
from demos.industrial.insole_trimming.replay import Replay, paired

from .objects import accessories, finish, squeeze_tube, toothbrush
from .scene import M, make

GEL = (0.065, 0.508, 0.48)


def islands(p, gap):
    """Split distant drops before allocating a dense display grid."""
    if not len(p):
        return
    for k in np.argsort(-np.ptp(p, axis=0)):
        if np.ptp(p[:, k]) < gap:
            continue
        idx = np.argsort(p[:, k])
        cuts = np.flatnonzero(np.diff(p[idx, k]) > gap)
        if cuts.size:
            for part in np.split(p[idx], cuts + 1):
                yield from islands(part, gap)
            return
    yield p


def surface(points, dv):
    """Trilinear mass splats and a density contour in world space."""
    from itertools import product

    from scipy.ndimage import gaussian_filter
    from scipy.sparse import coo_matrix
    from skimage.measure import marching_cubes

    v, f = [], []
    sp = dv ** (1.0 / 3.0)
    sigma = sp * 0.92
    h = 0.00027
    n = 0
    for p in islands(points, 7 * sigma):
        if len(p) < 3:
            continue
        origin = np.floor((p.min(axis=0) - 4 * sigma) / h) * h
        x = (p - origin) / h
        grid = np.zeros(
            np.ceil(x.max(axis=0) + 4 * sigma / h + 1).astype(int), dtype=np.float32
        )
        i = x.astype(int)
        u = x - i
        for b in product([0, 1], repeat=3):
            w = np.where(b, u, 1.0 - u).prod(axis=1)
            np.add.at(grid, tuple((i + b).T), w)
        density = gaussian_filter(grid, sigma / h, mode="constant") * (dv / h**3)
        if density.max() <= 0.34:
            continue
        pts, tri, _, _ = marching_cubes(density, 0.34, spacing=(h, h, h))
        pts += origin
        tri = tri[:, ::-1]
        # Three Taubin cycles smooth the isosurface without editing the samples.
        rows, cols = tri.ravel(), tri[:, [1, 2, 0]].ravel()
        w = 1.0 / np.maximum(1, np.bincount(rows, minlength=len(pts)))
        avg = coo_matrix((w[rows], (rows, cols)), shape=(len(pts), len(pts))).tocsr()
        for coeff in (0.51, -0.53) * 3:
            pts += coeff * (avg @ pts - pts)
        v.append(pts)
        f.append(tri + n)
        n += len(pts)
    if not v:
        return np.empty((0, 3)), np.empty((0, 3), dtype="i")
    return np.concatenate(v), np.concatenate(f).astype("i")


def gel(sc, points, dv):
    from concurrent.futures import ThreadPoolExecutor

    from pxr import Vt

    mesh = sc.geo(None, np.empty((0, 3), "i"), GEL, "gel", "/World")
    mesh.CreateDoubleSidedAttr(False)

    def build(p):
        v, f = surface(p, dv)
        return v, f, _vertex_normals(v, f)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (v, f, norm) in enumerate(pool.map(build, points)):
            mesh.GetFaceVertexCountsAttr().Set(
                Vt.IntArray.FromNumpy(np.full(len(f), 3, "i")), i
            )
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(f.ravel()), i)
            if len(v):
                _points(mesh, v, norm, i)
            else:
                mesh.GetPointsAttr().Set(Vt.Vec3fArray(), i)


def cameras(sc, t, control):
    # Contact camera remains between the wrists. Two inserts show discharge
    # and the result. The other camera stays fixed for the entire take.
    key = np.array(
        [
            [0, -6, -8, 38, 24, -217, 184],
            [1.16, -6, -8, 38, 24, -217, 184],
            [1.95, -8, -6, 107, 10, -207, 112],
            [2.6, -19, 6, 134, 9, -190, 78],
            [3.3, -22, 7, 114, 6, -166, 62],
            [5.85, -22, 7, 114, 6, -166, 62],
            [6.42, -16, 0, 128, 9, -166, 58],
            [6.85, -1, -5, 105, 11, -189, 91],
            [7.57, 1, -10, 66, 24, -229, 161],
            [8.65, 1, -10, 66, 24, -229, 161],
        ]
    )
    pos = PchipInterpolator(key[:, 0], key[:, 1:])(t)
    eye = pos[:, :3] + pos[:, 3:]
    focus = pos[:, :3].copy()
    near = (t >= 3.38) & (t < 6.1)
    focus[near] = [-24, 10, 94.7]
    eye[near] = focus[near] + [46, -76, 17]
    end = t >= 7.96
    focus[end] = [31, -57, 117]
    eye[end] = focus[end] + [-20, -80, 60]
    if control in ("tilt", "shake"):
        proof = t >= 7.08
        focus[proof] = [31, -63, 63]
        eye[proof] = focus[proof] + [-22, -213, 104]
        end = t < 0
    sc.camera(eye * M, focus * M, 58)
    lens = sc.s.GetPrimAtPath("/World/ReleaseCamera").GetAttribute("focalLength")
    for i in range(len(t)):
        lens.Set(
            float(
                12
                / np.tan(
                    np.deg2rad(
                        13
                        if near[i] or end[i]
                        else (
                            19 if control in ("tilt", "shake") and t[i] >= 7.08 else 29
                        )
                    )
                )
            ),
            i,
        )
    sc.camera([0.022, -0.066, 0.1117], [-0.024, 0.01, 0.0947], 26, name="Nozzle")
    sc.camera([0.009, -0.276, 0.169], [0.031, -0.063, 0.063], 38, name="Drop")
    sc.camera([-1, 1.35, 1.28], [0.18, -0.1, 0.27], 32, name="Wide")


def highlights(sc):
    """Raking light on the threads and the gel under the wrist shadow."""
    from pxr import Gf, UsdGeom, UsdLux

    light = UsdLux.RectLight.Define(sc.s, "/World/Strip")
    light.CreateWidthAttr(0.26)
    light.CreateHeightAttr(0.059)
    light.CreateIntensityAttr(2720.0)
    pose = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(0.208, -0.325, 0.417), Gf.Vec3d(-0.024, 0.01, 0.096), Gf.Vec3d(0, 0, 1)
    )
    UsdGeom.Xformable(light).AddTransformOp().Set(pose.GetInverse())


def stage(folder, indices=None):
    folder = Path(folder)
    with np.load(folder / "record.npz", allow_pickle=False) as a:
        model = make(1 / int(a["hz"]), float(a["shift_m"]))
        if indices is None:
            indices = np.arange(0, len(a["qpos"]), 2)
        poses = a["qpos"][indices]
        control = str(a["control"])
        start = int(a["material_start"])
        young = float(a["young_pa"])
        tufts = np.zeros((len(poses), *a["tufts"].shape[1:]))
        valid = np.asarray(indices) >= start
        tufts[valid] = a["tufts"][np.asarray(indices)[valid] - start]
        p = a["particles"]
        count = a["count"]
        dv = float(a["particle_volume"])
        points = []
        # Before discharge only the primed channel is present. Transport
        # this internal fill up to the first native MPM sample.
        q = a["qpos"]
        seed = (
            Rotation.from_quat(q[start, 61:65], scalar_first=True)
            .inv()
            .apply(p[0, : count[0]] - q[start, 58:61])
        )
        for k in indices:
            j = k - start
            points.append(
                p[j, : count[j]]
                if j >= 0
                else Rotation.from_quat(q[k, 61:65], scalar_first=True).apply(seed)
                + q[k, 58:61]
            )
    path = folder / "paste.usdc"
    sc = Replay(path, model, poses, 50, worktop=(0.49, 0.465, 0.408))
    sc.robots()
    highlights(sc)
    accessories(sc)
    toothbrush(sc, tufts, young)
    squeeze_tube(sc)
    finish(sc, GEL, "gel", 0.18)
    gel(sc, points, dv)
    cameras(sc, np.asarray(indices) * 0.01, control)
    sc.save()
    return path, len(poses)


def movie(folder, view, python):
    path, count = stage(folder)
    if view == "paired":
        contact = render(path, folder / "contact", count, 50, python=python)
        wide = render(
            path, folder / "wide", count, 50, view="Wide", python=python, samples=7
        )
        return paired(wide, contact, folder / "film")
    name = {"contact": "ReleaseCamera", "nozzle": "Nozzle", "wide": "Wide"}[view]
    return render(path, folder / "film", count, 50, view=name, python=python)
