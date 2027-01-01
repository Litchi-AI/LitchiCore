"""Replay the two real arms, hand shears and split foam in OVRTX."""

import json
from pathlib import Path

import numpy as np
from pxr import UsdGeom
from scipy.spatial import ConvexHull

from litchisim.render.ovrtx.workshop import tube

from .geometry import build
from .replay import CARBON, STEEL, Replay, paired, render, shape, surface
from .station import CENTER, END, RADIUS

FELT = (0.677, 0.351, 0.131)
FOAM = (0.155, 0.131, 0.098)
PRINT = (0.205, 0.078, 0.022)
CHALK = (0.078, 0.032, 0.011)


def foam(scene, v, parent, decorate=True):
    hull = ConvexHull(v)
    n = hull.equations[:, :3]
    top = n[:, 2] > 0.8
    scene.mesh(v, hull.simplices[~top], FOAM, "foam", parent)
    scene.mesh(v, hull.simplices[top], FELT, "knit", parent)
    if not decorate:
        return
    # Print the perforation pattern and size arcs directly in material coordinates.
    eq = hull.equations[top]

    def project(xy):
        z = np.min((-xy @ eq[:, :2].T - eq[:, 3]) / eq[:, 2], axis=-1)
        return np.c_[xy, z + 0.00004]

    x0, x1 = v[:, 0].min(), v[:, 0].max()
    shape2 = ConvexHull(v[:, :2]).equations
    x, y = np.mgrid[-0.105:0.1551:0.007, -0.045:0.050:0.007]
    xy = np.c_[x.ravel(), y.ravel()]
    inside = (xy @ shape2[:, :2].T + shape2[:, 2] < -0.002).all(1)
    xy = xy[inside]
    if len(xy):
        a = np.arange(10) * np.pi / 5
        ring = xy[:, None, :] + 0.00056 * np.stack((np.cos(a), np.sin(a)), axis=1)
        f = np.array([[0, i, i + 1] for i in range(1, 9)])
        idx = np.arange(len(xy))[:, None, None] * 10 + f
        scene.mesh(
            project(ring.reshape(-1, 2)), idx.reshape(-1, 3), PRINT, "rubber", parent
        )
    if x0 <= CENTER[0] and x1 > CENTER[0] + 0.03:
        a = np.deg2rad(np.linspace(-77, 77, 190))
        for r in (RADIUS - 0.012, RADIUS - 0.006, RADIUS):
            xy = CENTER[:2] + r * np.c_[np.cos(a), np.sin(a)]
            curve = project(xy)
            valid = np.flatnonzero(
                (xy @ shape2[:, :2].T + shape2[:, 2] < -0.00065).all(1)
            )
            # Keep ink in the blank frame. Never bridge a missing segment.
            for ids in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1):
                if len(ids) > 2:
                    scene.mesh(
                        *tube(curve[ids], 0.00046 if r == RADIUS else 0.00023),
                        (0.014, 0.039, 0.044) if r == RADIUS else CHALK,
                        "",
                        parent,
                    )


def rounded_grip(size, bevel):
    """Round each edge around the flat section of the shear handle."""
    half = np.array(size) * 0.5
    edges = [np.linspace(r - bevel, r, 4) for r in half]
    axes = [np.r_[-edge[::-1], edge] for edge in edges]
    sides = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        a, t = np.meshgrid(axes[j], axes[k])
        idx = np.arange(a.size).reshape(a.shape)[:-1, :-1].ravel()[:, None]
        m = a.shape[1]
        idx = (idx + [0, 1, m + 1, 0, m + 1, m]).ravel()
        for sign in (-1, 1):
            v = np.empty((len(idx), 3))
            v[:, i], v[:, j], v[:, k] = (
                sign * half[i],
                sign * a.ravel()[idx],
                t.ravel()[idx],
            )
            q = v.clip(bevel - half, half - bevel)
            delta = v - q
            sides.append(
                q + bevel * (delta / np.linalg.norm(delta, axis=-1, keepdims=True))
            )
    return np.vstack(sides)


def handle(scene, m, gid, parent):
    g = m.geom(gid)
    # Radiused overmould. The dimensions follow the collision box and the
    # central contact flats retain its full width.
    for size, offset, radius, color in (
        (2 * g.size, [0, 0, 0], 0.0039, (0.451, 0.052, 0.018)),
        ([0.0107, 0.061, 0.02205], [0, -0.003, 0], 0.003, (0.012, 0.014, 0.019)),
    ):
        v = rounded_grip(size, radius)
        scene.mesh(
            v + g.pos + offset,
            np.arange(len(v)).reshape(-1, 3),
            color,
            "rubber",
            parent,
        )
    for side in (-1, 1):
        for y in np.linspace(-0.025, 0.019, 10):
            line = g.pos + [[-0.002, y, side * 0.011], [0.002, y + 0.002, side * 0.011]]
            scene.mesh(
                *tube(line, 0.00024), (0.04, 0.05, 0.055), "rubber", parent, smooth=True
            )


def tools(scene):
    m = scene.m
    for label in ("snips", "lever"):
        body = m.body(label).id
        parent = scene.anchor(body)
        for i in np.flatnonzero(m.geom_bodyid == body):
            name = m.geom(i).name
            if name.startswith("grip_"):
                handle(scene, m, i, parent)
            elif name.startswith("blade_"):
                scene.mesh(*surface(m, i), (0.66, 0.70, 0.74), "steel", parent)
            else:
                shape(scene.mesh, m, i, parent, STEEL)
    scene.parent = scene.anchor(m.body("snips").id)
    for s in (-1, 1):
        scene.disk([0, 0, s * 0.0045], 0.005, 0.0015, CARBON)
        scene.disk([0, 0, s * 0.0055], 0.0033, 0.001, STEEL, n=6)
        scene.disk([0, 0, s * 0.0061], 0.0016, 0.0003, CARBON, n=6)
    t = np.linspace(0, 6 * np.pi, 120)
    scene.wire(
        np.c_[
            0.0067 * np.cos(t), 0.0067 * np.sin(t), np.linspace(-0.002, 0.002, len(t))
        ],
        0.00057,
        STEEL,
    )


def stage(path, m, qpos, times, breaks, stock, *, fps=25):
    scene = Replay(path, m, qpos, fps, worktop=(0.356, 0.191, 0.089))
    # The blue cutting surface and its seam are flush with the worktop.
    scene.box(
        [-0.025, 0.027, -0.0004], [0.48, 0.346, 0.001], (0.037, 0.165, 0.187), "mat"
    )
    for y in (-0.139, 0.193):
        scene.box(
            [-0.025, y, 0.00011],
            [0.47, 0.0008, 0.00006],
            (0.28, 0.379, 0.393),
            "rubber",
        )
    for x in (-0.259, 0.209):
        scene.box(
            [x, 0.027, 0.00011],
            [0.0008, 0.332, 0.00006],
            (0.28, 0.379, 0.393),
            "rubber",
        )
    for j in range(91):
        h = 0.008 if j % 10 == 0 else 0.005 if j % 2 == 0 else 0.003
        scene.box(
            [-0.25 + 0.005 * j, 0.190 - h / 2, 0.00011],
            [0.00038, h, 0.00006],
            (0.45, 0.56, 0.51),
            "rubber",
        )
    scene.robots()
    tools(scene)
    body = scene.anchor(m.body("insole").id)
    for j in range(4):
        foam(scene, surface(m, m.geom(f"foam_{j}").id)[0], body)

    def segment(label, parent, xyz, start, end=None):
        node = UsdGeom.Xform.Define(scene.s, parent + "/" + label)
        visible = node.CreateVisibilityAttr()
        visible.Set("invisible" if start else "inherited", 0)
        if start:
            visible.Set("inherited", start)
        if end is not None:
            visible.Set("invisible", end)
        foam(scene, xyz, str(node.GetPath()), not label.startswith("Chip"))

    # The fracture planes are solved once. Each time sample shows exactly
    # one retained shape and every freely moving piece released up to then.
    frames = np.searchsorted(times, breaks).tolist()
    for i, xyz in enumerate(stock):
        segment(
            f"Toe{i}",
            body,
            xyz,
            frames[i - 1] if i else 0,
            frames[i] if i < len(frames) else None,
        )
    for i, j in enumerate(frames):
        # Vertices lost from the stock plus the fresh section give the original
        # chip points. Undo body centring for texturing only.
        parent = scene.anchor(m.body(f"offcut_{i}").id)
        points, counts = np.unique(np.vstack(stock[i : i + 2]), axis=0, return_counts=True)
        scene.uv_origins[f"{parent}/Chip{i}"] = points[counts == 1].mean(axis=0)
        segment(
            f"Chip{i}",
            parent,
            surface(m, m.geom(f"foam_{5 + i}").id)[0],
            j,
        )
    scene.camera([-1.06, 1.60, 1.12], [0.13, -0.14, 0.265], 30, name="Overview")
    scene.camera(
        [-0.03231, -0.29270, 0.50694],
        [-0.01433, 0.01418, 0.10],
        50.71,
        aspect=16 / 9,
        up=(0.22738, 0.77266, 0.59271),
        name="Ego",
    )
    # Hold each lens still while the blank turns through the shear plane.
    shots = np.searchsorted([2.55, 5.69, END + 1.20], times)
    focus = np.array([
        [0, -0.012, 0.126],
        [0.011, 0.031, 0.219],
        [0.026, 0.066, 0.278],
        [0.008, 0.005, 0.107],
    ])[shots]
    offset = np.array([
        [0.119, 0.628, 0.375],
        [-0.201, 0.289, 0.433],
        [-0.054, 0.112, 0.172],
        [-0.156, 0.378, 0.515],
    ])[shots]
    scene.camera(focus + offset, focus, 31, aspect=16 / 9)
    scene.save()


def write_stage(folder):
    folder = Path(folder)
    return _export(folder, folder / "scene.usdc", slice(None, None, 2), 25)


def _export(folder, out, indices, fps):
    """Select recorded poses before authoring, so USD never blends free bodies."""
    with np.load(folder / "record.npz") as data:
        times = data["times"][indices]
        states = data["qpos"][indices].copy()
        cfg = json.loads((folder / "simulation.json").read_text(encoding="utf8"))
        breaks = data["events"][:, 0]
        stock = [data["initial"]] + [data[f"stock_{i}"] for i in range(len(breaks))]
        parts = [stock[-1]] + [data[f"chip_{i}"] for i in range(len(breaks))]
        m = build(cfg["dt"], cfg["shift_m"], parts if len(breaks) else None)
        for i, when in enumerate(breaks):
            # An unborn fragment has no pose in the pre-fracture model.
            addr = m.joint(f"discard_{i}").qposadr[0]
            states[times < when, addr + 3] = 1.0
    stage(out, m, states, times, breaks, stock, fps=fps)
    return out, len(states), fps


def movie(folder, python=None, view="paired"):
    folder = Path(folder)
    usd, count, fps = write_stage(folder)

    def shoot(key, directory):
        camera = {"contact": "ReleaseCamera", "wide": "Overview", "ego": "Ego"}[key]
        size = (1280, 720) if key == "ego" else (1152, 720)
        return render(
            usd,
            folder / directory,
            count,
            fps,
            view=camera,
            python=python,
            resolution=size,
        )

    if view == "paired":
        return paired(
            shoot("wide", "wide"), shoot("contact", "contact"), folder / "film"
        )
    return shoot(view, "film")
