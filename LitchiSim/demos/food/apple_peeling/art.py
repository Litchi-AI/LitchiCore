"""Build each frame from the recorded poses and material state."""

from math import pi

import bpy
import numpy as np

from demos._bimanual import studio
from demos._bimanual import visual as vv
from demos._bimanual.studio import frame, pose_robot, setup_robot, view
from demos._bimanual.visual import box, cyl, mesh, quads, sm, tube

from . import kitchen, surfaces

# Stem direction in the chart of the blade path.
POLE = np.array([np.cos(-0.63) * np.cos(0.48), np.sin(-0.63) * np.cos(0.48), np.sin(0.48)])


def setup(d):
    global red, pulp, stem, handle, chrome, ferrule, grip
    setup_robot(d)
    # The shared bench and studio lights give way to the fruit counter.
    for ob in list(bpy.data.objects):
        if ob.type == "LIGHT" or ob.data.materials[0].name == "counter":
            bpy.data.objects.remove(ob, do_unlink=True)
    finish_robot()
    basis = d["skinbasis"]
    axis = POLE @ basis
    east = np.cross(axis, basis[2])
    east /= np.linalg.norm(east)
    north = np.cross(axis, east)
    red = surfaces.apple_skin(axis, east, north)
    pulp = surfaces.apple_flesh()
    stem = surfaces.bark()
    handle = surfaces.plastic("handle", "25483f", "345a4f", 0.5, 0.05)
    chrome = surfaces.steel("blade steel", 0.32, "dcdedf", (0.14, 30, 0.14), 0.6)
    ferrule = surfaces.steel("ferrule", 0.27, along=(0.2, 14, 14))
    grip = surfaces.silicone("grip", "17191b", "202326")
    kitchen.build(red, pulp, np.stack([east, north, axis]))

    scene = vv.sc
    scene.cycles.max_bounces = 8
    scene.cycles.use_light_tree = True
    scene.view_settings.exposure = 0.2
    if not (vv.wide_view or vv.detail_view):
        scene.render.resolution_y = 2 * round(scene.render.resolution_x * 9 / 32)


def finish_robot():
    """Resurface the shared robot meshes in place and keep their machined edges crisp."""
    for ob, _ in studio.hands:
        ob.data.set_sharp_from_angle(angle=0.6)
    of = bpy.data.materials
    surfaces.plastic("", "101214", "191c1f", 0.44, 0.02, material=of["graphite"], Metallic=0.0)
    surfaces.plastic("", "1b1e22", "262a2f", 0.4, 0.015, material=of["base"], Metallic=0.2)
    shell = of["ceramic shell"]
    surfaces.plastic("", "cfd0cc", "dcdcd7", 0.36, 0.01, 0.12, material=shell, Metallic=0.0)
    surfaces.silicone("", "3b3f42", "505457", of["pad"])
    surfaces.steel("", 0.33, "c4c6c7", (30, 0.5, 0.5), 0.35, of["aluminium"])


def skin(v, rest, faces, mat0=None):
    if v.ndim == 4:
        raw = v.reshape(-1, 3)
        coords, ind, inv = np.unique(
            np.round(raw, 5), axis=0, return_index=True, return_inverse=True
        )
        if len(coords) < 2:
            return
        ff = inv.reshape(-1)[faces]
        keep = (ff[:, 0] != ff[:, 1]) & (ff[:, 0] != ff[:, 3])
        if not keep.any():
            return
        faces = ff[keep]
        v = rest = raw[ind]
    ob = mesh(v.reshape(-1, 3), faces, red)
    a = ob.data.attributes.new(name="rest", type="FLOAT_VECTOR", domain="POINT")
    a.data.foreach_set("vector", np.array(rest, np.float32).ravel())
    ob.data.materials.append(pulp)
    cap = ob.modifiers.new("edge", "SOLIDIFY")
    cap.thickness = 1.47
    cap.material_offset_rim = 1
    cap.material_offset = 1
    return ob


def draw(d, i, t):
    pose_robot(d, i)
    f = d["cut"][i]
    ph = d["phi"]
    lat = d["latitude"]
    B = d["skinbasis"]

    def surf(a, b, R):
        a, b = np.broadcast_arrays(a, b)
        uvw = np.stack(
            (np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)), axis=-1
        )
        # Fruit stem depression and calyx, kept clear of the blade track.
        co = uvw @ POLE
        return (uvw @ B) * (
            R
            - 5.8 * np.exp(-109.0 * np.maximum(0.0, 1 - co))
            - 3.0 * np.exp(-149.0 * np.maximum(0.0, 1 + co))
        )[..., None]

    with frame(d, i, "apple") as fruit:
        tip = surf(-0.63, 0.48, 42.85)
        stalk = tube(
            [
                tip * 0.99,
                tip * 1.12,
                tip * 1.26 + [0.9, 0, 0],
                tip * 1.35 + [2.0, -0.4, 0],
            ],
            1.72,
            stem,
        )
        stalk.data.splines[0].points.foreach_set("radius", (1.0, 0.8, 0.86, 1.2))
        N = 168
        J = 81
        aa = np.linspace(0.0, 2 * pi, 126)[:, None]
        bb = np.linspace(-pi / 2.0, pi / 2.0, 85)[None, :]
        v = surf(aa, bb, 41.38).reshape(-1, 3)
        flesh = mesh(v, np.asarray(quads(len(aa), 85, False))[:, ::-1], pulp)
        kitchen.tag(flesh, "rest", v)
        mid = np.interp(aa, np.r_[ph, 2 * pi], np.r_[lat, lat[0]])
        kitchen.tag(flesh, "track", along(aa, bb - mid))
        # A chart centred on the measured trace, joined to the uncut hemisphere.
        a = np.r_[ph, np.linspace(ph[-1], 2 * pi, N - len(ph) + 2)[1:-1]]
        mid = np.interp(a, np.r_[ph, 2 * pi], np.r_[lat, lat[0]])
        bb = np.column_stack(
            [
                np.linspace(-pi / 2.0, mid - 0.166, 37).T[:, :-1],
                mid[:, None] + np.linspace(-0.166, 0.166, 9),
                np.linspace(mid + 0.166, pi / 2.0, 37).T[:, 1:],
            ]
        )
        grid = np.asarray(quads(N + 1, J, False)).reshape(N, J - 1, 4)
        grid[-1, :, 2:] -= N * J
        keep = np.ones((N, J - 1), bool)
        keep[: max(0, f - 1), 36:44] = False
        v = surf(a[:, None], bb, 42.85)
        rind = skin(v, v, grid[keep][:, ::-1])
        kitchen.tag(rind, "track", along(a[:, None], bb - mid[:, None]))
    if f > 1:
        stop = min(f + 1, len(ph))
        q = d["skin"][i, :stop] * 1000
        w = d["director"][i, :stop]
        h = np.gradient(q, axis=0)
        face = np.cross(h, w)
        face /= np.maximum(1e-8, np.linalg.norm(face, axis=1, keepdims=True))
        u = np.linspace(-0.166, 0.166, 9)[None, :] * 42.1
        rest = surf(ph[:stop, None], lat[:stop, None] + u / 42.1, 42.85)
        v = (
            q[:, None]
            + w[:, None] * u[:, :, None]
            + face[:, None] * (0.75 - u[:, :, None] ** 2 / 85.0)
        )
        if f < stop:
            v[-1] = rest[-1] @ fruit.M.T + fruit.p
        v[:, :, 2] = np.maximum(0.16, v[:, :, 2])
        peel = skin(v, rest, np.asarray(quads(stop, 9, False))[:, ::-1])
        kitchen.tag(peel, "track", along(ph[:stop, None], u / 42.1))
    with frame(d, i, "peeler"):
        cyl((11, 0, 13), (65, 0, 13), 2, ferrule, 40, 0.35)
        cyl((47, 0, 13), (66, 0, 13), 5.6, ferrule, 46, 0.73)
        for sg in [-1, 1]:
            cyl((11, 0, 13), (0.6, sg * 9, 1.2), 0.95, chrome)
            cyl((0, sg * 7.9, 0), (0, sg * 9.6, 0), 1.6, ferrule)
        box((88, 0, 13), (46, 18, 26), handle, 4.1, (0.15, 0, 0))
        box((69, 0, 13), (3, 18.1, 26.1), ferrule, 1.2, (0.15, 0, 0))
        for k in range(4):
            box((94 + k * 2.5, 0, 13), (1, 18.13, 26.13), grip, 0.45, (0.15, 0, 0))
    with frame(d, i, "blade"):
        v = [
            (x, y, z)
            for y in [-8.05, 8.05]
            for x, z in [(0, -0.34), (-2, 0.43), (-11, 4.24), (-11, 3.45)]
        ]
        mesh(
            v,
            [
                (0, 1, 2, 3),
                (4, 7, 6, 5),
                (0, 4, 5, 1),
                (1, 5, 6, 2),
                (2, 6, 7, 3),
                (3, 7, 4, 0),
            ],
            chrome,
            False,
            0.11,
        )
        cyl((0, -8.8, 0), (0, 8.8, 0), 0.34, chrome)
    if vv.wide_view or vv.detail_view:
        view((18, -6, 224), (270, -502, 420), 168)
    else:
        film(d, i, t)


def along(phase, latitude):
    """Millimetres along and across the blade path."""
    s, u = np.broadcast_arrays(phase * 42.1, latitude * 42.1)
    return np.stack([s, u, 0 * s], -1).reshape(-1, 3)


def film(d, i, t):
    """One continuous 50 mm take: settle on the cut, follow the blade, show the strip."""
    near, orbit, back = sm(0.1, 1.35, t), sm(0.9, 3.7, t), sm(4.0, 5.0, t)
    target = np.array([10 + 8 * orbit + 8 * back, -6, 196 + 20 * near - 92 * back])
    turn = np.radians(24 + 34 * orbit - 12 * back)
    rise = np.radians(22 + 20 * near - 18 * back)
    distance = 560 - 215 * near + 365 * back
    toward = np.array(
        [np.sin(turn) * np.cos(rise), np.cos(turn) * np.cos(rise), np.sin(rise)]
    )
    lens = vv.camera(target + distance * toward, target, 0.72 * distance, False).data
    blade = d["pos"][i, d["names"].tolist().index("blade")] * 1000
    focus = vv.mix(blade, target + 34 * toward, back)
    lens.dof.use_dof = True
    lens.dof.focus_distance = distance + (target - focus) @ toward
    # Cycles reads the lens in metres while this scene is in millimetres.
    lens.dof.aperture_fstop = 0.011
    lens.dof.aperture_blades = 9
