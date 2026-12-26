"""Build each frame from the recorded poses and material state."""

from math import pi

import numpy as np

from demos._bimanual import visual as vv
from demos._bimanual.studio import frame, pose_robot, setup_robot, view
from demos._bimanual.visual import (
    box,
    col,
    cyl,
    link,
    mat,
    mesh,
    metal,
    node,
    orange,
    quads,
    rubber,
    sm,
    texture,
    tube,
)


def setup(d):
    global red, pulp, stem, handle, chrome
    setup_robot(d, True)
    red = texture(
        mat("fruit", "d72c26", 0.27, 0.03, 0.25),
        "780512",
        "ff9851",
        (0.235, 0.22, 0.037),
        0.011,
        4,
        "rest",
    )
    ramp = next(k for k in red.node_tree.nodes if k.type == "VALTORGB")
    ramp.color_ramp.elements.new(0.54).color = col("df1d25")
    attr = node(red, "Attribute")
    attr.attribute_name = "rest"
    vor = node(red, "TexVoronoi")
    vor.inputs["Scale"].default_value = 0.41
    link(red, attr.outputs["Vector"], vor.inputs["Vector"])
    dots = node(red, "ValToRGB")
    dots.color_ramp.elements[0].position = 0.043
    dots.color_ramp.elements[1].position = 0.099
    link(red, vor.outputs["Distance"], dots.inputs[0])
    mx = node(red, "MixRGB")
    mx.inputs[1].default_value = col("ffcb75")
    link(red, dots.outputs[0], mx.inputs[0])
    link(red, ramp.outputs[0], mx.inputs[2])
    link(
        red,
        mx.outputs[0],
        red.node_tree.nodes.get("Principled BSDF").inputs["Base Color"],
    )
    pulp = texture(
        mat("ivory", "ffe7ae", 0.46), "eed090", "fff5c9", (59, 59, 66), 0.055
    )
    stem = mat("stem", "62401e")
    handle = mat("acetal", "176665", 0.33, 0.09)
    chrome = mat("steel", "d1d5da", 0.21, 0.78)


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
        pole = np.array(
            [np.cos(-0.63) * np.cos(0.48), np.sin(-0.63) * np.cos(0.48), np.sin(0.48)]
        )
        co = uvw @ pole
        return (uvw @ B) * (
            R
            - 5.8 * np.exp(-109.0 * np.maximum(0.0, 1 - co))
            - 3.0 * np.exp(-149.0 * np.maximum(0.0, 1 + co))
        )[..., None]

    with frame(d, i, "apple") as fruit:
        tip = surf(-0.63, 0.48, 42.85)
        tube(
            [
                tip * 0.99,
                tip * 1.12,
                tip * 1.26 + [0.9, 0, 0],
                tip * 1.35 + [2.0, -0.4, 0],
            ],
            1.72,
            stem,
        )
        N = 168
        J = 81
        aa = np.linspace(0.0, 2 * pi, 126)[:, None]
        bb = np.linspace(-pi / 2.0, pi / 2.0, 85)[None, :]
        mesh(
            surf(aa, bb, 41.38).reshape(-1, 3),
            np.asarray(quads(len(aa), 85, False))[:, ::-1],
            pulp,
        )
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
        skin(v, v, grid[keep][:, ::-1])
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
        skin(v, rest, np.asarray(quads(stop, 9, False))[:, ::-1])
    with frame(d, i, "peeler"):
        cyl((11, 0, 13), (65, 0, 13), 2, metal, 40, 0.35)
        cyl((47, 0, 13), (66, 0, 13), 5.6, chrome, 46, 0.73)
        for sg in [-1, 1]:
            cyl((11, 0, 13), (0.6, sg * 9, 1.2), 0.95, chrome)
            cyl((0, sg * 7.9, 0), (0, sg * 9.6, 0), 1.6, metal)
        box((88, 0, 13), (46, 18, 26), handle, 4.1, (0.15, 0, 0))
        box((69, 0, 13), (3, 18.1, 26.1), orange, 1.2, (0.15, 0, 0))
        for k in range(4):
            box((94 + k * 2.5, 0, 13), (1, 18.13, 26.13), rubber, 0.45, (0.15, 0, 0))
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
    zoom = sm(0.14, 1.36, t)
    h = sm(1.13, 4.6, t)
    down = sm(4.09, 5.21, t)
    if vv.detail_view:
        view((18, -6, 224), (270, -502, 420), 168)
    else:
        orbit = sm(1.04, 3.35, t)
        view(
            (18 + 7 * h, -6, 211 + 13 * zoom - 88 * down),
            (
                161 + 151 * orbit,
                399 - 194 * orbit + 162 * down,
                457 + 93 * orbit - 227 * down,
            ),
            352 - 182 * zoom + 205 * down,
        )
