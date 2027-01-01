"""The E222 packing table seen from overhead. Static props stay outside the grasp area."""

import numpy as np
from PIL import Image

from ..pattern import pattern
from ..visual import BLACK, PLUM, STEEL
from .motion import BASE


def fabric(texture, registered=False):
    """Use unbent cutting coordinates for the print and cuff stitching."""
    _, _, _, flat = pattern(long_sleeve=True, flat_uv=True)
    x = np.linspace(-0.255, 0.255, 1224, dtype="f")[None, :]
    y = np.linspace(0.63, -0.63, 3024, dtype="f")[:, None]
    distance = abs(y)
    sleeves = distance > 0.175
    axis = np.where(sleeves, distance * 1.06, x)
    if registered:
        # Bias-cut pinstripes follow the rest panel, including the folded hem.
        bias = (0.204 - 0.38 * x) * y
        cross = x - bias + 0.00062 * np.sin(58 * y + 12 * x)
        axis = np.where(sleeves, axis, cross * (0.0085 / 0.00872))
    phase = (axis + 0.00019 * np.sin((x + y) * 85)) % 0.0085
    dark = np.array([91, 37, 79], dtype="f")
    pink = np.array([239, 190, 221], dtype="f")
    blend = np.clip((np.abs(phase - 0.00425) - 0.00222) * 2400 + 0.5, 0, 1)
    if registered:
        dark = np.array([101, 72, 100], dtype="f")
        pink = np.array([205, 169, 200], dtype="f")
    rgb = dark + (pink - dark) * blend[..., None]
    collar = (x > 0.241) & (distance <= 0.088)
    edge = (x < -0.236) | (distance > 0.602) | collar
    rgb[edge] *= 0.85
    stitch = ((abs(x + 0.237) < 0.00055) | (abs(x + 0.240) < 0.00055)) & (
        y % 0.003 < 0.002
    )
    stitch |= ((abs(distance - 0.604) < 0.0006) | (abs(distance - 0.607) < 0.0006)) & (
        x % 0.003 < 0.002
    )
    stitch |= collar & (abs(x - 0.243) < 0.0006)
    rgb[stitch] = pink * 0.87
    rib = 1.0 + 0.051 * np.cos(axis * 4200) + 0.028 * np.sin((x - y) * 5400)
    rib += np.random.default_rng(222).normal(0.0, 0.038, axis.shape)
    Image.fromarray(np.clip(rgb * rib[..., None], 0, 255).astype("uint8")).save(texture)
    return flat / [0.51, 1.26] + 0.5


def folded(scene, center, angle, color=PLUM):
    """Folded stock with rounded shoulders and a narrow crew-neck binding."""
    _folded(scene, center, angle, color, plain=False)


def _folded(scene, center, angle, color, *, plain):
    cs, sn = np.cos(angle), np.sin(angle)
    axes = np.array([[cs, sn, 0], [-sn, cs, 0], [0, 0, 1]])

    def grid(x, y, z, side=1, tint=color, uv=None):
        n, m = x.shape
        ids = np.arange(n * m).reshape(n, m)[:-1, :-1].ravel()
        f = np.vstack(
            [np.c_[ids, ids + 1, ids + m + 1], np.c_[ids, ids + m + 1, ids + m]]
        )
        vertices = np.c_[x.ravel(), y.ravel(), z.ravel()] @ axes + center
        scene.mesh(
            vertices,
            f[:, ::side],
            tint,
            "jersey" if uv is not None else "fabric",
            uv=uv,
            smooth=True,
        )

    u = np.linspace(-1, 1, 42)
    a, b = np.meshgrid(u, u)
    x = a * 0.097 * (1.0 - 0.034 * b**14)
    y = b * 0.125 * (1.0 - 0.029 * a**14)
    z = (0.006 + 0.0009 * np.cos(9 * b + 4 * a)) * np.sqrt((1 - a**16) * (1 - b**16))
    if color == PLUM:
        uv = np.c_[y.ravel() / 0.51, x.ravel() / 1.26] + 0.5
        angle, radius = np.meshgrid(
            np.linspace(0, np.pi, 100), np.linspace(0.066, 0.074, 6)
        )
        h = 0.008 + 0.001 * np.sin((radius - 0.066) / 0.008 * np.pi)
        grid(
            radius * np.cos(angle),
            radius * np.sin(angle) - 0.116,
            h,
            -1,
            (0.20, 0.25, 0.268) if plain else (0.081, 0.017, 0.055),
        )
        if plain:
            uv = None
            color = (0.22, 0.29, 0.31)
    else:
        uv = None
    for sign in (1, -1):
        grid(x, y, sign * z, sign, tint=color, uv=uv)


def laminate(scene):
    """Low-contrast speckle and striations in the mint laminate."""
    from pxr import Sdf, UsdShade

    rng = np.random.default_rng(18)
    h, w = 1856, 2048
    grain = rng.normal(0, 0.053, (h, w)) + rng.normal(0, 0.029, (1, w))
    surface = scene.texture.with_name("ego_laminate.png")
    rgb = (1 + grain[..., None]) * [170, 189, 173]
    Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")).save(surface)
    # Separate palette entry, with the ordinary USD UV texture reader.
    color = (0.4, 0.55, 0.42)
    vertices = np.array(
        [[-0.95, -0.76, 0], [0.71, -0.76, 0], [0.71, 0.76, 0], [-0.95, 0.76, 0]]
    )
    scene.mesh(
        vertices,
        [[0, 1, 2], [2, 3, 0]],
        color,
        "jersey",
        uv=[[0, 0], [1, 0], [1, 1], [0, 1]],
    )
    mat = scene.material(color, "jersey")
    knit = UsdShade.Shader.Get(scene.s, mat.GetPath().AppendChild("knit"))
    knit.GetInput("file").Set(Sdf.AssetPath("./" + surface.name))
    shader = UsdShade.Shader.Get(scene.s, mat.GetPath().AppendChild("surface"))
    shader.GetInput("roughness").Set(0.44)


def workroom(scene):
    """A flush white packaging station, kraft box, mint laminate and folded stock."""
    _workroom(scene, laundry=False)


def _workroom(scene, *, laundry):
    # Match the physical worktop plane and the real Panda mount points.
    scene.box((-0.12, 0, -0.027), (1.66, 1.52, 0.038), (0.74, 0.78, 0.77))
    if laundry:
        from . import textiles

        textiles.worktop(scene)
    else:
        laminate(scene)
    scene.box((0, 0, -0.79), (8, 8, 0.04), (0.16, 0.15, 0.145))
    for x, y, _ in BASE:
        scene.box((x, y, 0.001), (0.194, 0.194, 0.002), STEEL, "metal")
        for a in (-0.081, 0.081):
            for b in (-0.081, 0.081):
                scene.cylinder(
                    (x + a, y + b, 0.003), 0.006, 0.004, BLACK, "metal", sections=6
                )

    white = (0.71, 0.70, 0.63) if laundry else (0.88, 0.86, 0.85)
    rule = (0.12, 0.26, 0.24) if laundry else (0.77, 0.61, 0.68)
    stock = (
        [PLUM, (0.47, 0.40, 0.29), (0.61, 0.57, 0.52)]
        if laundry else [PLUM, (0.56, 0.52, 0.28), (0.61, 0.41, 0.48)]
    )

    def paper(center, size, color, name):
        if laundry:
            textiles.packaging(scene, center, size, color, name)
        else:
            scene.box(center, size, color)

    # Thin envelopes printed on the receiving surface, below the VBD contact skin.
    paper((-0.447, 0, 0.000025), (0.396, 0.498, 0.00005),
          (0.38, 0.535, 0.49) if laundry else white, "envelope")
    for i in (-1, 1):
        scene.box(
            (-0.447, 0.238 * i, 0.000065), (0.39, 0.004, 0.00003), rule
        )
    for i in range(9):
        scene.box(
            (-0.842 + 0.001 * np.sin(i), 0.037, 0.002 + 0.004 * i),
            (0.192, 0.418, 0.004),
            white,
        )
    for i in range(2):
        _folded(scene, (0.473 - 0.002 * i, 0.107 + 0.002 * i, 0.007 + 0.013 * i),
                0.19, PLUM, plain=laundry)
    for i in range(11):
        _folded(
            scene,
            (-0.605 + 0.008 * np.sin(i), 0.519, 0.007 + 0.013 * i),
            0.21 + 0.085 * np.cos(i),
            stock[i // 4], plain=laundry,
        )

    scene.box((-0.436, -0.471, 0.042), (0.262, 0.194, 0.084), (0.283, 0.197, 0.14))
    paper((-0.436, -0.471, 0.087), (0.268, 0.2, 0.006), (0.40, 0.296, 0.213), "kraft")
    scene.box((-0.436, -0.501, 0.0904), (0.269, 0.004, 0.0008), white)
