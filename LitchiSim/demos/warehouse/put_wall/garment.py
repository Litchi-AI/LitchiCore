"""Geometry and material of the folded textile carried inside a poly mailer."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .pouch import PouchSpec, _ramp


SECTIONS = (3, 4, 5, 6)


@dataclass(frozen=True)
class FoldedGarment:
    points: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    color: tuple[int, int, int]


def folded_garment(spec: PouchSpec) -> FoldedGarment:
    """Build a rounded textile bundle with shallow relief from folded layers."""
    nz, sides = 13, 32
    angle = 2. * np.pi * np.arange(sides) / sides
    cosine, sine = np.cos(angle), np.sin(angle)
    y = np.sign(cosine) * abs(cosine)**.43 * .298 * spec.width
    z = np.sign(sine) * abs(sine)**.50 * .52 * spec.half_depth
    points, uv = [], []
    for s in np.linspace(0., 1., nz):
        u = .31 + .45 * s
        round_ends = .65 + .35 * _ramp(s, 0., .16) * (1. - _ramp(s, .84, 1.))
        creases = 1. + .065 * np.sin(6. * angle + 24. * s) + .045 * np.cos(11. * angle - 13. * s)
        points.extend(zip(np.full(sides, spec.length * u), y * round_ends,
                          z * round_ends * creases, strict=True))
        uv.extend(zip(np.full(sides, s), np.arange(sides) / sides, strict=True))
    faces = []
    for row in range(nz - 1):
        for i in range(sides):
            a, b = row * sides + i, row * sides + (i + 1) % sides
            faces.extend(((a, b, b + sides), (a, b + sides, a + sides)))
    back = (nz - 1) * sides
    front_center, back_center = len(points), len(points) + 1
    points.extend((np.mean(points[:sides], axis=0), np.mean(points[-sides:], axis=0)))
    uv.extend(((0., .5), (1., .5)))
    faces.extend((front_center, (i + 1) % sides, i) for i in range(sides))
    faces.extend((back_center, back + i, back + (i + 1) % sides) for i in range(sides))
    color = (56, 79, 103) if spec.length < .14 else (136, 67, 56)
    return FoldedGarment(np.array(points), np.asarray(faces, np.int32), np.array(uv), color)


def print_knit(garment, path):
    size = 512
    y, x = np.mgrid[:size, :size]
    grain = np.random.default_rng(17).normal(0., 2., (size, size))
    grain += 3. * np.sin(y * np.pi / 2.) * np.cos(x * np.pi / 3.)
    color = np.asarray(garment.color)
    image = Image.fromarray(np.uint8(np.clip(color + grain[..., None], 0, 255)))
    draw = ImageDraw.Draw(image)
    seam = tuple(np.minimum(color + 30, 255))
    dark = tuple(np.maximum(color - 22, 0))
    # Visible collar on the exposed fold of a packed T-shirt.
    draw.arc((28, 297, 159, 466), 267, 93, fill=dark, width=20)
    draw.arc((31, 301, 156, 462), 268, 90, fill=seam, width=3)
    draw.line((462, 277, 462, 487), fill=dark, width=4)
    draw.line((468, 282, 468, 484), fill=seam, width=2)
    image.save(path)
