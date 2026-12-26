"""Sealed, dual-skin packaging meshes and printed label artwork."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .routing import barcode_bars


@dataclass(frozen=True)
class PouchSpec:
    name: str
    subtitle: str
    style: str
    length: float
    width: float
    half_depth: float
    base: str
    accent: str
    ink: str
    roughness: float


PACKAGES = {
    "coffee": PouchSpec("NORTHLINE", "HOUSE BLEND", "gusset", .132, .093, .021,
                        "#103f47", "#3e9d95", "#f2e9cf", .37),
    "snack": PouchSpec("ORCHARD", "APPLE CRISPS", "pillow", .126, .081, .015,
                       "#a64722", "#e29a36", "#fff1d4", .29),
    "refill": PouchSpec("FORM", "DAILY REFILL", "sachet", .118, .079, .011,
                        "#e5ded0", "#7052a2", "#2c223e", .32),
    "mailer": PouchSpec("PARCEL", "PADDED MAILER", "envelope", .149, .097, .016,
                        "#bea272", "#164a60", "#1c3340", .55),
    "poly_small": PouchSpec("EXPRESS", "COMPACT MAILER", "poly", .127, .086, .013,
                            "#d6dfe3", "#8298a4", "#26353e", .27),
    "poly_large": PouchSpec("EXPRESS", "POLY MAILER", "poly", .147, .096, .016,
                            "#a7cbd0", "#375b68", "#20343b", .30),
}


def _ramp(value, start, end):
    u = np.clip((value - start) / (end - start), 0., 1.)
    return u * u * (3. - 2. * u)


@dataclass(frozen=True)
class Envelope:
    points: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    ties: np.ndarray
    pinch: np.ndarray
    scan_faces: np.ndarray

    def label_poses(self, points):
        triangles = points[self.scan_faces]
        normals = np.cross(triangles[:, :, 1] - triangles[:, :, 0],
                           triangles[:, :, 2] - triangles[:, :, 0]).sum(axis=1)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
        return triangles.mean(axis=(1, 2)), normals

    def label_pose(self, points):
        centers, normals = self.label_poses(points)
        return centers[0], normals[0]


def make_envelope(spec: PouchSpec) -> Envelope:
    """Join two bulged skins along common heat-seal vertices."""
    nx, ny = 18, 12
    points, uv, ties = [], [], []
    top = np.empty((nx + 1, ny + 1), dtype=np.int32)
    bottom = np.empty_like(top)
    for i in range(nx + 1):
        u = i / nx
        taper = {
            "gusset": .91 + .09 * u,
            "pillow": .87 + .13 * np.sin(np.pi * u),
            "sachet": .90 + .10 * np.sin(np.pi * u / 1.3),
            "envelope": .98 + .02 * np.sin(np.pi * u),
            "poly": .96 + .04 * np.sin(np.pi * u),
        }[spec.style]
        for j in range(ny + 1):
            v = j / ny
            x, y = u * spec.length, (v - .5) * spec.width * taper
            seam = np.clip(min(u / .14, (1 - u) / .075, v / .10, (1 - v) / .10), 0, 1)
            bay = (np.sin(np.pi * np.clip((u - .1) / .9, 0, 1)) * np.sin(np.pi * v)) ** .72
            if spec.style == "gusset":
                bay *= .65 + .53 * u
            ripple = 1 + .065 * np.sin(31 * u + 24 * v) * np.sin(11 * u - 17 * v)
            depth = seam * (.0017 + spec.half_depth * bay * ripple)
            crease = 0.
            if spec.style == "poly":
                # The sleeve lies close to a folded garment, with slack film
                # beyond the fill footprint on all four sides.
                span = _ramp(u, .17, .32) * (1. - _ramp(u, .77, .96))
                fill = span * (1. - _ramp(abs(v - .5), .27, .46))
                slack = 1. - .87 * fill
                depth = seam * (.001 + spec.half_depth * fill * ripple)
                crease = .0016 * seam * slack * np.sin(45. * u + 23. * v) * np.cos(14. * v - 10. * u)
            top[i, j] = len(points)
            points.append((x, y, depth + crease))
            uv.append((u, v))
            if i in (0, nx) or j in (0, ny):
                bottom[i, j] = top[i, j]
            else:
                bottom[i, j] = len(points)
                points.append((x, y, -depth + crease))
                uv.append((u, v))
                ties.append((top[i, j], bottom[i, j]))
    faces = []
    scan_faces = [[], []]
    for i in range(nx):
        for j in range(ny):
            if (i == 0 and j == ny - 1) or (i == nx - 1 and j == 0):
                corners = ((i + 1, j), (i + 1, j + 1), (i, j + 1), (i, j))
            else:
                corners = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            for selection in ((0, 1, 2), (0, 2, 3)):
                upper = [top[corners[k]] for k in selection]
                lower = [bottom[corners[k]] for k in reversed(selection)]
                faces.extend((upper, lower))
                if 9 <= i <= 11 and 5 <= j <= 6:
                    scan_faces[0].append(upper)
                    scan_faces[1].append(lower)
    # A short patch of the empty lip leaves the two skins free to sag and fold.
    pinch = np.unique(np.r_[top[:2, 4:9].ravel(), bottom[:2, 4:9].ravel()])
    return Envelope(np.array(points), np.int32(faces), np.float32(uv), np.int32(ties),
                    pinch, np.int32(scan_faces))


def _font(size, bold=False):
    suffix = "-Bold" if bold else ""
    try:
        return ImageFont.truetype(f"DejaVuSans{suffix}.ttf", size)
    except OSError:
        return ImageFont.load_default()


def print_label(spec: PouchSpec, barcode: str, path: Path):
    """Print one SKU and its EAN-13 label in material coordinates."""
    if spec.style == "poly":
        print_shipping_label(spec, barcode, path, transparent_film=True)
        return
    size = 768
    im = Image.new("RGB", (size, size), spec.base)
    draw = ImageDraw.Draw(im)
    draw.rectangle((size * .12, 0, size * .27, size), fill=spec.accent)
    draw.rectangle((size * .86, 0, size, size), fill=spec.accent)
    for x in (range(7, 75, 6), range(size - 70, size - 5, 6)):
        for line in x:
            draw.line((line, 0, line, size), fill=spec.accent if line < 75 else spec.base, width=2)
    for margin in (16, size - 16):
        draw.line((0, margin, size, margin), fill=spec.ink, width=2)
    draw.text((size * .51, size * .22), spec.name, anchor="mm",
              font=_font(58, True), fill=spec.ink)
    draw.text((size * .51, size * .33), spec.subtitle, anchor="mm",
              font=_font(23, True), fill=spec.ink)
    for i, ratio in enumerate((.23, .31, .39, .62, .70, .78)):
        x = size * ratio
        draw.ellipse((x - 6, size * .71, x + 6, size * .71 + 12), fill=spec.ink)
        draw.line((x, size * .75, x + 15, size * .75), fill=spec.ink, width=2 + i % 2)
    x, y, module = int(size * .43), int(size * .49), 2
    draw.rectangle((x, y - 10, x + 113 * module, y + 102), fill="#fffaf1")
    for start, count in barcode_bars(barcode):
        draw.rectangle((x + start * module, y, x + (start + count) * module - 1, y + 69),
                       fill="#181d1e")
    draw.text((x + 113 * module / 2, y + 87), barcode, anchor="mm", font=_font(17), fill="#181d1e")
    im.save(path)


def shipping_label_image(spec, barcode: str, *, carton=False, transparent_film=False):
    size = 768
    im = Image.new("RGB", (size, size), spec.base)
    draw = ImageDraw.Draw(im)
    if carton:
        # Packing tape runs over the middle of the folded top seam.
        draw.rectangle((0, 312, 767, 456), fill=spec.accent)
        draw.line((0, 315, 767, 315), fill="#d7af77", width=4)
        draw.line((0, 453, 767, 453), fill="#99714a", width=4)
        draw.line((0, 385, 767, 385), fill="#946b45", width=2)
        draw.text((68, 655), "HANDLE WITH CARE", font=_font(24, True), fill=spec.ink)
        for x in (80, 114):
            draw.line((x, 632, x, 580), fill=spec.ink, width=5)
            draw.polygon(((x - 10, 592), (x, 575), (x + 10, 592)), fill=spec.ink)
    else:
        draw.rectangle((0, 0, 82, 767), fill=spec.accent)
        draw.line((69, 0, 69, 767), fill=spec.ink, width=3)
        for x in (8, 14, 20, 29, 39, 51):
            draw.line((x, 0, x, 767), fill=spec.base, width=2)
        draw.text((205, 142), "EXPRESS", font=_font(55, True), fill=spec.ink)
        draw.text((211, 203), "PE 04   /   COURIER MAILER", font=_font(19), fill=spec.ink)
    draw.rounded_rectangle((310, 273, 615, 513), radius=5, fill="#f2f2e9", outline="#c6c7bf", width=2)
    draw.rectangle((327, 289, 599, 324), fill="#273946")
    draw.text((337, 293), "PARCEL SERVICE", font=_font(20, True), fill="#f2f2e9")
    draw.text((328, 339), "SHIPMENT  /  STANDARD", font=_font(18, True), fill="#273946")
    x, y, module = 331, 366, 2
    for start, count in barcode_bars(barcode):
        draw.rectangle((x + start * module, y, x + (start + count) * module - 1, y + 67),
                       fill="#12191c")
    draw.text((x + 113 * module / 2, 452), barcode, anchor="mm", font=_font(18), fill="#252d32")
    draw.line((328, 472, 600, 472), fill="#889294", width=1)
    draw.text((328, 480), "SORT CENTER   /   PARCEL", font=_font(15, True), fill="#273946")
    if transparent_film:
        opacity = Image.new("L", im.size, 86)
        mask = ImageDraw.Draw(opacity)
        mask.rectangle((0, 0, 81, 767), fill=185)
        mask.rounded_rectangle((310, 273, 615, 513), radius=5, fill=255)
        im.putalpha(opacity)
    return im


def print_shipping_label(spec, barcode: str, path: Path, *, carton=False, transparent_film=False):
    shipping_label_image(spec, barcode, carton=carton, transparent_film=transparent_film).save(path)


def carton_end_image(spec):
    im = Image.new("RGB", (384, 192), spec.base)
    draw = ImageDraw.Draw(im)
    draw.rectangle((158, 0, 226, 167), fill=spec.accent)
    draw.line((159, 0, 159, 166), fill="#d7af77", width=2)
    draw.line((226, 0, 226, 167), fill="#99714a", width=2)
    draw.line((0, 14, 383, 14), fill="#9a704d", width=3)
    return im


def print_carton_ends(spec, path: Path):
    carton_end_image(spec).save(path)
