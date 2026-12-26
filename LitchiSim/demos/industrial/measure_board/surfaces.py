"""Cut oak, printed spring steel and pressure-dependent pencil traces."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from litchisim.render.ovrtx.workshop import verts

from .blade import centerline, response
from .finishes import coords, printed, setup
from .scene import L, M, T, W
from .simulate import FPS

BENCH = (0.252, 0.11, 0.052)
TIMBER = (0.618, 0.361, 0.183)
END = (0.516, 0.298, 0.143)
YELLOW = (0.984, 0.615, 0.008)


def end_grain():
    # Saw marks and pores run across the growth rings on the transverse cut.
    rng = np.random.default_rng(2893)
    z, y = np.mgrid[:330, :980] / 10.0
    g = rng.normal(size=y.shape)
    saw = gaussian_filter(g, (16.0, 0.6))
    arc = np.hypot((y - 62) * 0.82, z + 42)
    ring = (
        arc * 1.78
        + 0.39 * np.sin(arc * 0.42 + 0.16 * y)
        + 0.11 * np.cos(0.6 * z + 0.37 * y)
        + 0.42 * np.sin(arc * 0.73)
        + 0.21 * np.sin(y * 0.45)
        + 0.15 * np.cos(z * 0.85)
    )
    density = (0.5 + 0.5 * np.sin(ring)) ** 6
    pores = (g > 1.1) * (1.0 + 1.8 * density)
    f = 12 * g - 20 * density - 26 * pores + 24 * saw + 3 * np.sin(3.2 * y + 0.18 * z)
    rgb = [185.0, 144.0, 101.0] + f[..., None] * [0.88, 0.94, 0.86]
    return Image.fromarray(rgb.clip(0, 255).astype("uint8"))


def stage(sc):
    body = sc.anchor(sc.m.body("stock").id)
    size = np.array([L, W, T]) * 0.5
    # Round only the outer 0.55 mm. The six face planes stay at the collision bounds.
    r = 0.55
    lines = [np.r_[-s, -s + r * 0.55, -s + r, s - r, s - r * 0.55, s] for s in size]
    setup(sc, sc.coat(TIMBER, ""), maps="oak")
    for normal in range(3):
        for sign in [-1, 1]:
            i, j = (normal + 1) % 3, (normal + 2) % 3
            u, v = np.meshgrid(lines[i], lines[j], indexing="ij")
            p = np.zeros((u.size, 3))
            p[:, normal] = sign * size[normal]
            p[:, i] = u.ravel()
            p[:, j] = v.ravel()
            base = np.clip(p, r - size, size - r)
            n = p - base
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            q = base + n * r
            f = strips(*u.shape)
            if sign < 0:
                f = f[:, ::-1]
            mesh = sc.geo(q * M, f, END if normal == 0 else TIMBER, "", body)
            mesh.SetNormalsInterpolation("vertex")
            mesh.CreateNormalsAttr(verts(n))
            if normal == 0:
                uv = q[:, 1:] / [W + 0.7, T + 0.5] + 0.5
                if sign < 0:
                    printed(sc, mesh, END, uv, end_grain(), "grain.png", 0.7)
                else:
                    coords(mesh, uv)
            else:
                y = q[:, 1] if normal == 2 else sign * (W * 0.5 + T * 0.5 - q[:, 2])
                coords(mesh, np.c_[q[:, 0] / (L + 1), y / 172.0] + 0.5)


def print_face():
    # Metric graduation distances are fixed to the steel end tab.
    w, h = 4200, 210
    im = Image.new("RGB", (w, h), (255, 211, 38))
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arialbd.ttf", 70)
    except OSError:
        font = ImageFont.load_default(size=72)
    black = (32, 29, 21)
    red = (197, 33, 12)
    for mm in range(420):
        x = w - 10 * mm
        power = mm % 10 == 0
        height = 60 if power else 41 if mm % 5 == 0 else 24
        width = 4 if power else 3 if mm % 5 == 0 else 2
        for y, b in [(0, 1), (h, -1)]:
            draw.line((x, y, x, y + b * height), fill=black, width=width)
        if power and mm >= 20:
            j = mm // 10
            if j % 10 == 0:
                draw.rounded_rectangle((x - 48, 66, x + 48, 144), 5, fill=red)
            draw.text(
                (x, 104),
                str(j),
                font=font,
                fill="white" if j % 10 == 0 else black,
                anchor="mm",
                stroke_width=1,
            )
    rng = np.random.default_rng(84)
    grain = rng.normal(0, 2.3, (h, w)) + rng.normal(0, 1.35, (h, 1))
    grain[:3, :] -= 23
    grain[-3:, :] -= 23
    return Image.fromarray(
        np.clip(np.asarray(im) + grain[..., None], 0, 255).astype("uint8")
    )


def strips(n, m):
    x = np.arange((n - 1) * m)
    x = x[x % m != m - 1]
    return np.vstack((np.c_[x, x + 1, x + m + 1], np.c_[x, x + m + 1, x + m]))


def ribbon(sc, d, frames):
    table = response(float(d["rigidity"]))
    along = np.arange(421) * 0.001
    across = np.linspace(-1.0, 1.0, 9)
    x, y = np.meshgrid(along, across, indexing="ij")
    uv = np.c_[1 - x.ravel() / 0.420, 0.5 + 0.5 * y.ravel()]
    f = strips(len(along), len(across))
    mesh = sc.geo(None, f, YELLOW, "", "/World")
    printed(sc, mesh, YELLOW, uv, print_face(), "steel.png", 0.325, coat=0.24)
    for j, i in enumerate(frames):
        p = d["ribbon"][i]
        length = max(0.0001, np.linalg.norm(p[1] - p[0]))
        center = centerline(p, table, 1.0 - np.minimum(1.0, along / length))
        points = (
            center[:, None, :]
            + (across * 0.0104)[:, None] * p[2]
            + (0.00065 * across**2)[:, None] * p[3]
        )
        mesh.GetPointsAttr().Set(verts(points.reshape(-1, 3)), j)


def graphite(sc, d, frames):
    # Success and geometry share the measured, force-bearing contacts.
    marks = d["marks"]
    if len(marks) < 2:
        return
    body = sc.anchor(sc.m.body("stock").id)
    rng = np.random.default_rng(45)
    travelled = np.r_[
        0, np.cumsum(np.linalg.norm(np.diff(marks[:, 1:3], axis=0), axis=1))
    ]
    if travelled[-1] < 0.00005:
        return
    knots = np.arange(0.0, travelled[-1], 0.00013)
    samples = np.array([np.interp(knots, travelled, x) for x in marks.T]).T
    for k, (scale, col) in enumerate(
        [
            (1.19, (0.24, 0.163, 0.102)),
            (0.85, (0.088, 0.074, 0.066)),
            (0.39, (0.042, 0.04, 0.038)),
        ]
    ):
        r = 0.00042 * np.minimum(1.0, np.sqrt(samples[:, 3] / 1.3)) * scale
        r *= rng.uniform(0.72, 1.15, len(r))
        z = np.full_like(r, T * M * 0.5 + 0.000018 * (k + 1))
        pts = np.stack(
            (
                samples[:, 1, None] + np.stack((-r, r), 1),
                np.tile(samples[:, 2, None], (1, 2)),
                np.tile(z[:, None], (1, 2)),
            ),
            axis=2,
        )
        mesh = sc.geo(None, strips(len(r), 2), col, "rubber", body)
        visible = mesh.CreateVisibilityAttr()
        for j, i in enumerate(frames):
            n = np.searchsorted(samples[:, 0], i / FPS, side="right")
            if n < 2:
                visible.Set("invisible", j)
                continue
            visible.Set("inherited", j)
            mesh.GetPointsAttr().Set(
                verts(pts[np.minimum(np.arange(len(r)), n - 1)].reshape(-1, 3)), j
            )
