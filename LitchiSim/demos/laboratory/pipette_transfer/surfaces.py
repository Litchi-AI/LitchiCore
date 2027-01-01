"""Object-space, metric surface maps for the pipette bench."""

import numpy as np
from PIL import Image, ImageDraw
from pxr import Sdf, UsdGeom, Vt


def project(mesh, v, faces, pitch, finish):
    """Box projection in local coordinates, split at projection changes."""
    api = UsdGeom.PrimvarsAPI(mesh)
    if finish in ('Mat', 'Ink'):
        if finish == 'Mat':
            uv = (v[:, :2] - [.2475, -.237]) / [.365, .234]
        else:
            uv = strip_uv(v)
        st = api.CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
        return
    points = v[faces]
    n = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    axis = np.argmax(abs(n), axis=1)
    indices = np.array([[1, 2], [0, 2], [0, 1]])[axis]
    uv = np.take_along_axis(points, indices[:, None, :], axis=2) / pitch
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        'st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), np.float32)))


def coatings(folder):
    """Small changes of gloss and relief. Keep height detail out of the silhouette."""
    rng = np.random.default_rng(737)
    n = 1024

    def grain(w, h):
        a = rng.standard_normal((h, w), dtype=np.float32)
        return np.array(Image.fromarray(a).resize((n, n), Image.Resampling.BICUBIC))

    def maps(name, rough, height):
        gloss = folder / (name + '_rough.png')
        bump = folder / (name + '_normal.png')
        dy, dx = np.gradient(height)
        normal = np.stack((-dx, dy, np.ones_like(dx)), axis=2)
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        Image.fromarray(np.uint8(255 * np.clip(rough, .05, .95))).save(gloss)
        Image.fromarray(np.uint8(127.5 + 127.5 * normal)).save(bump, compress_level=2)
        return dict(specular_reflection_roughness_image=gloss,
                    geometry_normal_image=bump)

    # Faint wipe marks interrupt a directional brushed finish, with isolated scuffs.
    dust = grain(n, n)
    mottling = .015 * grain(12, 14) + .009 * grain(62, 60)
    brush = grain(8, n)
    scuff = Image.new('L', (n, n))
    draw = ImageDraw.Draw(scuff)
    for _ in range(135):
        x, y = rng.integers(0, n, size=2)
        draw.line((x, y, x + rng.integers(8, 109), y + rng.integers(-21, 24)),
                  fill=int(rng.integers(4, 34)))
    wear = np.float32(scuff) / 255.
    y, x = np.ogrid[:n, :n]
    u, w = (x - 417) / 105, (y - 533) / 148
    ridge = np.sqrt((u + .21 * np.sin(2.7 * w)) ** 2 + w**2)
    print_mask = np.maximum(0., 1. - ridge) * (.5 + .5 * np.sin(132 * ridge))
    soft = grain(445, 445) * .55 + dust * .45
    # Moulded grip ribs on the spring pads, 1.25 mm pitch in tool-local z.
    ribs = np.cos(36 * (2 * np.pi / n) * y)
    return {
        'grip': maps('grip', .485 + .036 * soft + .045 * ribs, .092 * soft + .56 * ribs),
        'satin': maps('satin', .295 + mottling + .026 * dust + .037 * brush
                      + wear + .13 * print_mask, .043 * brush + .01 * dust + wear),
        'lacquer': maps('lacquer', .30 + mottling + .019 * dust + wear * .4,
                        .012 * soft),
        'rubber': maps('rubber', .51 + mottling + .045 * soft, .116 * soft),
        'resin': maps('resin', .365 + mottling + .018 * dust + wear, .035 * soft + wear),
    }


def mat_print(folder):
    """Bench mat, 365 by 234 mm. Face markings and dried rings stay on the mat."""
    w, h = 4096, 2626
    tile = Image.new('RGB', (w, h), (58, 95, 102))
    ink = ImageDraw.Draw(tile, 'RGBA')
    scale = w / 365
    for i in range(-17, 18):
        x = round(w / 2 + i * 10 * scale)
        ink.line((x, 166, x, h - 256), (189, 218, 211, 57 if i % 5 == 0 else 28), 2)
    for j in range(-9, 11):
        y = round(h / 2 - j * 10 * scale)
        ink.line((110, y, w - 110, y), (189, 218, 211, 57 if j % 5 == 0 else 28), 2)
    for side in [107, w - 107]:
        ink.line((side, 140, side, h - 140), (191, 213, 208, 178), 6)
    rng = np.random.default_rng(38)
    for cx, cy, r in [(655, 790, 346), (3280, 1962, 304), (1730, 1281, 488)]:
        for _ in range(72):
            start = rng.integers(0, 360)
            radius = r + rng.integers(-9, 10)
            ink.arc((cx - radius, cy - radius, cx + radius, cy + radius),
                    int(start), int(start + rng.integers(7, 90)), (198, 210, 194, 5), 3)
    for _ in range(900):
        x, y = rng.integers([0, 0], [w, h])
        ink.line((x, y, x + rng.integers(1, 55), y + rng.integers(-26, 26)),
                 (181, 188, 178, 17), 1)
    path = folder / 'station.png'
    tile.save(path)
    return path


def label_print(folder):
    """Small paper-and-ink atlas for the existing shelf label strips."""
    img = Image.new('RGB', (1024, 1024), (48, 59, 66))
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(14)
    for row in range(8):
        y = row * 100 + 100
        draw.rectangle((0, y - 50, 1024, y + 49), fill=(214, 217, 205))
        x = 25
        while x < 940:
            if row % 3 == 0:
                width = int(rng.integers(4, 18))
                draw.rectangle((x, y - 34, x + width, y + 31), fill=(41, 49, 53))
                x += width + int(rng.integers(6, 21))
            else:
                width = int(rng.integers(35, 140))
                for xx in range(x, x + width, 14):
                    draw.rectangle((xx, y - rng.integers(2, 26), xx + 8, y + 17),
                                   fill=(58, 68, 69))
                x += width + 34
    path = folder / 'ink.png'
    img.save(path)
    return path


def strip_uv(points):
    """The original dark furniture group also contains the thin ink rectangles."""
    uv = np.full((len(points), 2), .015, np.float32)
    # The shelf group interleaves label strips and caps. A strip spans 12 triangles.
    boxes = np.lib.stride_tricks.sliding_window_view(points, 36, axis=0)[::3]
    spans = np.ptp(boxes, axis=2)
    strips = np.all(np.isclose(spans[:, 1:], [.0013, .002], atol=1e-6), axis=1)
    for start in 3 * np.flatnonzero(strips):
        v = points[start:start + 36]
        width, _, height = np.ptp(v, axis=0)
        row = int(1.e4 * v[0, 2]) % 8
        uv[start:start + 36, 0] = (v[:, 0] - v[:, 0].min()) / width * .98 + .01
        line = 100 * (1 + row) + 90 * (v[:, 2].mean() - v[:, 2]) / height
        uv[start:start + 36, 1] = 1. - line / 1024
    return uv


def bore_map(folder):
    # Two constant optical regions. The outer sheet models the full wall.
    path = folder / 'bore.png'
    tex = Image.new('RGBA', (32, 16), (255, 255, 255, 255))
    ImageDraw.Draw(tex).rectangle((0, 0, 15, 15), fill=(0, 0, 0, 0))
    tex.save(path)
    return path


def bore_uv(mesh, v, faces):
    """Select the interior interface from the concentric rings at each height."""
    radius = np.linalg.norm(v[:, :2], axis=1)
    inner = np.zeros(len(v), bool)
    for z in np.unique(v[:, 2]):
        ring = v[:, 2] == z
        inner[ring] = radius[ring] < radius[ring].mean()
    wall = inner[faces].all(axis=1)
    uv = np.full((len(faces), 3, 2), .5, np.float32)
    uv[:, :, 0] = np.where(wall[:, None], .25, .75)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        'st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    st.Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1, 2)))
