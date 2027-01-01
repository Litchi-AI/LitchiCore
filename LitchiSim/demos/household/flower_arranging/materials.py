"""Procedural colour and microrelief in local surface coordinates."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Sdf, UsdGeom, UsdShade, Vt

from demos.household.courier_bag.export_replay import _points
from demos.household.watercolor.appearance import linear
from demos.industrial.insole_trimming.replay import CARBON, CERAMIC, RUBBER, STEEL
from litchisim.render.ovrtx.usd import set_mdl_surface

from .skin import unit


def uv(mesh, values):
    layout = UsdGeom.Tokens.faceVarying if values.ndim == 3 else UsdGeom.Tokens.vertex
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, layout)
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(values.reshape(-1, 2), "f")))


def patch(sc, grid, st, color, kind, parent="/World", normals=None):
    """A smooth quad grid with its own texture coordinates. The first and last columns may meet."""
    rows, cols = grid.shape[:2]
    i = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).ravel()
    tri = np.vstack([np.c_[i, i + 1, i + cols], np.c_[i + 1, i + cols + 1, i + cols]])
    mesh = sc.geo(None, tri, color, kind, parent)
    if normals is None:
        along, across = np.gradient(grid, axis=(0, 1))
        normals = np.cross(across, along)
        if np.allclose(grid[:, 0], grid[:, -1]):
            normals[:, [0, -1]] = normals[:, [0]] + normals[:, [-1]]
        normals = unit(normals)
    _points(mesh, grid.reshape(-1, 3), normals.reshape(-1, 3))
    uv(mesh, np.asarray(st).reshape(-1, 2))
    return mesh


def _noise(rng, size, rows, cols):
    """Smooth noise that repeats at every edge of the image."""
    sample = np.pad(rng.standard_normal((rows, cols), dtype=np.float32), 3, mode="wrap")
    return np.asarray(Image.fromarray(sample).resize(
        size, Image.Resampling.BICUBIC, box=(3, 3, cols + 3, rows + 3)))


def _folder(sc):
    return Path(sc.s.GetRootLayer().realPath).parent


def _maps(folder, stem, rgb, height, rough):
    def write(channel, pixels):
        name = Path(f"{stem}_{channel}.png")
        Image.fromarray(np.clip(pixels[::-1], 0, 255).astype("uint8")).save(
            folder / name, compress_level=2
        )
        return name

    dy, dx = np.gradient(height)
    normal = np.stack((-dx, -dy, np.ones_like(dx)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return dict(
        diffuse_reflection_color_image=write("color", rgb),
        geometry_normal_image=write("normal", 127.5 + 127.5 * normal),
        specular_reflection_roughness_image=write("roughness", 255 * rough),
    )


def _surface(material, **parameters):
    set_mdl_surface(material, material.GetPath().AppendChild("Finish"),
                    "OmniSurface.mdl", "OmniSurface", parameters)


def _oak(folder):
    """Eleven edge-glued boards across the 1.38 m bench, with the grain along X."""
    rng = np.random.default_rng(812)
    w, h = 4096, 3366
    stains = Image.new("L", (w, h))
    pen = ImageDraw.Draw(stains)
    for _ in range(800):
        x, y = rng.uniform([0, 0], [w, h])
        dx, dy = rng.normal(0, [65, 27])
        pen.line((x, y, x + dx, y + dy), int(rng.integers(30, 135)), 1)
    marks = np.asarray(stains, dtype=np.float32) / 255
    # Faded outlines left by the wet foot of a vessel. Centres in table UV, radii in texels.
    row, col = np.ogrid[:h, :w]
    for x, y, r in [(0.35, 0.34, 113), (0.372, 0.352, 116), (0.67, 0.46, 87)]:
        dx, dy = (col - x * w).astype("f"), (row - y * h).astype("f")
        turn = np.arctan2(dy, dx) + 9 * x
        fade = np.clip(0.45 + 0.4 * np.sin(turn) + 0.25 * np.sin(3 * turn + 1), 0, 1)
        gap = np.hypot(dx, dy) - r - 2 * np.sin(5 * turn)
        marks += 0.22 * fade * (np.exp(-(gap / 7)**2) + 0.25 * (gap < 0))
    rgb = np.empty((h, w, 3), np.uint8)
    height = np.empty((h, w), np.float32)
    rough = np.empty_like(height)
    for start in range(0, h, 306):
        band = slice(start, start + 306)
        def noise(rows, cols):
            return _noise(rng, (w, 306), rows, cols)

        y, x = np.mgrid[:306, :w].astype(np.float32)
        # Unequal annual rings and small elongated pores follow each sawn face.
        v = y + 5 * noise(4, 8) + 1.6 * noise(9, 25)
        centre = rng.uniform(-115, 400)
        distance = np.hypot(v - centre, 73 + 17 * noise(1, 5))
        rings = np.sin(distance * rng.uniform(0.38, 0.58) + 0.47 * noise(14, 8))
        latewood = np.maximum(0, rings)**3
        fibre = noise(180, 49)
        pore = np.maximum(0, noise(274, 350) - 0.86)
        wear = marks[band] * np.maximum(0, 1 + 0.52 * noise(60, 500))
        glue = np.exp(-(y / 1.95)**2)
        tone = (6 * noise(5, 7) + 4.1 * fibre - 9.5 * latewood - 18 * pore
                - 24 * glue - 45 * wear + 3.2 * noise(306, w) + rng.normal(0, 5))
        rgb[band] = np.clip([174, 139, 103] + tone[..., None], 0, 255)
        rough[band] = 0.44 + 0.045 * noise(8, 13) + 0.06 * pore - 0.16 * wear
        height[band] = 0.044 * fibre - 0.12 * pore - 0.05 * latewood - 0.3 * wear - 0.2 * glue
    return _maps(folder, "oak", rgb, height, rough)


def worktop(sc, color):
    """Replace the shared preview tile on the bench, including its vertical faces."""
    mat = sc.coat(color, "rubber")
    mesh = next(UsdGeom.Mesh(p) for p in sc.s.Traverse()
                if p.IsA(UsdGeom.Mesh) and p.HasAttribute("primvars:st"))
    v = np.asarray(mesh.GetPointsAttr().Get())
    tri = v[np.asarray(mesh.GetFaceVertexIndicesAttr().Get())].reshape(-1, 3, 3)
    st = tri[:, :, :2].copy()
    sides = np.ptp(tri, axis=1)
    front = sides[:, 1] == 0
    ends = sides[:, 0] == 0
    st[front, :, 1] = tri[front, :, 2]
    st[ends, :, 0] = tri[ends, :, 2]
    uv(mesh, st / [1.68, 1.38] + 0.5)
    _surface(mat, diffuse_reflection_weight=0.94, specular_reflection_weight=0.70,
             **_oak(_folder(sc)))


def _tissue(folder, rng, shade, leaf):
    # Longitudinal coordinate from root to free edge, lateral from -1 to 1.
    size = (512, 768)
    t, u = np.mgrid[0:1:768j, -1:1:512j].astype("f")
    cells = _noise(rng, size, 450, 324)
    cloud = _noise(rng, size, 15, 15)
    base = np.array(list(bytes.fromhex(shade)), dtype="f")
    if leaf:
        # Align the venation with the skinned midrib and six lateral pairs.
        d = t - 0.21 * abs(u)
        lines = sum(np.exp(-((d - s) / 0.003)**2)
                    for s in (0.13, 0.25, 0.37, 0.49, 0.61, 0.72))
        lines += 1.65 * np.exp(-(u / 0.022)**2)
        lines += 0.27 * np.maximum(0, np.sin(180 * d + 60 * abs(u) + 0.57 * cloud))**9
        rgb = base * (0.98 + 0.076 * cloud[..., None])
        rgb += (lines * 19 + cells * 4 + 3 * cloud)[..., None]
        rgb += np.exp(-((1 - abs(u)) * 18)**2)[..., None] * [56, -6, -4]
        height = 0.39 * lines + 0.044 * cells + 0.135 * cloud
        rough = 0.40 + 0.035 * cells + 0.04 * lines
    else:
        # Fine ribs fan out towards the rolled margin. Relief is in texels.
        phase = u * (1.0 + 0.09 * t) + 0.034 * np.sin(5 * u + t * 2)
        radial = np.sin(phase * 94 + 0.55 * cloud)
        ribs = np.maximum(0, radial)**7
        striae = _noise(rng, size, 9, 198)
        rim = np.exp(-((t - 1) * 36)**2)
        # A deeper throat over the pale, slightly green heel.
        deep = np.clip(1 - t - 0.12 * abs(u)**3 - 0.04 * cloud, 0, 1)[..., None]
        heel = 0.75 * np.exp(-((t + 0.02 * cloud) / 0.2)**2)[..., None]
        rgb = base * (1 - deep * [0.02, 0.24, 0.27])
        rgb += (np.array([240, 226, 172]) - rgb) * heel
        rgb += (5 * cloud + 4 * striae - 4 * ribs + 4 * cells)[..., None]
        rgb += rim[..., None] * [5, 20, 15]
        height = 0.20 * radial + 0.10 * striae + 0.047 * cells
        rough = 0.49 + 0.04 * cloud + 0.06 * cells
    return _maps(folder, "tissue_" + shade, rgb, height, rough)


def _stalk(folder, rng):
    """Bark of a cut stem. S runs once around it, T from the cut end to the bloom."""
    w, h = size = (512, 4096)
    t, a = np.mgrid[0:1:4096j, 0:1:512j].astype("f")
    spots = Image.new("L", size)
    pen = ImageDraw.Draw(spots)
    for x, y in rng.uniform([0, 0], size, (430, 2)):
        rx, ry = rng.uniform([1.2, 3], [3.4, 11])
        pen.ellipse((x - rx, y - ry, x + rx, y + ry), int(rng.integers(70, 210)))
    spots = np.asarray(spots, dtype="f") / 255
    fibre = _noise(rng, size, 34, 170)
    cloud = _noise(rng, size, 26, 4)
    grit = _noise(rng, size, 1900, 256)
    # Sun-side anthocyanin and the paler scars around the leaf insertions.
    flush = np.clip(0.3 * np.cos(2 * np.pi * (a - 0.2)) + 0.26 * cloud + 0.35 * t - 0.12, 0, 0.62)
    node = sum(np.exp(-((t - (k + 0.5 + 0.03 * np.cos(2 * np.pi * (a - side))) / 10.22) / 0.0024)**2)
               * np.clip(np.cos(2 * np.pi * (a - side)), 0, 1)**0.6
               for k, side in [(1, 0.7), (3, 0.25), (6, 0.34), (7, 0.5), (8, 0.19)])
    dry = np.exp(-t / 0.006)
    rgb = np.array([88, 118, 58]) + (7 * fibre + 9 * cloud + 4 * grit)[..., None]
    rgb = rgb + flush[..., None] * [34, -24, -8]
    rgb = rgb + (spots + 0.5 * node)[..., None] * [42, 28, 20]
    rgb += dry[..., None] * [30, -12, -14]
    height = 0.33 * fibre + 0.10 * grit + 0.9 * spots + 1.1 * node
    rough = 0.41 + 0.035 * cloud + 0.03 * grit + 0.14 * spots
    return _maps(folder, "stalk", rgb, height, rough)


def botanic(sc, hues, foliage, stalk):
    """Thin-wall diffuse transmission for folded petals and waxy leaves, and fibrous stems."""
    folder = _folder(sc)
    rng = np.random.default_rng(3086)
    for palette in [*hues, foliage]:
        leaf = palette is foliage
        for shade in palette:
            color = np.array(linear(shade))
            _surface(
                sc.coat(linear(shade), ""), thin_walled=True,
                enable_diffuse_transmission=True, subsurface_weight=0.30 if leaf else 0.46,
                subsurface_transmission_color=color * [1.5, 1.7, 0.6] if leaf else color**0.8,
                subsurface_scattering_color=color, diffuse_reflection_weight=0.94,
                specular_reflection_weight=0.64 if leaf else 0.30,
                **_tissue(folder, rng, shade, leaf),
            )
    _surface(sc.coat(stalk, "bark"), diffuse_reflection_weight=0.95,
             specular_reflection_weight=0.62, **_stalk(folder, rng))


def stock(sc, shade, kind, streaks, *, tone=6.0, rough=0.6, relief=0.1, **look):
    """A 1K finish for the room. ``streaks`` counts its marks along T and S."""
    size = (1024, 1024)
    rng = np.random.default_rng(list(kind.encode()))
    marks, cloud = _noise(rng, size, *streaks), _noise(rng, size, 6, 6)
    grit = _noise(rng, size, 460, 460)
    base = np.array(list(bytes.fromhex(shade)), dtype="f")
    rgb = base + (tone * (0.6 * marks + 0.75 * cloud + 0.3 * grit))[..., None]
    _surface(sc.coat(linear(shade), kind), diffuse_reflection_weight=0.94, **look,
             **_maps(_folder(sc), f"{kind}_{shade}", rgb, relief * (marks + 0.5 * grit),
                     rough + 0.05 * cloud + 0.035 * marks))
    return linear(shade), kind


def project(mesh, tile, shift=(0, 0), grain=0):
    """Face-corner coordinates in metres from the dominant plane, S along the ``grain`` axis."""
    v = np.asarray(mesh.GetPointsAttr().Get())
    tri = v[np.asarray(mesh.GetFaceVertexIndicesAttr().Get())].reshape(-1, 3, 3)
    facing = abs(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])).argmax(1)
    st = np.empty((len(tri), 3, 2), "f")
    for axis in range(3):
        rest = [i for i in range(3) if i != axis]
        rest.sort(key=lambda i: i != grain)
        st[facing == axis] = tri[facing == axis][..., rest]
    uv(mesh, st / tile + np.asarray(shift, "f"))


def shells(sc):
    """Moulding texture, handling marks and hairline scratches fixed to the robot links."""
    sc.flush()
    size = (2048, 2048)
    rng = np.random.default_rng(97)
    lines = Image.new("L", size)
    pen = ImageDraw.Draw(lines)
    for x, y in rng.uniform(0, 2048, (260, 2)):
        dx, dy = rng.normal(0, 46, 2)
        pen.line((x, y, x + dx, y + dy), int(rng.integers(40, 170)), 1)
    lines = np.asarray(lines, dtype="f") / 255
    cloud, touch = _noise(rng, size, 9, 9), _noise(rng, size, 34, 34)
    peel, grit = _noise(rng, size, 270, 270), _noise(rng, size, 1024, 1024)
    smudge = np.maximum(0, touch - 0.75) * np.maximum(0, cloud + 0.3)
    for color, name, rough, grain, look in [
        (CERAMIC, "shell", 0.36, 0.045, dict(specular_reflection_weight=0.75, coat_weight=0.22,
                                             coat_roughness=0.13)),
        (CARBON, "joint", 0.40, 0.08, dict(specular_reflection_weight=0.8)),
        (RUBBER, "pad", 0.62, 0.30, dict(specular_reflection_weight=0.55)),
        (STEEL, "steel", 0.30, 0.03, dict(metalness=0.92)),
    ]:
        base = 255 * np.where(np.array(color) > 0.0031308,
                              1.055 * np.array(color)**(1 / 2.4) - 0.055, 12.92 * np.array(color))
        rgb = base + (1.1 * cloud + 0.7 * grit - 4 * smudge - 7 * lines)[..., None]
        maps = _maps(_folder(sc), name, rgb, grain * (peel + 0.8 * grit) - 0.3 * lines,
                     rough + 0.03 * cloud + 0.17 * smudge + 0.12 * lines)
        _surface(sc.coat(color, ""), diffuse_reflection_weight=0.93, **look, **maps)
        target = sc.coat(color, "").GetPath()
        for prim in sc.s.Traverse():
            if prim.IsA(UsdGeom.Mesh) and UsdShade.MaterialBindingAPI(
                    prim).GetDirectBinding().GetMaterialPath() == target:
                project(UsdGeom.Mesh(prim), 0.22)
