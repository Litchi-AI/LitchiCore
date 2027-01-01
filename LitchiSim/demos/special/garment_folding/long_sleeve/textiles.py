"""Physical-scale yarn-dyed jersey and a sealed oak packing surface."""

import numpy as np
import trimesh as tm
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
from scipy.ndimage import gaussian_filter

from ..pattern import card, pattern


def save(path, data):
    Image.fromarray(np.clip(data, 0, 255).astype("uint8")).save(path, compress_level=2)


def jersey(path):
    """Print on flat cutting coordinates, including the unbent tapered sleeves."""
    _, _, _, flat = pattern(long_sleeve=True, flat_uv=True)
    rng = np.random.default_rng(222)
    x = np.linspace(-0.255, 0.255, 1664, dtype="f")[None, :]
    y = np.linspace(0.63, -0.63, 4096, dtype="f")[:, None]
    edge = abs(y)
    sleeve = edge > 0.175
    across = np.where(sleeve, edge, x)
    along = np.where(sleeve, x, y)
    # A wide cream stripe with a single yarn line on the burgundy ground.
    phase = (across + 0.00024 * np.sin(63 * along + 19 * across)) % 0.019
    dye = np.clip((0.0035 - abs(phase - 0.006)) * 2600 + 0.5, 0, 1)
    dye += 0.65 * np.clip((0.00048 - abs(phase - 0.012)) * 2200 + 0.5, 0, 1)
    wine = np.array([104, 33, 61], dtype="f")
    cream = np.array([240, 214, 202], dtype="f")
    rgb = wine + dye[..., None] * (cream - wine)
    collar = (edge <= 0.0875) & (x > 0.237)
    rib = (edge > 0.589) | collar
    rgb[rib] = [95, 30, 58]
    # Cuffs, armholes, binding and doubled cover stitch. No displacement.
    seam = np.minimum(abs(x + 0.234), abs(edge - 0.589))
    seam = np.minimum(seam, np.where(x > 0.087, abs(edge - 0.175), 1))
    seam = np.minimum(seam, np.where(edge < 0.0875, abs(x - 0.237), 1))
    thread = ((seam < 0.00046) | (abs(seam - 0.003) < 0.00038)) & (
        (along + 0.00028 * np.sin(850 * across)) % 0.0031 < 0.0023
    )
    rgb *= (1 - 0.21 * np.exp(-((seam / 0.0015) ** 2)))[..., None]
    rgb[thread] = [211, 161, 151]
    noise = rng.standard_normal(across.shape, dtype="f")
    loops = np.cos(4850 * along + 1.65 * np.cos(3700 * across))
    loops[rib] = np.cos(2850 * along[rib])
    slub = 0.04 * np.sin(1950 * across) + 0.025 * np.sin(2710 * across)
    # Correlated yarn thickness stays visible after minification to a few pixels.
    yarn = 0.048 * np.cos(1690 * along + 0.61 * np.sin(970 * across))
    fiber = 0.067 * noise + 0.098 * loops + slub + yarn
    save(path, rgb * (1 + fiber[..., None]))
    relief = 0.22 * loops + 0.08 * noise + 0.48 * thread + 1.4 * yarn
    dy, dx = np.gradient(relief)
    save(path.with_name("jersey_normal.png"),
         np.stack([128 - dx * 125, 128 + dy * 125, 255 - 50 * (dx**2 + dy**2)], -1))
    save(path.with_name("jersey_rough.png"), 203 - 42 * fiber - 22 * thread)
    return flat / [0.51, 1.26] + 0.5


def texture(material, name, path):
    """Bind a local map to the same st coordinates as the Studio print."""
    stage = material.GetPrim().GetStage()
    root = material.GetPath()
    sh = UsdShade.Shader.Get(stage, root.AppendChild("surface"))
    ty = Sdf.ValueTypeNames
    uv = UsdShade.Shader.Define(stage, root.AppendChild("coordinates"))
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", ty.Token).Set("st")
    uv.CreateOutput("result", ty.Float2)
    node = UsdShade.Shader.Define(stage, root.AppendChild(name))
    node.CreateIdAttr("UsdUVTexture")
    node.CreateInput("file", ty.Asset).Set(Sdf.AssetPath("./" + path.name))
    node.CreateInput("st", ty.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    space = "sRGB" if name == "diffuseColor" else "raw"
    node.CreateInput("sourceColorSpace", ty.Token).Set(space)
    if name == "normal":
        node.CreateInput("scale", ty.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        node.CreateInput("bias", ty.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
    channels = {
        "diffuseColor": ("rgb", ty.Color3f),
        "normal": ("rgb", ty.Normal3f),
        "roughness": ("r", ty.Float),
    }
    channel, kind = channels[name]
    node.CreateOutput(channel, ty.Float3 if channel == "rgb" else ty.Float)
    sh.CreateInput(name, kind).ConnectToSource(node.ConnectableAPI(), channel)


def attach(mesh, uv):
    coords = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
    )
    coords.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, "f")))


def board(folder, material, mesh):
    """Paper grain is fixed to the loose insert, even after it buckles."""
    points = card()[0][:, :2]
    attach(mesh, (points - points.min(0)) / np.ptp(points, axis=0))
    path = folder / "card.png"
    rng = np.random.default_rng(375)
    grain = rng.standard_normal((1024, 1024), dtype="f") * 6
    grain += 3 * rng.standard_normal((1, 1024), dtype="f")
    grain[:4] -= 24
    grain[-4:] -= 19
    grain[:, :4] -= 18
    grain[:, -4:] -= 21
    save(path, grain[..., None] + [246, 243, 239])
    texture(material, "diffuseColor", path)


def handled(bar):
    """Subtle mould texture, fine abrasion and handling marks in link space."""
    rng = np.random.default_rng(729)
    u, v = np.meshgrid(np.linspace(-1, 1, 1024, dtype="f"),
                       np.linspace(-1, 1, 1024, dtype="f"))
    scuff = rng.standard_normal(u.shape, dtype="f") * 3.8
    for _ in range(13):
        x, y = rng.uniform(-0.85, 0.85, 2)
        arc = np.hypot((u - x) * 1.4, v - y) + 0.004 * np.cos(v * 33)
        scuff += np.exp(-90 * arc**2) * (22 + 11 * np.sin(arc * 910))
    for _ in range(85):
        x, y = rng.uniform(-1, 1, 2)
        scuff += 14 * np.exp(-((v-y)**2 * 170 + (u-x+0.22*(v-y))**2 * 280000))
    path = bar.look.folder / "shell_rough.png"
    save(path, scuff + 75)
    for (color, kind), mat in bar.palette.items():
        if kind == "satin" and color[0] > 0.5:
            texture(mat, "roughness", path)
    for prim in bar.s.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or prim.GetParent().GetName() in ("World", "Bar"):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get())
        axes = np.argsort(np.ptp(points, axis=0))[-2:]
        attach(mesh, points[:, axes] / 0.18 + 0.5)


def packaging(scene, center, size, color, name):
    """Static recycled paper, fold lines and a small unlettered stock sticker."""
    box = tm.creation.box(extents=size)
    mesh = scene.mesh(box.vertices + center, box.faces, color, "paper")
    p = np.asarray(mesh.GetPointsAttr().Get())[:, :2]
    attach(mesh, (p - p.min(0)) / np.ptp(p, axis=0))
    path = scene.texture.with_name(name + ".png")
    rng = np.random.default_rng(19)
    y, x = np.mgrid[:1024, :1024]
    grain = rng.standard_normal((1024, 1024), dtype="f") * 6.5
    if name == "envelope":
        grain += 2.7 * np.sin(1.43*x) + 2.8 * np.sin(1.73*y)
        grain -= 27 * np.exp(-((x - 74)/1.9)**2)
        grain += 9 * np.exp(-((x - 78)/2.1)**2)
        grain -= 19 * ((x > 80) & (x < 84) & (y % 14 < 9))
        tint = [160, 187, 178]
    else:
        grain += 3 * np.sin(0.62 * x)
        grain += 16 * ((y > 177) & (y < 273))
        grain -= 39 * ((y > 220) & (y < 224))
        tint = [176, 137, 99]
    rgb = grain[..., None] + tint
    if name == "kraft":
        rgb[699:906, 151:484] += [48, 78, 100]
        for a in np.arange(182, 433, 9):
            rgb[762:868, a:a+rng.integers(2, 8)] *= 0.34
    save(path, rgb)
    texture(scene.material(color, "paper"), "diffuseColor", path)


def worktop(scene, mesh=None):
    """Use the existing table plane or the original E222 laminate footprint."""
    if mesh is None:
        mesh = scene.mesh(
            [[-0.95, -0.76, 0], [0.71, -0.76, 0], [0.71, 0.76, 0], [-0.95, 0.76, 0]],
            [[0, 1, 2], [2, 3, 0]], (0.4, 0.55, 0.42), "enamel",
        )
    xy = np.asarray(mesh.GetPointsAttr().Get())[:, :2]
    attach(mesh, (xy - xy.min(0)) / np.ptp(xy, axis=0))
    mat = UsdShade.MaterialBindingAPI(mesh.GetPrim()).GetDirectBinding().GetMaterial()
    path = scene.texture.with_name("worktop.png")
    oak(path)
    texture(mat, "diffuseColor", path)
    texture(mat, "normal", path.with_name("oak_normal.png"))
    texture(mat, "roughness", path.with_name("oak_rough.png"))


def oak(path):
    """Ten quarter-sawn boards. Grain, open pores and finish share one field."""
    rng = np.random.default_rng(37)
    size = 2048
    rgb = np.empty((size, size, 3), "f")
    roughness = np.empty((size, size), "f")
    relief = np.empty_like(roughness)
    y = np.linspace(0, 1520, size, dtype="f")[:, None]
    base = np.array([151, 120, 88], "f")
    for start in range(0, size, 205):
        sl = slice(start, start + 205)
        w = rgb[:, sl].shape[1]
        x = np.arange(w, dtype="f")[None, :] * (1660 / size)
        # Slice a slightly bowed log obliquely through its growth rings.
        bend = y + rng.uniform(-900, 300)
        cross = x + 2.1 * np.sin(bend / 106) + 0.7 * np.sin(bend / 43 + x / 37)
        depth = rng.uniform(20, 73) + bend * rng.uniform(0.012, 0.052)
        r = np.hypot(cross - rng.uniform(-190, 185), depth + 2 * np.sin(bend / 180))
        # Nonuniform earlywood spacing and short medullary flecks soften the cut.
        noise = np.random.default_rng(start + 747).standard_normal(r.shape, dtype="f")
        r += 13 * gaussian_filter(noise, (34, 7))
        flecks = 5 * gaussian_filter(noise, (0.8, 4))
        angle = r * rng.uniform(1.2, 1.85) + 0.8 * np.sin(r * 0.44)
        angle += 0.26 * np.sin(cross * 1.87 + y / 33)
        rings = np.exp(-3.1 * (1 + np.sin(angle)))
        fine = rng.standard_normal((size, w), dtype="f")
        fibres = np.zeros_like(fine)
        for _ in range(6):
            fibres += np.sin(cross * rng.uniform(1.3, 3.6) + bend / rng.uniform(6, 53))
        pores = np.maximum(0, 0.7 * fibres + fine - 1.7) * (0.31 + rings)
        tone = rng.uniform(-6, 6) + 4 * np.sin(angle / 9) + 2.25 * fibres
        tone += 3 * fine + 4 - 15 * rings - 13 * pores
        tone += 6 * np.maximum(0, flecks - 0.7) + 31 * gaussian_filter(fine, (14, 1))
        rgb[:, sl] = base + tone[..., None] * [1.0, 0.98, 0.90]
        roughness[:, sl] = 130 + 26 * rings + 24 * pores + 8 * fine + 4 * fibres
        relief[:, sl] = 2 * fibres + 1.5 * fine - 4 * rings - 9 * pores
        rgb[:, start] *= 0.76
        rgb[:, start + 1] *= 1.06
        relief[:, start] -= 31
    for _ in range(280):
        col = rng.integers(1, size - 1)
        row = rng.integers(size)
        strip = slice(row, row + rng.integers(5, 95))
        rgb[strip, col] *= rng.uniform(0.87, 1.12)
        roughness[strip, col] += rng.uniform(-25, 25)
    dy, dx = np.gradient(relief)
    save(path, rgb)
    save(path.with_name("oak_normal.png"),
         np.stack([128 - dx, 128 + dy, 255 - (dx**2 + dy**2) / 255], -1))
    save(path.with_name("oak_rough.png"), roughness)


def housings(bar):
    """Project one continuous inlay across all colour splits of each forearm."""
    folder = bar.look.folder
    u = (np.arange(2048, dtype="f")[None, :] + 0.5) / 2048
    v = 1 - (np.arange(1024, dtype="f")[:, None] + 0.5) / 1024
    # Link 5 in millimetres, with the side wall's draft removed. UVs are affine,
    # so even a long triangle can carry the rounded end without a stepped edge.
    span = abs(340 * u - 270 + 87) - 105
    inset = 116 - (180 * v - 35)
    dist = np.hypot(np.maximum(span, 0), np.maximum(inset, 0)) - 18
    dist += np.minimum(np.maximum(span, inset), 0)
    panel = np.clip(0.5 - dist / 0.60, 0, 1)
    rim = np.exp(-((dist - 0.55) / 0.38)**2)
    edge = np.exp(-((dist + 1.15) / 0.48)**2)
    grain = np.random.default_rng(729).standard_normal(panel.shape, dtype="f")
    shell = np.array([219, 221, 220], "f")
    graphite = np.array([79, 84, 93], "f")
    rgb = shell + panel[..., None] * (graphite - shell)
    save(folder / "forearm.png", rgb + (grain * 2.2 + 15 * edge - 80 * rim)[..., None])
    save(folder / "forearm_rough.png", 77 + panel * 23 + grain * 6 - 17 * edge + 30 * rim)
    cover = bar.coat((0.70, 0.72, 0.71), "satin")
    texture(cover, "diffuseColor", folder / "forearm.png")
    texture(cover, "roughness", folder / "forearm_rough.png")

    # The wrist button uses the same local projection on both wrists.
    radius = np.hypot(200 * u - 56, 200 * v - 84)
    cap = np.clip((17.8 - radius) / 0.5, 0, 1)
    save(folder / "cap.png", shell + cap[..., None] * (graphite - shell))
    wrist = bar.coat((0.71, 0.72, 0.71), "satin")
    texture(wrist, "diffuseColor", folder / "cap.png")
    texture(wrist, "roughness", folder / "shell_rough.png")
    for arm in range(2):
        for link in (5, 6):
            parent = bar.s.GetPrimAtPath(f"/World/a{arm}_panda_link{link}")
            for prim in parent.GetChildren():
                mesh = UsdGeom.Mesh(prim)
                binding = UsdShade.MaterialBindingAPI(prim)
                x, y, z = np.asarray(mesh.GetPointsAttr().Get()).T
                if link == 5:
                    attach(mesh, np.c_[(z + 0.270) / 0.34, (y - 0.155*z + 0.035) / 0.18])
                    binding.Bind(cover)
                else:
                    mat = binding.GetDirectBinding().GetMaterial()
                    sh = UsdShade.Shader.Get(bar.s, mat.GetPath().AppendChild("surface"))
                    if sh.GetInput("diffuseColor").Get()[0] > 0.5:
                        attach(mesh, np.c_[x / 0.20 + 0.28, y / 0.20 + 0.42])
                        binding.Bind(wrist)
