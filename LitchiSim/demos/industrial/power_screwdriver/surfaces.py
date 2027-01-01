"""Deterministic millimetre-scale finishes for the drive and fixture."""

import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt


# Width of a tile in millimetres and its sample count.
TILES = {"zinc": (34, 2048), "rim": (34, 1024), "plate": (88, 4096), "bit": (32, 2048),
         "shell": (68, 1024), "chrome": (34, 1024), "grip": (40, 1024), "wood": (430, 2048)}


def surface_maps(key, folder):
    width, n = TILES[key]
    rng = np.random.default_rng(380 + width)
    u = (np.arange(n, dtype=np.float32) + .5) / n - .5
    x, y = u[None, :] * width, -u[:, None] * width

    def noise(nx, ny):
        data = rng.standard_normal((ny, nx), dtype=np.float32)
        box = None
        if key == "rim":
            # Let the bicubic kernel sample across both ends of one revolution tile.
            data = np.pad(data, ((0, 0), (2, 2)), mode="wrap")
            box = (2, 0, nx + 2, ny)
        return np.asarray(Image.fromarray(data).resize((n, n), Image.Resampling.BICUBIC, box=box))

    grain = rng.standard_normal((n, n), dtype=np.float32)
    haze = noise(12, 12) * .7 + noise(53, 53) * .3
    cuts = Image.new("L", (n, n))
    draw = ImageDraw.Draw(cuts)
    for _ in range(round(width * 2.4)):
        p = rng.uniform(0, n, 2)
        angle = rng.uniform(0., np.pi)
        q = p + rng.exponential(.07 * n) * np.array([np.cos(angle), np.sin(angle)])
        value, thickness = int(rng.uniform(55, 220)), int(rng.integers(1, 4))
        for offset in (-n, 0, n) if key == "rim" else (0,):
            draw.line([p[0] + offset, p[1], q[0] + offset, q[1]], fill=value, width=thickness)
    cuts = np.asarray(cuts, dtype=np.float32) / 255
    if key == "zinc":
        radius = np.hypot(x, y)
        turning = np.sin(2 * np.pi * (radius / .105 + haze * .06))
        feed = np.sin(radius * 11 + 1.1 * haze)
        base = (190, 187, 178)
        tone = 1 + .045 * turning + .014 * feed + .027 * haze - .21 * cuts
        rough = .325 + .048 * turning + .024 * haze - .08 * cuts
        height = .045 * turning + .015 * grain - .11 * cuts
    elif key == "rim":
        turned = noise(7, n // 2)
        base = (187, 185, 176)
        tone = 1 + .033 * turned + .022 * haze + .135 * cuts
        rough = .257 + .032 * turned + .027 * haze
        height = .031 * turned + .013 * grain - .092 * cuts
    elif key == "plate":
        mill = noise(8, n // 2) + .55 * noise(30, n)
        edge = np.minimum(40 - abs(x), 31 - abs(y))
        worn = np.exp(-np.abs(edge) * 4) * np.clip(.6 + .4 * haze + .3 * grain, 0, 1)
        ring = np.exp(-((np.hypot(x, y) - 15.05) / .56) ** 2)
        base = (69, 111, 119)
        tone = 1 + .055 * mill + .054 * haze + .47 * cuts + worn - .11 * ring
        rough = .4 + .038 * mill + .034 * haze - .12 * (cuts + ring + worn)
        # A partial thumb print breaks up the sheen without painting the ridges.
        oval = np.hypot(x - 23 + .27 * (y + 13), .69 * (y + 13))
        ridges = np.sin(15 * oval + .53 * haze)
        rough += .034 * np.exp(-((oval - 5) / 3.2) ** 2) * (ridges + haze)
        height = .028 * mill + .018 * grain - .15 * cuts
    elif key in ("bit", "chrome"):
        grind = noise(n // 2, 8) + .4 * noise(n, 21)
        land = np.exp(-abs(y + 12) * 2.2) if key == "bit" else 0
        base = (97, 99, 99) if key == "bit" else (198, 201, 206)
        tone = 1 + .05 * grind + .038 * haze + .27 * cuts + .72 * land
        rough = (.34 if key == "bit" else .22) + .041 * grind + .025 * haze - .12 * land
        height = .042 * grind + .012 * grain - .115 * cuts
    elif key == "shell":
        base = (207, 206, 199)
        tone = 1 + .006 * grain + .009 * haze + .024 * cuts
        rough = .345 + .031 * haze + .027 * grain - .065 * cuts
        height = .011 * grain - .017 * cuts
    elif key == "grip":
        stipple = noise(245, 245)
        # Pressed diamond crosshatch on the rubber, with a polished crown.
        diamond = (np.cos(4.7 * (x + y)) + np.cos(4.7 * (x - y))) * .5
        base = (32, 60, 59)
        tone = 1 + .075 * stipple + .06 * haze + .088 * diamond
        rough = .47 + .04 * haze + .038 * stipple - .066 * diamond
        height = .11 * stipple + .04 * grain + .41 * diamond
    else:
        fibre = noise(12, 790)
        streaks = np.sin(y * 1.7 + .4 * haze + 2 * noise(6, 22))
        base = (166, 109, 67)
        tone = 1 + .072 * fibre + .036 * streaks + .08 * noise(5, 17)
        rough = .46 + .033 * haze + .036 * fibre
        height = .061 * fibre + .021 * grain

    def save(name, pixels):
        image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
        image.save(folder / f"{key}_{name}.png", compress_level=1)

    save("diffuseColor", tone[..., None] * np.float32(base))
    save("roughness", 255 * rough)
    dy, dx = np.gradient(height)
    if key == "rim":
        # Use the same centered slope on the seam as on the rest of the cylinder.
        dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * .5
    normal = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    save("normal", (normal + 1) * 127.5)


def texture(stage, key, mat, folder):
    surface_maps(key, folder)
    parent = mat.GetPath()
    reader = UsdShade.Shader.Define(stage, parent.AppendChild("UV"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    surface = mat.ComputeSurfaceSource()[0]
    for channel, output, kind in (
        ("diffuseColor", "rgb", Sdf.ValueTypeNames.Color3f),
        ("roughness", "r", Sdf.ValueTypeNames.Float),
        ("normal", "rgb", Sdf.ValueTypeNames.Normal3f),
    ):
        node = UsdShade.Shader.Define(stage, parent.AppendChild(channel))
        node.CreateIdAttr("UsdUVTexture")
        node.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(f"./{key}_{channel}.png")
        )
        space = "sRGB" if channel == "diffuseColor" else "raw"
        node.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
        node.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        for direction in ("wrapS", "wrapT"):
            node.CreateInput(direction, Sdf.ValueTypeNames.Token).Set("repeat")
        if channel == "normal":
            node.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2))
            node.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1))
        node.CreateOutput(output, Sdf.ValueTypeNames.Float if output == "r" else Sdf.ValueTypeNames.Float3)
        surface.CreateInput(channel, kind).ConnectToSource(node.ConnectableAPI(), output)


def project(mesh, prim, key, mats):
    """Box project in object space. Share one continuous milling pass across the four plates."""
    vertices = np.asarray(mesh.GetPointsAttr().Get()) * 1000
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    if key == "plate":
        center = mesh.GetPrim().GetParent().GetAttribute("xformOp:translate").Get(0)
        vertices += np.array(center) * 1000 - [150, 0, 350]
    elif key == "bit":
        vertices[:, 2] += 88.75
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    axis = np.abs(normals).argmax(axis=1)
    uv = tri[:, :, :2].copy()
    for i in (0, 1):
        uv[axis == i] = tri[axis == i][:, :, [1 - i, 2]]
    if key in ("grip", "chrome"):
        sides = axis != 2
        angles = np.unwrap(np.arctan2(tri[sides, :, 1], tri[sides, :, 0]), axis=1)
        tiles = 2 if key == "grip" else 1
        uv[sides, :, 0] = angles * (tiles * TILES[key][0] / (2 * np.pi))
    if key == "zinc":
        # Lathe grooves turn around the wall. Do not wrap the face's radial tracks down it.
        outside = np.flatnonzero((axis != 2) & (np.linalg.norm(tri[:, :, :2], axis=2).min(1) > 14.25))
        angles = np.unwrap(np.arctan2(tri[outside, :, 1], tri[outside, :, 0]), axis=1)
        uv[outside, :, 0] = angles * (3 * TILES[key][0] / (2 * np.pi))
        sub = UsdShade.MaterialBindingAPI.Apply(prim).CreateMaterialBindSubset(
            "Rim", Vt.IntArray.FromNumpy(outside.astype(np.int32))
        )
        UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(mats["rim"])
    st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    coords = uv.reshape(-1, 2) / TILES[key][0] + .5
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(coords, np.float32)))
