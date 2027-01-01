"""Deterministic surface detail in the local coordinates of the captured meshes."""

from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt


def _noise(rng, size, cells):
    """Interpolate independent samples on a coarse lattice."""
    x, y = cells
    field = rng.standard_normal((y, x), dtype=np.float32)
    return np.asarray(Image.fromarray(field).resize(size, Image.Resampling.BICUBIC))


def _normal(height):
    down, right = np.gradient(height)
    n = np.stack((-right, down, np.ones_like(height)), axis=-1)
    return 127.5 + 127.5 * n / np.linalg.norm(n, axis=2, keepdims=True)


def _maps(material, color, roughness, height):
    """Write beside the environment layer. Albedo is sRGB, the other maps raw."""
    stage = material.GetPrim().GetStage()
    path = str(material.GetPath())
    directory = Path(stage.GetRootLayer().realPath).parent
    shader = UsdShade.Shader.Get(stage, path + "/Surface")
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    for channel, data in (("diffuseColor", color), ("roughness", roughness * 255.),
                          ("normal", _normal(height))):
        file = f"{material.GetPrim().GetName()}_{channel}.png"
        Image.fromarray(np.clip(data, 0, 255).astype(np.uint8)).save(directory / file, compress_level=1)
        node = UsdShade.Shader.Define(stage, path + "/" + channel)
        node.CreateIdAttr("UsdUVTexture")
        node.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + file))
        node.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(
            "sRGB" if channel == "diffuseColor" else "raw")
        for axis in ("S", "T"):
            node.CreateInput("wrap" + axis, Sdf.ValueTypeNames.Token).Set("repeat")
        node.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        if channel == "normal":
            node.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2., 2., 2., 1.))
            node.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1., -1., -1., 0.))
            shader.CreateInput(channel, Sdf.ValueTypeNames.Normal3f)
        output = "r" if channel == "roughness" else "rgb"
        node.CreateOutput(output, Sdf.ValueTypeNames.Float if output == "r" else Sdf.ValueTypeNames.Float3)
        shader.GetInput(channel).ConnectToSource(node.ConnectableAPI(), output)


def texcoords(mesh, st):
    interpolation = "faceVarying" if st.ndim == 3 else "vertex"
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, interpolation)
    uv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(st.reshape(-1, 2), np.float32)))


def _island(mesh, bounds, size):
    """Isolate the original UV island with a border for mip filtering."""
    source = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
    path = source.GetPrim().GetChild("Albedo").GetAttribute("inputs:file").Get().resolvedPath
    uv = np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get())
    with Image.open(path) as atlas:
        x0, y0, x1, y1 = bounds
        st = (uv * atlas.size - (x0, atlas.height - y1)) / (x1 - x0, y1 - y0)
        color = atlas.crop(bounds).convert("RGB").resize(size, Image.Resampling.BICUBIC)
    return st, np.asarray(color, np.float32)


def fruit(root, mats):
    """U runs lengthwise along the shell, V along the edible fruit."""
    rng = np.random.default_rng(127)
    size = (4096, 2048)
    skin = UsdGeom.Mesh(root.GetChild("banana_skin").GetChild("Geometry"))
    st, rgb = _island(skin, (380, 0, 1024, 334), size)
    pores = _noise(rng, size, (1340, 720))
    bloom = _noise(rng, size, (45, 34))
    bands = _noise(rng, size, (9, 132))
    marks = np.maximum(0., _noise(rng, size, (195, 154)) + .29*bloom - 1.86)
    marks = np.minimum(1., marks * (1.34 + .24*pores))
    rgb *= np.array([1., 1.017, 1.0], np.float32)
    rgb += (5*bloom + 5*bands + 5*pores)[:, :, None]
    rgb -= marks[:, :, None] * np.array([124., 139., 50.], np.float32)
    _maps(mats["Peel"], rgb, .39 + .035*pores + .035*bloom + .1*marks,
          .11*pores + .35*bands - .32*marks)

    # The inner mesh reverses the triangles but retains the outer point order.
    # A slight drift in the fibres avoids mechanical parallel grooves.
    del rgb, pores, bloom, bands, marks
    v = np.arange(size[1], dtype=np.float32)[:, None]
    fibers = np.sin(.123*v + 2.31*_noise(rng, size, (5, 48)))
    veins = np.power(.5 + .5*fibers, 6)
    strands = _noise(rng, size, (28, 623))
    ribs = _noise(rng, size, (355, 62))
    flecks = _noise(rng, size, (2230, 1100))
    tone = 11*strands + 3*ribs + 7*flecks - 13*veins
    _maps(mats["Pith"], np.array([230, 204, 148], np.float32) + tone[:, :, None],
          .60 + .07*strands + .024*flecks,
          .41*strands + .18*ribs + .065*flecks + 1.20*veins)

    size = (1024, 2048)
    pulp = UsdGeom.Mesh(root.GetChild("banana_flesh").GetChild("Geometry"))
    flesh_st, rgb = _island(pulp, (186, 0, 388, 332), size)
    cells = _noise(rng, size, (436, 866))
    grain = _noise(rng, size, (83, 17))
    rgb += (4.3*cells + 3.8*grain)[:, :, None]
    _maps(mats["Flesh"], rgb, .30 + .055*grain + .04*cells, .11*cells + .31*grain)
    return {"banana_skin": ("Peel", st), "banana_inner_skin": ("Pith", st),
            "banana_flesh": ("Flesh", flesh_st)}


def wood(material):
    """A 2 m field of long grain, with end grain in the upper fifth."""
    size = (2048, 2048)
    rng = np.random.default_rng(944)
    y, x = np.mgrid[:size[1], :size[0]].astype(np.float32)
    swirls = _noise(rng, size, (4, 26))
    latewood = _noise(rng, size, (8, 185))
    pores = _noise(rng, size, (440, 1555))
    growth = y + 4*swirls + 1.1*latewood
    cross = y < 410
    growth[cross] = np.hypot((x[cross] % 300) - 160, y[cross]+36)
    band = np.sin(growth*.64 + .15*pores)**5
    fiber = _noise(rng, size, (49, 1580))
    tone = 9*swirls + 8*latewood + 6*pores + 8*band + 7*fiber - 21*cross
    # The smaller cutting board occupies a separate part of the field.
    blade = np.zeros_like(tone)
    for _ in range(115):
        dx = rng.uniform(270, 490)
        dy = rng.uniform(610, 870)
        slope = rng.normal(0, .6)
        patch = np.s_[int(dy)-90:int(dy)+90, int(dx)-120:int(dx)+120]
        across = y[patch] - dy
        hit = np.exp(-np.square((x[patch] - dx - slope*across) * 1.9)
                     - np.square(across/rng.uniform(12, 55)))
        blade[patch] += hit
    rgb = np.array([180, 133, 89], np.float32) + (tone + 24*blade)[:, :, None]
    _maps(material, rgb, .43 + .03*pores + .042*latewood + .1*blade,
          .053*pores + .07*fiber + .12*band - .34*blade)


def wood_uv(points, faces):
    """Map the existing X-running staves and Y-running chopping board strips."""
    tri = points[faces]
    x, y, z = tri.transpose(2, 0, 1)
    # Each box contributes twelve triangles, including its sides and ends.
    board = np.repeat(np.ptp(x.reshape(-1, 36), axis=1) < .04, 12)[:, None]
    along = np.where(board, y+.96, x+1.05)
    across = np.where(board, x+1.80, np.where(y > 1., y-.87, y+1.172))
    end = np.ptp(along, axis=1, keepdims=True) < .0001
    side = np.ptp(across, axis=1, keepdims=True) < .0001
    # Preserve longitudinal grain around the side, growth arcs on saw cuts.
    u = np.where(end, across, along)
    v = np.where(end, 1.68 + (z-.15)*.94, np.where(side, across + z-.15, across))
    return np.stack((u, v), axis=2) / 2.


def glaze(material):
    """Iron flecks and thin hand-painted cobalt bands below the rim."""
    rng = np.random.default_rng(221)
    size = (1024, 512)
    v = 1. - np.arange(size[1], dtype=np.float32)[:, None]/size[1]
    grains = _noise(rng, size, (854, 405))
    glaze = _noise(rng, size, (65, 25))
    lines = v + .003*glaze
    blue = ((abs(lines-.80) < .017) | (abs(lines-.860) < .009) | (lines > .942))
    iron = np.maximum(grains - 1.8, 0.)
    rgb = np.array([224, 215, 194], np.float32) + (3.5*glaze - 86*iron)[:, :, None]
    rgb[blue] *= [.17, .34, .44]
    _maps(material, rgb, .18 + .03*glaze + .08*iron, .022*grains + .08*glaze)


def bowl_uv(points):
    # The nested set uses the same lathed profile at a smaller scale.
    pieces = points.reshape(4, -1, 3)
    x, y, z = ((pieces - pieces.min(1, keepdims=True))
               / np.ptp(pieces, axis=1, keepdims=True) - .5).reshape(-1, 3).T
    return np.column_stack((np.arctan2(y, x)/(2*np.pi)+.5, .91*z+.50))


def housing(mats):
    """Keep the supplied cover, finger pad and insert partitions separate."""
    rng = np.random.default_rng(514)
    size = (1024, 1024)
    y, x = np.mgrid[:1024, :1024].astype(np.float32)
    finish = _noise(rng, size, (30, 22))
    fine = _noise(rng, size, (704, 704))
    # A partial finger mark, about 11 mm across in local body coordinates.
    a, b = x-545, (y-467)*.74
    radius = np.hypot(a, b)
    print_ridges = np.exp(-np.square(radius/56)) * np.sin(radius*1.74 + .12*finish)
    streak = np.maximum(0, _noise(rng, size, (9, 640))-1.5)
    for name, rgb, rough, bump in (
        ("Shell", (204, 206, 207), .28 + .027*finish + .023*fine + .1*print_ridges, .018*fine),
        ("Graphite", (52, 56, 62), .32 + .022*finish + .055*streak + .11*print_ridges,
         .038*fine + .055*streak),
        ("Pad", (69, 73, 78), .61 + .035*finish + .065*fine, .092*fine),
        ("Cuff", (49, 51, 54), .59 + .012*finish + .045*fine, .075*fine),
    ):
        color = np.array(rgb, np.float32) + (1.0*finish + 1.8*fine)[:, :, None]
        _maps(mats[name], color, rough, bump)


def broad_faces(mesh):
    """Find the wrist cuffs and mounts, whose large triangles smear a glossy highlight."""
    points = np.asarray(mesh.GetPointsAttr().Get(0))
    tri = points[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return np.linalg.norm(normal, axis=1).max() > .0016


def housing_uv(points, faces):
    tri = points[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    dominant = np.argmax(np.abs(n), axis=1)
    axes = (dominant[:, None, None] + np.array([1, 2])) % 3
    return np.take_along_axis(tri, axes, axis=2) / .118 + .5


def leaves(material):
    rng = np.random.default_rng(63)
    size = (512, 1024)
    y, x = np.mgrid[-1:1:1024j, -1:1:512j].astype(np.float32)
    speckle = _noise(rng, size, (173, 314))
    tissue = _noise(rng, size, (12, 16))
    ridge = np.exp(-(x*24)**2)
    veins = np.exp(-np.sin(28*y-10*np.abs(x))**2*18)
    tone = 12*y + 10*tissue + 30*ridge + 10*veins + 5*speckle
    _maps(material, np.array([54, 92, 42], np.float32) + tone[:, :, None],
          .41 + .035*tissue, .74*ridge + .23*veins + .025*speckle)


def leaf_uv(points):
    # Each of the original nine leaves per finish is a transformed icosphere.
    leaves = points.reshape(9, -1, 3)
    centered = leaves - leaves.mean(axis=1, keepdims=True)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    xy = centered @ axes[:, (1, 0)].transpose(0, 2, 1)
    return (.5 + .95*xy/np.ptp(xy, axis=1, keepdims=True)).reshape(-1, 2)


def edge_uv(mesh, material):
    """Shade the actual tear, including the cuticle across its thickness."""
    # In the closed first sample each wall is collapsed to its outside start.
    # Its opposing wall starts at the other endpoint. The resulting coordinates
    # stay attached even after the two sides have moved apart.
    walls = np.asarray(mesh.GetPointsAttr().Get(0)).reshape(-1, 2, 6, 3)
    a = walls[:, :, 0] @ np.array([27., 17., 14.])
    b = a[:, ::-1]
    u = np.stack((a, a, b, a, b, b), axis=-1)
    v = np.broadcast_to([.02, .98, .98, .02, .98, .02], u.shape)
    rng = np.random.default_rng(42)
    texture = _noise(rng, (1024, 96), (282, 35))
    lining = _noise(rng, (1024, 96), (71, 9))
    coat = np.linspace(0, 1, 96, dtype=np.float32)[:, None]**5
    tone = 11*texture + 8*lining
    rgb = np.array([229, 205, 154], np.float32) + tone[:, :, None]
    rgb -= coat[:, :, None]*np.array([3, 43, 110], np.float32)
    _maps(material, rgb, .6 - .19*coat + .055*texture, .15*texture + .32*lining)
    return np.stack((u, v), axis=-1).reshape(-1, 2)


def clay_uv(points, faces, material):
    """Use the existing horizontal fill surface for soil."""
    rng = np.random.default_rng(723)
    grain = _noise(rng, (1024, 512), (360, 188))
    pores = _noise(rng, (1024, 512), (142, 76))
    slip = _noise(rng, (1024, 512), (10, 92))
    soil = np.arange(1024)[None, :] < 512
    rgb = [169, 89, 59] + (5*grain + 4*slip)[:, :, None]
    rgb[:, :512] = [59, 39, 24] + (13*grain[:, :512] + 22*pores[:, :512])[:, :, None]
    _maps(material, rgb, .59 + .22*soil + .04*grain, .051*grain + .41*soil*pores)
    tri = points[faces]
    x, y, z = tri.transpose(2, 0, 1)
    top = np.all(np.abs(z - .295) < .0001, axis=1, keepdims=True)
    x, y = x+.72, y+.464
    u = np.where(top, .25 + 3.8*x, .75 + .24*np.arctan2(y, x)/np.pi)
    v = np.where(top, .5 + 7.6*y, (z-.17)/.15)
    return np.stack((u, v), axis=-1)
