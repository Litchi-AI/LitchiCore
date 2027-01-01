"""Deterministic print, relief and finish maps in material coordinates."""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

from .usd import material


def _noise(rng, size, nx, ny=None):
    w, h = size
    field = rng.standard_normal((ny or nx, nx), dtype=np.float32)
    return np.asarray(Image.fromarray(field).resize((w, h), Image.Resampling.BICUBIC))


def _byte(a):
    return np.clip(a, 0, 255).astype(np.uint8)


def _finish(stage, directory, name, image, relief, rough, metal=0.):
    """Relief in texels, image rows downward and tangent-space Y upward."""
    image.save(directory / f"{name}.png", compress_level=2)
    dy, dx = np.gradient(relief)
    normal = np.stack((-dx, dy, np.ones_like(dx)), axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    Image.fromarray(_byte(128 + 127 * normal)).save(directory / f"{name}_normal.png", compress_level=2)
    Image.fromarray(_byte(255 * rough)).convert("RGB").save(directory / f"{name}_roughness.png", compress_level=2)
    mat = material(stage, name, (.5, .5, .5), .4, metal, f"./{name}.png", texture_alpha=image.mode == "RGBA")
    path = mat.GetPath()
    surface = UsdShade.Shader.Get(stage, path.AppendChild("Surface"))
    coords = UsdShade.Shader.Get(stage, path.AppendChild("Coordinates"))
    types = Sdf.ValueTypeNames
    for channel in ("roughness", "normal"):
        tex = UsdShade.Shader.Define(stage, path.AppendChild(channel))
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", types.Asset).Set(Sdf.AssetPath(f"./{name}_{channel}.png"))
        tex.CreateInput("sourceColorSpace", types.Token).Set("raw")
        tex.CreateInput("st", types.Float2).ConnectToSource(coords.ConnectableAPI(), "result")
        if channel == "normal":
            tex.CreateInput("scale", types.Float4).Set(Gf.Vec4f(2., 2., 2., 1.))
            tex.CreateInput("bias", types.Float4).Set(Gf.Vec4f(-1., -1., -1., 0.))
            src = tex.CreateOutput("rgb", types.Float3)
            surface.CreateInput(channel, types.Normal3f).ConnectToSource(src)
        else:
            surface.GetInput(channel).ConnectToSource(tex.CreateOutput("r", types.Float))
    return mat


def _face_uv(prim, coordinates):
    uv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray)
    uv.SetInterpolation(UsdGeom.Tokens.faceVarying)
    uv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(coordinates.reshape(-1, 2), np.float32)))


def _label(image, barcode):
    """Print at the centre used by the scanner on the recorded top UVs."""
    from .pouch import _font
    from .routing import barcode_bars

    w, h = image.size
    x, y = round(w * .58), round(h * .52)
    ink, paper = "#172331", "#faf9f2"
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((x-823, y-524, x+823, y+524), 22, fill=paper, outline="#b3b3ad", width=6)
    draw.rectangle((x-770, y-465, x+773, y-276), fill=ink)
    draw.text((x-723, y-436), "PARCEL SERVICE", fill=paper, font=_font(112, True))
    draw.text((x+703, y-416), "STD", anchor="ra", fill=paper, font=_font(86, True))
    draw.text((x-708, y-256), "SORT CENTRE    /    TRACKED", fill=ink, font=_font(65, True))
    for start, count in barcode_bars(barcode):
        left = x - 735 + start * 13
        draw.rectangle((left, y-133, left+count*13-1, y+222), fill=ink)
    draw.text((x, y+356), "  ".join(barcode), anchor="mm", fill=ink, font=_font(102))
    draw.line((x-728, y+442, x+726, y+442), fill=ink, width=5)


def _film(rng, size, u, v, small):
    # Radiating pinches decay into the filled area. Never displace a vertex.
    edge = np.minimum(v, 1-v)
    wave = _noise(rng, size, 30, 17) + .23 * _noise(rng, size, 83, 47)
    wrinkle = .72 * wave + .20 * _noise(rng, size, 123, 80)
    for axis, along in ((u, v), (1-u, v), (v, u), (1-v, u)):
        for x in rng.uniform(.01, .99, 17):
            slope, length = rng.uniform(-.91, .91), rng.uniform(.075, .32)
            line = along - x + slope*axis + wave*.0018
            width = .0023 + axis*.022
            ridge = np.exp(-np.square(line / width) - (axis/length)**2)
            wrinkle += rng.uniform(1.1, 3.7) * ridge
    seal = (u < .111) | (u > .966) | (edge < .032)
    rib = np.cos(u * 2*np.pi*131) * .59
    height = np.where(seal, np.where(edge < .032, np.cos(v*610)*.44, rib), wrinkle * 2.65)
    corr = (np.gradient(height, axis=1)*29 + _noise(rng, size, 9)*2)
    tint = [165, 202, 217] if small else [67, 145, 159]
    color = np.array(tint, dtype=np.float32) + corr[..., None]
    color[seal] *= [.36, .52, .61]
    color[(np.abs(u-.094)<.006) | (np.abs(u-.021)<.004)] = (219, 231, 232)
    alpha = np.where(seal, 222, 149 if small else 163)
    film = Image.fromarray(_byte(color))
    film.putalpha(Image.fromarray(_byte(alpha)))
    rough = np.where(seal, .225, .153) + wave*.027
    return film, height, rough


def _board(rng, size, u, v, flat):
    fibre = _noise(rng, size, 810, 1180)
    grain = _noise(rng, size, 12)*3 + _noise(rng, size, 201)*3 + fibre*7
    flute = np.sin(2*np.pi*(u*39 + .105 * _noise(rng, size, 6)))
    kraft = np.array([180, 127, 78] if flat else [200, 152, 98], np.float32)
    shade = grain + 3*flute
    tape = abs(v - .5) < .119
    rgb = kraft + shade[..., None]
    rgb[tape] *= [.88, .83, .78]
    rgb[abs(v-.5) < .005] *= .45
    height = .09*fibre + .16*flute
    height[tape] *= .41
    height += .6*tape - 1.6*np.exp(-((v-.5)/.007)**2)
    rough = np.where(tape, .224 + .035*_noise(rng, size, 10, 120), .77 + .006*grain)
    return Image.fromarray(_byte(rgb)), height, rough


def parcels(stage, directory, events):
    size = (2048, 1408)
    u, v = np.meshgrid(np.linspace(0, 1, size[0], dtype=np.float32),
                       np.linspace(0, 1, size[1], dtype=np.float32))
    label = (abs(u-.58) < .201) & (abs(v-.52) < .186)
    for i, item in enumerate(events):
        product = item["product"]
        name = f"{product}_{i}"
        rng = np.random.default_rng(230 + i)
        if product.startswith("poly_"):
            art, height, rough = _film(rng, size, u, v, product == "poly_small")
        elif product.startswith("carton_"):
            _carton_edges(stage, directory, name, rng, product == "carton_flat")
            art, height, rough = _board(rng, size, u, v, product == "carton_flat")
        else:
            continue
        art = art.resize((4096, 2816), Image.Resampling.BICUBIC)
        _label(art, item["barcode"])
        height[label] = height[label]*.24 + .75
        rough[label] = .62
        _finish(stage, directory, name, art, height, rough)


def _carton_edges(stage, directory, name, rng, flat):
    # One patch for the taped ends and one for long sides and bottom.
    size = (2048, 512)
    x, z = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
    noise = _noise(rng, size, 1350, 460)
    flute = np.sin(.194*x + .32*_noise(rng, size, 19))
    kraft = np.array([181, 127, 76] if flat else [198, 150, 95], np.float32)
    paper = 9*noise + 3.8*flute + _noise(rng, size, 71)*3
    rgb = kraft + paper[..., None]
    tape = (abs(x - 415) < 96) & (z < 340 + 2*np.cos(x))
    rgb[tape] *= [.86, .8, .76]
    rgb[(z > 25) & (z < 31)] *= .42
    rgb[(z > 14) & (z <= 25)] *= (.77 + .24*np.sin(.45*x[(z > 14) & (z <= 25)]))[:, None]
    rgb[(z > 484) & (z < 492)] *= .64
    art = Image.fromarray(_byte(rgb))
    draw = ImageDraw.Draw(art)
    for i in (920, 1004):
        draw.rectangle((i-9, 225, i+9, 338), fill="#4c331d")
        draw.polygon(((i-32, 230), (i+32, 230), (i, 183)), fill="#4c331d")
    draw.line((880, 354, 1045, 354), fill="#4c331d", width=11)
    height = .064*noise + .35*flute - .8*np.exp(-((z-29)/3.)**2)
    height[tape] *= .2
    rough = np.where(tape, .24, .77 + noise*.036)
    _finish(stage, directory, name + "_kraft", art, height, rough)
    prim = stage.GetPrimAtPath(f"/World/Pouches/{name}/Reverse")
    faces = np.array(prim.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
    # Box vertices 0..3 and 4..7 are the two rings in the recorded frame.
    xyz = np.array([(0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1)])
    uv = []
    for tri in xyz[faces]:
        fixed = np.argmin(np.ptp(tri, axis=0))
        a, b = np.delete(tri, fixed, axis=1).T
        s = (.004 + .397*a) if fixed == 0 else (.413 + .58*a)
        uv.extend(zip(s, .005 + b*.99))
    _face_uv(prim, np.array(uv))


def _projection(prim, scale):
    """Local, per-corner projections stay attached through all rigid transforms."""
    xyz = np.array(prim.GetAttribute("points").Get())
    faces = np.array(prim.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
    a, b, c = xyz[faces].transpose(1, 0, 2)
    axis = np.argmax(abs(np.cross(b-a, c-a)), axis=1)
    if scale is None:
        xyz = (xyz - xyz.min(0)) / np.ptp(xyz, axis=0) * .992 + .004
    else:
        # The native PreviewSurface sampler returns black beyond the tile.
        span = np.ptp(xyz, axis=0)
        xyz = .5 + (xyz - xyz.min(0) - span*.5) / max(scale, span.max() * 1.01)
    axes = np.array([[1, 2], [0, 2], [0, 1]])[axis]
    uv = np.take_along_axis(xyz[faces], axes[:, None], axis=2)
    _face_uv(prim, uv)


def _wear(rng, side):
    wear = Image.new("L", (side, side))
    draw = ImageDraw.Draw(wear)
    for _ in range(290):
        x, y = rng.integers(0, side, 2)
        dx, dy = rng.normal(0, (29, 13))
        draw.line((x, y, x+dx, y+dy), fill=int(rng.integers(35, 200)), width=int(rng.integers(1, 3)))
    return np.asarray(wear.filter(ImageFilter.GaussianBlur(.74))) / 255.


def _industrial(stage, directory, name, base, roughness, metal, size):
    rng = np.random.default_rng(461 + len(name))
    shape = (size, size)
    grain = _noise(rng, shape, size)
    fine = _noise(rng, shape, size//4)
    marks = _wear(rng, size)
    smudge = _noise(rng, shape, 14)
    luma = 1.7*grain + 1.2*fine + smudge + 13*marks
    height = .038*grain + .036*fine - .35*marks
    rough = roughness + .016*grain + .024*smudge - .13*marks
    if name == "Deck":
        # Fine silicate aggregate exposed in chipped, high-touch laminate.
        chip = np.maximum(fine-1.05, 0)
        luma += 4*grain - 33*chip + 2.5*smudge
        rough += .045 * chip
    elif name == "Epoxy":
        scuff = _noise(rng, shape, 125, 18)
        luma += 6*smudge + 6*fine + 3*scuff - 18*marks
        rough += .035*scuff
    elif name == "Brushed":
        grain = _noise(rng, shape, 11, size)
        rough += grain*.066
        luma += grain*9
    elif name.startswith("Reserve"):
        u, v = np.meshgrid(np.arange(size), np.arange(size))
        fold = np.minimum.reduce([u, v, size-1-u, size-1-v])
        scuff = np.maximum(0., 1 - fold / 25.)
        flute = np.sin(.327*u + .34*_noise(rng, shape, 18))
        height += .19*flute - .85*(fold < 17.)
        luma += 1.85*smudge + 5*grain + 18*scuff - 39*(abs(v-18)<3) + 3*flute
    rgb = _byte(np.array(base, np.float32) + luma[..., None])
    return _finish(stage, directory, name, Image.fromarray(rgb), height, rough, metal)


def workcell(stage, directory):
    looks = {}
    for name, rgb, rough, metal, size in (
        ("Deck", (153, 160, 159), .44, .03, 2048),
        ("Brushed", (152, 164, 173), .33, .8, 1024),
        ("Epoxy", (132, 139, 138), .54, .03, 2048),
        ("Enamel", (198, 201, 202), .32, .28, 1024),
        ("Rubber", (38, 54, 61), .63, .01, 1024),
        ("ReserveA", (137, 105, 78), .79, .0, 1024),
        ("ReserveB", (156, 126, 92), .82, .0, 1024),
        ("ReserveC", (122, 91, 63), .76, .0, 1024),
    ):
        looks[name] = _industrial(stage, directory, name, rgb, rough, metal, size)

    def coat(prim, name, scale):
        _projection(prim, scale)
        UsdShade.MaterialBindingAPI(prim).Bind(looks[name])

    for j, prim in enumerate(stage.GetPrimAtPath("/World/Fixtures").GetChildren()):
        name = prim.GetName()
        if name == "floor":
            coat(prim, "Epoxy", 1.38)
        elif "worktop" in name or name.startswith("feed_cradle"):
            coat(prim, "Deck" if "worktop" in name else "Rubber", .395)
        elif name.startswith(("scan_foot", "scan_upright", "shelf_trim", "source_pull")):
            coat(prim, "Brushed", .23)
        elif "_box_" in name and name[-1].isdigit():
            coat(prim, ("ReserveA", "ReserveB", "ReserveC")[(j//2) % 3], None)
    for prim in stage.GetPrimAtPath("/World/G1").GetChildren():
        name = prim.GetName()
        if "tip_sensor" in name:
            coat(prim, "Rubber", .034)
        elif name.endswith(("_mount", "proximal_abd", "wrist_yaw_link")):
            coat(prim, "Brushed", .09)
        elif prim.GetRelationship("material:binding").GetTargets()[0].name == "G1Silver" or name == "logo_link":
            coat(prim, "Enamel", .14)
