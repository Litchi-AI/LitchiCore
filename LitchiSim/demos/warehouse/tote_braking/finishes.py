"""Object-space prints, grain and tooling marks generated beside the film."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Sdf, UsdGeom, Vt


def project(mesh, name):
    """Project each triangle onto the dominant local plane, with Z upright."""
    points = np.asarray(mesh.GetPointsAttr().Get())
    triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    a, b, c = points[triangles].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    # Side faces run along X or Y. Keep the print legible on opposing faces.
    axis = np.argmax(np.abs(normals), axis=1)
    u = np.where(axis == 0, 1, 0)
    v = np.where(axis == 2, 1, 2)
    direction = np.sign(normals[np.arange(len(axis)), axis]) * np.where(axis == 1, -1, 1)
    size = np.maximum(np.ptp(points, axis=0), 1e-8)
    local = ((points - points.min(0)) / size - .5)[triangles]
    corner = np.arange(len(triangles))[:, None], np.arange(3)[None, :]
    uv = np.stack([local[corner + (u[:, None],)] * direction[:, None],
                   local[corner + (v[:, None],)]], axis=2) + .5
    if name == "parcel":
        # The lower half of the atlas bears the handling stamp.
        uv[:, :, 1] = .5 * (uv[:, :, 1] + (axis != 0)[:, None])
    return uv


def coordinates(prim, uv):
    st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), np.float32)))


def grain(rng, w, h, sx, sy=None):
    sy = sy or sx
    sample = rng.standard_normal((max(2, h // sy), max(2, w // sx)), dtype=np.float32)
    return np.asarray(Image.fromarray(sample).resize((w, h), Image.Resampling.BICUBIC))


def maps(out, name, color, rough, height):
    """Use sRGB reflectance and linear scalar and tangent-space channels."""
    dx, dy = np.gradient(height, axis=(1, 0))
    normal = np.stack([-dx, dy, np.ones_like(dx)], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    result = {}
    for suffix, value in (("diffuse_reflection_color", color),
                          ("specular_reflection_roughness", rough[..., None].repeat(3, axis=2)),
                          ("geometry_normal", .5 + .5 * normal)):
        path = out / f"{name}_{suffix}.png"
        Image.fromarray(np.clip(value * 255 + .5, 0, 255).astype(np.uint8)).save(path, compress_level=2)
        result[suffix + "_image"] = path
    return result


def wear(rng, w, h, count):
    picture = Image.new("L", (w, h))
    draw = ImageDraw.Draw(picture)
    for _ in range(count):
        u, v = rng.integers([w, h])
        length = rng.uniform(.005, .099) * w
        draw.line((u, v, u + length, v + length * rng.normal(0, .15)),
                  fill=int(rng.integers(40, 235)), width=int(rng.choice([1, 2, 4])))
    return np.asarray(picture, dtype=np.float32) / 255


def tooling(out, rng):
    # 300 x 88 mm die face. Subtle sink lines over ribs, round ejector
    # impressions and a narrow mould split below the lip, all in the shader.
    w, h = 4096, 1200
    y, x = np.ogrid[:h, :w]
    x, y = x.astype(np.float32) * 300 / w, y.astype(np.float32) * 88 / h
    skin = grain(rng, w, h, 2)
    swirl = grain(rng, w, h, 468, 136)
    sink = np.exp(-(((x - 11 + 15.5) % 31 - 15.5) / 2.2)**2)
    split = np.exp(-((y - 10.6) / .16)**2)
    edge = np.minimum(np.minimum(x, 300 - x), np.minimum(y, 88 - y))
    bevel = np.maximum(0, 1 - edge / 1.05)**2
    radius = np.hypot((x - 26.5 + 62) % 124 - 62, y - 59)
    pin = np.exp(-((radius - 4.15) / .19)**2)
    mark = np.clip((4.1 - radius) * 4, 0, 1)
    scratch = wear(rng, w, h, 175)
    shade = 1 + .023 * swirl + .033 * skin - .09 * pin - .05 * sink + .055 * split
    color = shade[..., None] * np.array([.076, .433, .469], np.float32)
    color += (.19 * scratch + .065 * bevel)[..., None]
    rough = .301 + .034 * swirl + .044 * skin - .063 * mark + .14 * scratch
    height = (.071 * skin - 1.15 * pin + .82 * split - .52 * sink
              - .5 * mark - 4.8 * bevel - .41 * scratch)
    return maps(out, "polypropylene", color, rough, height)


def steel(out, rng):
    w, h = 4096, 128
    satin = grain(rng, w, h, 95, 1)
    grainline = grain(rng, w, h, 16, 1)
    wipe = grain(rng, w, h, 550, 47)
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    shoulder = np.maximum(0, 1 - np.minimum(y, 1 - y) * 18)**2
    track = np.exp(-((y - .46) / .16)**4)
    value = 1 + .054 * satin + .041 * grainline + .034 * wipe + .13 * shoulder
    color = value[..., None] * np.array([.758, .79, .805], np.float32)
    return maps(out, "rail", color,
                .30 + .034 * satin + .033 * wipe - .085 * track - .065 * shoulder,
                .025 * grainline + .014 * satin - 2.3 * shoulder)


def cardboard(out, rng):
    w, h = 2048, 1224
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    flute = np.sin((x + .006 * y) * (2 * np.pi / 44))
    lint = grain(rng, w, h, 1)
    grainy = grain(rng, w, h, 7, 2)
    pulp = grain(rng, w, h, 111)
    edge = np.minimum(np.minimum(x, w - x), np.minimum(y, h - y))
    fold = np.exp(-edge / 16)
    shade = 1 + .014 * flute + .056 * lint + .046 * grainy + .013 * pulp - .083 * fold
    # Two inked handling arrows on kraft, fixed to the same die-cut panels.
    print_mask = Image.new("L", (w, h))
    draw = ImageDraw.Draw(print_mask)
    for u in (1634, 1745):
        draw.polygon([(u, 816), (u - 48, 895), (u + 48, 895)], fill=255)
        draw.rectangle((u - 16, 895, u + 16, 992), fill=255)
    draw.line((1564, 1017, 1810, 1017), fill=255, width=22)
    ink = np.asarray(print_mask, dtype=np.float32) / 255 * (.68 + .075 * grainy)
    shade = np.vstack([shade, shade * (1 - ink)])
    return maps(out, "kraft", shade[..., None] * np.array([.655, .474, .315], np.float32),
                np.tile(.67 + .053 * grainy + .056 * pulp, (2, 1)),
                np.tile(.20 * flute + .083 * lint - 6 * fold, (2, 1)))


def concrete(out, rng):
    # The whole 5.2 x 3.2 m slab, including an abraded exclusion line.
    w, h = 3328, 2048
    y, x = np.ogrid[:h, :w]
    x = (x.astype(np.float32) - w / 2) / 640
    y = (h / 2 - y.astype(np.float32)) / 640
    aggregate = grain(rng, w, h, 1)
    chips = grain(rng, w, h, 3)
    patches = grain(rng, w, h, 55)
    stain = grain(rng, w, h, 238)
    joint = np.minimum(np.abs((x + .406) % 1.31 - .655),
                       np.abs((y + .129) % 1.15 - .575))
    cut = np.clip(1.45 - joint * 470 + .085 * chips, 0, 1)
    dirt = np.exp(-joint / .012)
    track = np.hypot(x + .41, y - 1.57)
    scuff = np.exp(-((track - .978) / .019)**4) + np.exp(-((track - .868) / .027)**4)
    scuff *= np.clip(.42 + .22 * patches + .19 * chips, 0, 1)
    line = np.minimum(np.abs(y + .31), np.abs(x - .945))
    lane = (line < .016 + .0007 * chips) & (x < .961) & (y > -.326) & (y < 1.29)
    lane &= (chips + .4 * aggregate + .42 * patches > -1.49)
    shade = (1 + .036 * aggregate + .025 * chips + .037 * patches + .059 * stain
             - .18 * dirt - .51 * cut - .26 * scuff)
    color = shade[..., None] * np.array([.471, .492, .49], np.float32)
    color[lane] *= [1.92, 1.37, .32]
    rough = .389 + .058 * stain + .054 * patches + .067 * chips + .23 * cut - .087 * lane
    height = .046 * aggregate + .073 * chips + .12 * patches - 1.55 * cut + .19 * lane
    return maps(out, "concrete", color, rough, height)


def label(out):
    sheet = Image.new("RGB", (740, 520), (229, 229, 219))
    draw = ImageDraw.Draw(sheet)
    ink = (35, 43, 47)
    # The original raised barcode occupies the middle left of this stock.
    draw.rectangle((28, 22, 710, 98), fill=ink)
    draw.text((47, 29), "R  04    /    23", font=ImageFont.load_default(53), fill="white")
    draw.text((42, 389), "0865  356    009184", font=ImageFont.load_default(41), fill=ink)
    draw.line((28, 449, 710, 449), fill=ink, width=4)
    draw.text((45, 463), "RETURN             01 / 01               05 K", font=ImageFont.load_default(27), fill=ink)
    for n in range(4):
        draw.rectangle((605, 138 + 65 * n, 670, 165 + 65 * n), fill=ink)
    path = out / "routing.png"
    sheet.save(path)
    return dict(diffuse_reflection_color_image=path)


def enamel(out, rng):
    w, h = 1024, 1024
    fine = grain(rng, w, h, 2)
    patch = grain(rng, w, h, 87)
    scuff = wear(rng, w, h, 86)
    level = 1 + .009 * fine + .012 * patch - .095 * scuff
    return maps(out, "enamel", level[..., None] * np.array([.823, .832, .831], np.float32),
                .29 + .024 * patch + .036 * fine + .25 * scuff, .031 * fine - .18 * scuff)


def moulding(out, rng, name, rgb, width, height, border):
    """Rounded highlight along an existing part's perimeter, no displacement."""
    y, x = np.ogrid[:height, :width]
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    fine = grain(rng, width, height, 2)
    oil = grain(rng, width, height, max(8, min(width, height) // 4))
    edge = np.minimum(np.minimum(x, width - x), np.minimum(y, height - y))
    roll = np.clip(1 - edge / border, 0, 1)**2
    nicks = wear(rng, width, height, 120)
    level = 1 + .028 * fine + .018 * oil + .10 * roll
    rough = .269 + .032 * fine + .037 * oil + .062 * nicks - .045 * roll
    relief = .047 * fine - .38 * border * roll - .41 * nicks
    if name == "trigger":
        # Fine grip ridges, with a burnished patch where the pads push.
        r = np.hypot((x / width - .48) * 1.3, y / height - .46)
        polished = np.exp(-((r / .32)**4))
        grip = np.clip((edge - 91) / 6, 0, 1)
        ridge = (np.sin(y * (2 * np.pi / 47)) + 1) * .5 * grip
        relief += 2.8 * ridge
        level -= .079 * ridge + .041 * polished
        rough -= .075 * polished
    color = level[..., None] * np.array(rgb, np.float32) + (.138 * nicks)[..., None]
    return maps(out, name, color, rough, relief)


def bearing(out, rng):
    y, x = np.ogrid[:512, :512]
    r = np.hypot(x - 256, y - 256).astype(np.float32)
    turning = np.sin(r * 1.8)
    groove = np.exp(-((r - 207) / 6)**2) + np.exp(-((r - 81) / 4)**2)
    abrasion = grain(rng, 512, 512, 2)
    level = 1 + .049 * turning + .029 * abrasion - .46 * groove - .22 * (r < 79)
    return maps(out, "hub", level[..., None] * np.array([.72, .75, .76], np.float32),
                .292 + .041 * abrasion + .081 * groove, .038 * turning - 4 * groove)


def sealing_tape(out, rng):
    w, h = 256, 1440
    curl = grain(rng, w, h, 11, 135)
    lines = grain(rng, w, h, 2, 65)
    # The carton flaps meet along the long axis of the tape.
    seam = np.exp(-((np.arange(w, dtype=np.float32)[None, :] - 128) / 4)**2)
    color = (1 + .021 * curl + .02 * lines - .18 * seam)[..., None]
    return maps(out, "seal", color * np.array([.767, .584, .351], np.float32),
                .231 + .054 * curl + .031 * lines, .39 * curl + .078 * lines - .83 * seam)
