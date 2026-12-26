"""Ink, scored folds and fibre detail for the top panel, in local millimetres."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, UsdShade

from litchisim.render.ovrtx.film import write_mesh

SCALE = 4
PAPER = (179, 146, 104)
INK = (57, 46, 34)
FADED = (94, 76, 52)
RED = (136, 43, 60)


def xy(u, v):
    return round((u + 302) * SCALE), round((226 - v) * SCALE)


def artwork(rng):
    im = Image.new("RGB", (604 * SCALE, 452 * SCALE), PAPER)
    draw = ImageDraw.Draw(im)

    def line(points, width=0.65, color=INK):
        draw.line([xy(*q) for q in points], color, round(SCALE * width), joint="curve")

    def label(u, v, text, h=5, color=INK, anchor="lm", heavy=0):
        font = ImageFont.load_default(size=round(h * SCALE))
        draw.text(
            xy(u, v), text, fill=color, font=font, anchor=anchor, stroke_width=heavy
        )

    def box(u, v, w, h):
        return (*xy(u - w / 2, v + h / 2), *xy(u + w / 2, v - h / 2))

    # Handling symbols to the left of the flap cut.
    for x, tag in zip(
        [-267, -226, -148, -110], ["UP", "GLASS", "DRY", "COLD"], strict=True
    ):
        y = 76
        draw.rounded_rectangle(box(x, y, 30, 34), 7, fill=INK)
        label(x, y - 12, tag, 4.5, PAPER, "mm")
        line([(x - 14, y - 8), (x + 14, y - 8)], 0.5, PAPER)
        if tag == "UP":
            for u in (x - 4, x + 4):
                line([(u, y - 5), (u, y + 12)], 1.9, PAPER)
                line([(u - 3, y + 8), (u, y + 12), (u + 3, y + 8)], 1.8, PAPER)
            line([(x - 9, y - 5), (x + 9, y - 5)], 1.6, PAPER)
        elif tag == "GLASS":
            draw.pieslice(box(x, y + 9, 13, 15), 0, 180, fill=PAPER)
            draw.rectangle(box(x, y + 11, 13, 5), fill=PAPER)
            line([(x, y + 4), (x, y - 5)], 1.7, PAPER)
            line([(x - 4, y - 5), (x + 4, y - 5)], 1.7, PAPER)
        elif tag == "DRY":
            draw.pieslice(box(x, y + 2, 22, 16), 180, 360, fill=PAPER)
            line([(x, y + 12), (x, y - 5), (x - 4, y - 5), (x - 4, y - 3)], 1.25, PAPER)
            for u in [x - 7, x + 6]:
                line([(u + 2, y + 14), (u, y + 11)], 1, PAPER)
        else:
            for a in np.arange(6) * np.pi / 3:
                z = complex(x, y + 4)
                t = np.exp(1j * a)
                for part in [[0, 10], [8 + 3j, 5, 8 - 3j]]:
                    line(
                        [(p.real, p.imag) for p in z + np.asarray(part) * t],
                        1.15,
                        PAPER,
                    )

    # Packed-goods information, stock label and a worn inspection mark.
    for i, txt in enumerate(
        [
            "FROZEN FRUIT     /     WHOLE LYCHEES",
            "GRADE A    -    HARVEST 06",
            "Store at or below -18 C.",
            "Do not refreeze after thawing.",
            "Keep dry and out of direct sunlight.",
            "Packed and inspected on line 04.",
            "Carton no. 144  /  Product of the orchard",
            "Trace code    08  02016  14",
            "Gross weight printed on inner bag.",
            "Batch verified by quality control.",
        ]
    ):
        label(-282, 34 - i * 8, txt, 4.65, FADED)
    draw.rectangle(box(-149, -75, 104, 42), outline=FADED, width=2)
    for i, txt in enumerate(
        ["INSPECTION RECORD", "DATE", "GRADE", "LOT", "LINE", "SHIFT"]
    ):
        yy = -58 - i * 6.6
        label(-197, yy, txt, 4.15, FADED)
        if i:
            label(-137, yy, ["", "06.14", "A", "144", "4", "B"][i], 4.2, FADED)
            line([(-201, yy + 3.3), (-97, yy + 3.3)], 0.3, FADED)
    line([(-143, -60), (-143, -96)], 0.36, FADED)
    x = -283
    while x < -211:
        w = rng.integers(1, 6) / 4
        draw.rectangle(box(x, -75, w, 19), fill=FADED)
        x += w + rng.integers(1, 6) / 4
    label(-281, -88, "8   082016   144016", 4.5, FADED)
    draw.rectangle(box(-182, -85, 43, 30), fill=(234, 224, 204))
    label(-182, -85, "QC   14", 5.5, (199, 187, 160), "mm")
    label(-238, -167, "SW 20260309", 10, FADED)
    draw.rounded_rectangle(box(92, 155, 135, 25), 47, outline=FADED, width=3)
    label(92, 155, "-18°C   KEEP FROZEN", 11, FADED, "mm")
    for r, c in [(24, INK), (21, PAPER), (20, (148, 103, 40)), (15, INK), (14, PAPER)]:
        draw.ellipse(box(-3, 68, 2 * r, 2 * r), fill=c)
    draw.rectangle(box(-3, 68, 52, 13), fill=INK)
    label(-3, 68, "SELECT", 10, PAPER, "mm", 1)
    label(-3, 58, "E 144", 4.5, INK, "mm")

    # Two-tone orchard engraving. The fruit, leaf veins and branch are
    # original shapes so the print remains legible from the side camera.
    line([(2, -14), (21, -46), (31, -68), (45, -91), (92, -131)], 3.5)
    for u, v, a, length in [
        (19, -48, -2.18, 99),
        (27, -61, -1.67, 95),
        (47, -92, -1.35, 64),
        (47, -91, -0.05, 69),
        (76, -117, 0.54, 55),
    ]:
        root = complex(u, v)
        axis = np.exp(1j * a) * length

        def point(t, off=0, root=root, axis=axis):
            q = root + axis * (t + 1j * (0.13 * np.sin(t * 2.95) + off))
            return q.real, q.imag

        ts = np.linspace(0, 1, 41)
        for side in [-1, 1]:
            line([point(t, side * 0.137 * np.sin(np.pi * t)) for t in ts], 1.2)
            for t in np.arange(0.04, 0.86, 0.075):
                line(
                    [
                        point(t),
                        point(t + 0.11, side * 0.133 * np.sin(np.pi * (t + 0.11))),
                    ],
                    0.5,
                    FADED,
                )
        line([point(t) for t in ts], 1.4)
    for u, v, r in [(-12, -24, 30), (38, -26, 31), (8, -45, 27)]:
        draw.ellipse(box(u, v, 2 * r, 2 * r), fill=RED, outline=INK, width=6)
        for a, b in rng.uniform(-1, 1, (275, 2)):
            if a * a + b * b < 0.86 and rng.random() < 0.6 + 0.28 * (b - a):
                x, y = u + a * r, v + b * r
                line(
                    [(x - 1.3, y), (x, y + 1.1), (x + 1.3, y)],
                    0.68,
                    PAPER if b > a else INK,
                )
    label(77, -10, "LITCHI  1/4", 24, INK, "lm", 2)
    label(79, -27, "F R O Z E N     F R U I T     /     F I N E   C U T", 6.4)
    label(163, -88, "PRODUCT CODE    /    NET  2 kg", 5.2, FADED)
    label(163, -99, "4-BCX-8", 11, INK, "lm", 1)
    label(171, 57, "ORCHARD", 8, INK, "mm", 1)
    label(171, 49, "COLD STORAGE", 5, INK, "mm")
    for r in [15, 9]:
        draw.arc(box(171, 67, 2 * r, 2 * r), 180, 360, fill=INK, width=4)
    return im


def maps(folder, rng):
    albedo = np.asarray(artwork(rng), dtype="f")
    h, w = albedo.shape[:2]
    y, x = np.ogrid[:h, :w]
    x = x.astype("f") / SCALE - 302
    y = 226 - y.astype("f") / SCALE

    def grain(cols, rows):
        field = rng.standard_normal((rows, cols), dtype="f")
        return np.asarray(
            Image.fromarray(field).resize((w, h), Image.Resampling.BICUBIC)
        )

    # Broken ink, stray fibres and the shallow ribbing of the face liner.
    fine = rng.standard_normal((h, w), dtype="f")
    fibre = grain(420, 1300)
    pulp = grain(154, 98)
    wear = grain(35, 30)
    damage = np.clip((pulp * 0.54 + wear * 0.4 + fibre * 0.12 - 1.04), 0, 1)
    faded = np.clip(0.09 + fine * 0.15 + wear * 0.07 + damage * 0.75, 0, 0.92)
    albedo += (np.array(PAPER, dtype="f") - albedo) * faded[:, :, None]
    ribs = np.cos(x * 0.94 + wear * 0.12)
    albedo += (
        fine * 5.6 + fibre * 4.5 + pulp * 2.7 + wear * 4.3 + ribs * 1.5 - 34 * damage
    )[:, :, None]
    relief = fine * 0.04 + fibre * 0.06 + pulp * 0.08 + wear * 0.42 + ribs * 0.14

    # A dark score with a compressed ridge on either side. The narrow
    # slits on the two flaps fall on the same die line.
    cut = x + 65 + fibre * 0.18 + pulp * 0.2 + wear * 0.45
    for dist in [abs(y) - 107 + 0.35 * wear + 0.13 * pulp, cut]:
        edge = np.exp(-np.square(dist / 1.32))
        lip = np.exp(-np.square((dist - 1.65) / 1.04))
        relief += 0.58 * lip - 1.15 * edge
        albedo += (lip * 16 - edge * 35)[:, :, None]
    slits = (np.abs(y) > 107) & (np.abs(cut) < (1.8 + 0.007 * (226 - abs(y))))
    albedo[slits] = (37, 25, 17)
    relief[slits] -= 2
    dy, dx = np.gradient(relief)
    normal = np.stack([-dx, dy, np.ones_like(dx)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    for filename, values in [("paper", albedo), ("relief", 127.5 * (normal + 1))]:
        Image.fromarray(np.clip(values, 0, 255).astype("uint8")).save(
            folder / (filename + ".png"), compress_level=2
        )


def print_lid(s, rng):
    folder = Path(s.s.GetRootLayer().realPath).parent / "carton_textures"
    folder.mkdir(exist_ok=True)
    maps(folder, rng)
    path = "/World/Looks/Kraft"
    ty = Sdf.ValueTypeNames
    mat = UsdShade.Material.Define(s.s, path)
    shader = UsdShade.Shader.Define(s.s, path + "/Print")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", ty.Float).Set(0.76)
    uv = UsdShade.Shader.Define(s.s, path + "/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", ty.Token).Set("st")
    uv.CreateOutput("result", ty.Float2)
    for filename, param, kind in [
        ("paper", "diffuseColor", ty.Color3f),
        ("relief", "normal", ty.Normal3f),
    ]:
        tex = UsdShade.Shader.Define(s.s, path + "/" + filename)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", ty.Asset).Set(
            Sdf.AssetPath(f"./{folder.name}/{filename}.png")
        )
        tex.CreateInput("st", ty.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        tex.CreateInput("sourceColorSpace", ty.Token).Set(
            "raw" if param == "normal" else "sRGB"
        )
        if param == "normal":
            tex.CreateInput("scale", ty.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput("bias", ty.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        tex.CreateOutput("rgb", ty.Float3)
        shader.CreateInput(param, kind).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype="f")
    vertices = np.c_[(uv - 0.5) * [0.604, 0.452], np.full(4, 0.00005)]
    write_mesh(
        s.s,
        s.parent + "/Face",
        vertices,
        [[0, 1, 2], [0, 2, 3]],
        np.tile([0, 0, 1], (4, 1)),
        uv,
        mat,
    )

    # Thin factory sealing strip on the top blank, bonded to the paper.
    # Only the separate round braid in the replay is a load-bearing cord.
    x = np.linspace(-0.302, 0.302, 34)
    y = (
        0.031
        - 0.064 * x
        - 0.005 * np.maximum(0, 1 - abs(x / 0.18))
        + 0.0005 * np.sin(33 * x)
    )
    edge = np.array([-0.004, -0.0035, -0.0015, 0.0005, 0.002, 0.0036, 0.004])
    z = np.array([0.00010, 0.00029, 0.00033, 0.0003, 0.0004, 0.00032, 0.0001])
    v = np.stack(
        np.broadcast_arrays(
            x[:, None],
            y[:, None] + edge,
            z[None, :] + 0.000045 * np.sin(135 * x[:, None]),
        ),
        axis=2,
    )
    k = np.arange(len(x) - 1)[:, None] * len(edge)
    for i, c in enumerate(
        [
            (0.34, 0.32, 0.26),
            (0.79, 0.78, 0.72),
            (0.94, 0.92, 0.84),
            (0.72, 0.71, 0.67),
            (0.88, 0.87, 0.80),
            (0.49, 0.46, 0.41),
        ]
    ):
        tri = (
            k
            + i
            + np.array([[0, len(edge), 1], [1, len(edge), len(edge) + 1]])[:, None]
        )
        s.mesh(v.reshape(-1, 3), tri.reshape(-1, 3), c, "")
