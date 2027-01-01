"""Object-space finishes for the E617 repair bench, generated beside its USD."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .model import HANDLE


def maps(folder):
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(617)

    def save(name, values):
        Image.fromarray(np.clip(values + 0.5, 0, 255).astype("uint8")).save(
            folder / (name + ".png"), compress_level=2
        )

    def grain(rows, cols):
        a = rng.standard_normal((rows, cols), dtype="f")
        return np.asarray(Image.fromarray(a).resize((w, h), Image.Resampling.BICUBIC))

    def finish(name, base, colour, relief, rough):
        save(name, np.asarray(base, "f") + colour[..., None])
        save(name + "_r", 255 * rough)
        dy, dx = np.gradient(relief)
        save(name + "_n", 127.5 * (1 + np.stack([-dx, -dy, np.ones_like(dx)], -1)))

    # One continuous laminated beech worktop. Staves run along the 1.88 m edge.
    h, w = 2048, 2560
    y, x = np.mgrid[:h, :w].astype("f")
    band = (y // 96).astype(int)
    offset = rng.uniform(0, 20, 22).astype("f")[band]
    phase = y + grain(16, 8) * 3.8 + grain(72, 24) * 0.67 + offset * 4
    rings = np.sin(phase * 0.41 + 1.4 * np.sin(phase * 0.095))
    pores = grain(h, 160)
    seam = y % 96 < 1.3
    scuff = Image.new("L", (w, h))
    pen = ImageDraw.Draw(scuff)
    for i, j in rng.integers([0, 0], [w, h], (2300, 2)):
        a, b = rng.normal(0, 13, 2)
        pen.line((i, j, i + a, j + b), int(rng.uniform(18, 120)))
    for i, j in [(510, 1410), (1965, 870)]:
        pen.arc((i, j, i + 107, j + 105), 45, 320, 82, 3)
    marks = np.asarray(scuff, "f") / 255
    colour = (pores * 4 + rings * 3 + offset - 11 + grain(95, 40) * 3
              + grain(h, w) * 2 - seam * 31 - marks * 42)
    finish("desk", [143, 110, 81], colour, pores * 0.042 - marks * 0.19 - seam * 0.13,
           0.41 + 0.025 * pores + 0.18 * marks + 0.035 * grain(16, 7))

    # Twill cover with bias binding, a stitched hem and a metric scale along its edge.
    h, w = 1536, 2048
    y, x = np.mgrid[:h, :w].astype("f")
    edge = np.minimum.reduce([x, w - 1 - x, y, h - 1 - y])
    weave = np.sin((x + y) * 1.31) * np.cos((x - y) * 0.41)
    thread = (abs(edge - 19) <= 1) & ((x + y) % 11 < 7)
    seam = np.exp(-abs(edge - 25) * 0.31)
    fold = np.exp(-abs(x - 1000 - y * 0.06) * 0.045)
    cloth = (grain(h, w) * 5 + grain(24, 33) * 3.1 + 8 * weave - 22 * (edge < 16)
             - 23 * seam + 51 * thread - 12 * fold + 4 * grain(7, 11))
    finish("cloth", [48, 88, 98], cloth, 0.14 * weave + 0.16 * thread - 0.32 * seam,
           0.78 + grain(16, 18) * 0.034)
    cloth = Image.open(folder / "cloth.png")
    pen = ImageDraw.Draw(cloth)
    ink = (158, 179, 173)
    for n in range(131):
        i = 64 + n * 14.7
        pen.line((i, h - 38, i, h - (61 if n % 2 == 0 else 49)), ink, 2)
        if n % 10 == 0:
            pen.text((i, h - 67), str(n // 2), ink, ImageFont.load_default(16), "mb")
    for i in (80, w - 184):
        pen.rectangle((i, 74, i + 100, 110), (176, 99, 49))
        pen.text((i + 10, 81), "ESD   /   04", "#ede2c8", ImageFont.load_default(16))
    cloth.save(folder / "cloth.png")

    h, w = 1024, 1344
    y, x = np.mgrid[:h, :w].astype("f")
    edge = np.minimum.reduce([x, w - 1 - x, y, h - 1 - y])
    pits = grain(h, w)
    foam = pits * 5 + 1.8 * grain(54, 82) + 11 * np.exp(-edge / 11)
    finish("pad", [54, 70, 74], foam, pits * 0.10, 0.81 + 0.044 * pits)

    # Fine mould texture, rubbed edges and finger oils around the connectors.
    h, w = 1720, 4096
    y, x = np.mgrid[:h, :w].astype("f")
    grit = grain(h, w)
    rubbed = np.exp(-np.minimum.reduce([x, w - 1 - x, y, h - 1 - y]) / 11)
    oil = np.zeros_like(x)
    for i, j in [(330, 790), (3710, 872), (3500, 1080), (1321, 517), (424, 813)]:
        r = np.hypot((x - i) / 60, (y - j + 0.35 * (x - i)) / 83)
        oil += np.exp(-r * r) * (0.75 + 0.25 * np.cos(91 * r))
    finish("shell", [51, 53, 56], grit * 4 + 9 * rubbed + 2 * grain(8, 16) - 4 * oil,
           grit * 0.074, 0.47 - 0.14 * oil - 0.09 * rubbed + 0.04 * grit)
    shell = Image.open(folder / "shell.png")
    pen = ImageDraw.Draw(shell)
    for i, label in enumerate(("IN 1", "IN 2", "USB")):
        pen.text((3358 + 164 * i, 849), label, "#b8b9b4", ImageFont.load_default(33), "mm")
    pen.line((3275, 807, 3760, 807), "#878889", 3)
    shell.save(folder / "shell.png")

    sticker = Image.new("RGB", (744, 346), "#c1c1b8")
    pen = ImageDraw.Draw(sticker)
    pen.rectangle((8, 8, 735, 337), outline="#48484a", width=4)
    pen.text((26, 20), "LED     /     16 : 9       MODEL    E617", "#282928", ImageFont.load_default(38))
    pen.line((28, 83, 712, 83), "#444545", 4)
    pen.multiline_text((28, 96), "DC  19 V    2.1 A       40 W\nDISCONNECT POWER BEFORE SERVICE",
                       "#383838", ImageFont.load_default(26))
    for i in rng.integers(28, 508, 135):
        pen.line((i, 187, i, 262), "#272828", int(rng.integers(2, 5)))
    pen.text((28, 274), "S/N    24 - 19    0096384", "#222222", ImageFont.load_default(32))
    sticker.save(folder / "plate.png")

    # Static blue interference bands on a powered LCD. All light comes from
    # the artwork and actual room reflections, including during both carries.
    h, w = 1152, 2048
    y, x = np.mgrid[:h, :w].astype("f")
    x /= w
    y /= h
    image = np.full((h, w, 3), [5, 14, 33], "f")
    for k, colour in enumerate([(17, 89, 162), (57, 48, 114), (21, 63, 116)]):
        v = y - 0.5 - 0.22 * np.sin(4.9 * x + 0.72 * k) - (k - 1) * 0.14
        wave = np.exp(-abs(v) * (8 + 4 * k)) * (0.5 + 0.5 * np.cos(3 * x - 1.7))
        wave *= 1 + 0.085 * np.exp(-40 * abs(v)) * np.cos(270 * v)
        image += wave[..., None] * np.array(colour, "f")
    save("display", image + grain(h, w)[..., None] * 1.6)
    save("display_r", 255 * (0.192 + grain(17, 35) * 0.017 + grain(65, 7) * 0.008))

    # Machining on the 70 x 44 mm seats. Both are stamped from the same stock.
    h, w = 704, 1120
    y, x = np.mgrid[:h, :w].astype("f")
    r = np.hypot(x - 560, y - 352)
    edge = np.minimum.reduce([x, w - 1 - x, y, h - 1 - y])
    worn = np.exp(-abs(r - 146) / 9) + np.exp(-edge / 9)
    machining = grain(h, 9) + 0.5 * grain(h, w)
    finish("seat", [75, 82, 87], 4.5 * machining + 23 * worn + 4 * grain(10, 10),
           0.08 * machining + 0.4 * worn, 0.456 + 0.033 * machining - 0.12 * worn)
    seat = Image.open(folder / "seat.png")
    pen = ImageDraw.Draw(seat)
    pen.rounded_rectangle((28, 25, 1091, 679), 17, outline="#333537", width=5)
    pen.text((698, 546), "M6   /   1.5", "#26282b", ImageFont.load_default(46))
    pen.arc((389, 181, 731, 523), 0, 356, "#616468", 5)
    seat.save(folder / "seat.png")

    for name, size, colour, ink, label, font in [
        ("stamp", (240, 160), "#b9ae84", "#372f24", "QC\n07", 54),
        ("drive", (520, 140), "#b74222", "#f0d1ab", "7.2 V   |   Li-ion", 59),
        ("socket", (260, 100), "#191d21", "#c6a772", "", 16),
    ]:
        img = Image.new("RGB", size, colour)
        pen = ImageDraw.Draw(img)
        pen.rounded_rectangle((6, 6, size[0] - 7, size[1] - 7), 8, outline=ink, width=3)
        pen.multiline_text((size[0] / 2, size[1] / 2), label, ink, ImageFont.load_default(font),
                           anchor="mm", align="center")
        if name == "socket":
            pen.rectangle((28, 42, 232, 61), "#525661")
            for i in range(14):
                pen.rectangle((34 + i * 14, 43, 40 + i * 14, 51), ink)
        img.save(folder / (name + ".png"))

    # Stipple and alternating injection-moulded ribs on the rubber tool grip.
    h, w = 1024, 1024
    y, x = np.mgrid[:h, :w].astype("f")
    ribs = np.cos((x + 0.35 * y) * (2 * np.pi / 30)) ** 7
    texture = grain(h, w)
    finish("grip", [59, 73, 77], 5 * texture + 4 * ribs, texture * 0.12 + ribs * 0.21,
           0.54 + 0.04 * texture - 0.045 * ribs)

    for name, title, info, accent in [
        ("batch", "PARTS    /    B-16", "CONNECTOR     ASSY     02", "#414d53"),
        ("seal", "SERVICE", "INSPECTED     07", "#a35b20"),
        ("bottle", "CLEANER", "CONTACT    /    120 ml", "#274668"),
    ]:
        img = Image.new("RGB", (720, 360), "#d4cbb1")
        pen = ImageDraw.Draw(img)
        pen.rectangle((0, 0, 720, 95), accent)
        pen.text((32, 18), title, "#eae6d8", ImageFont.load_default(58))
        pen.text((32, 126), info, "#373735", ImageFont.load_default(34))
        for j in range(5):
            pen.line((32, 211 + 21 * j, rng.integers(250, 400), 211 + 21 * j), "#696862", 6)
        for i in rng.integers(470, 675, 57):
            pen.line((i, 209, i, 310), "#383939", int(rng.integers(2, 5)))
        img.save(folder / (name + ".png"))


def coordinates(name, v, faces):
    """Project onto existing link-local faces without touching mesh topology."""
    x, y, z = v.T
    if name == "grip":
        tri = v[faces]
        axes = abs(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])).argmax(axis=1)
        u, t = (axes + 1) % 3, (axes + 2) % 3
        return np.take_along_axis(tri, np.c_[u, t][:, None, :], axis=2) / 0.064
    if name == "seat":
        uv = np.c_[(x - np.sign(x) * 0.108) / 0.07, (y + 0.124) / 0.044]
    elif name == "stamp":
        uv = np.c_[(x - np.sign(x) * 0.108 + 0.022) / 0.012, (y + 0.111) / 0.008]
    elif name == "drive":
        uv = np.c_[-np.sign(y) * (x + 0.014) / 0.026, (z - HANDLE) / 0.007]
    elif name == "socket":
        uv = np.c_[(x - np.round(x / 0.02) * 0.02) / 0.013, (y - 0.031) / 0.005]
    elif name == "bottle":
        # Two repeats around the cleaner bottle. Unwrap the rear seam per triangle.
        u = np.arctan2(y - 0.226, x - 0.552) / np.pi
        u = u[faces]
        u += (np.ptp(u, axis=1) > 1)[:, None] * (u < 0) * 2
        return np.stack([u, ((z / 0.133 - 0.56) / 0.39 + 0.5)[faces]], -1)
    else:
        uv = (v[:, :2] - v[:, :2].mean(axis=0)) / np.ptp(v[:, :2], axis=0)
    return np.clip(uv + 0.5, 0.001, 0.999)
