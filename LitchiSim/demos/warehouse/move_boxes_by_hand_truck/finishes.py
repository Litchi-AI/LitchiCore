"""Generate print, creases and wear in fixed local UV space. Heights affect normals only."""
import cv2
import numpy as np
from PIL import Image, ImageDraw


def grain(rng, n, step, stretch=1):
    field = rng.standard_normal((max(2, n // step), max(2, n // (step * stretch))), dtype=np.float32)
    return cv2.resize(field, (n, n), interpolation=cv2.INTER_CUBIC)


def maps(out, name, rgb, roughness, height):
    """Store sRGB paper/paint, a linear scalar and a tangent normal, without displacement."""
    dy, dx = np.gradient(height)
    length = np.sqrt(1 + dx * dx + dy * dy)
    normal = np.stack((-dx / length, dy / length, 1 / length), axis=-1)
    result = {}
    for channel, values in (("diffuse_reflection_color", rgb), ("specular_reflection_roughness", roughness),
                            ("geometry_normal", (normal + 1) * .5)):
        path = out / f"{name}_{channel}.png"
        Image.fromarray((values * 255 + .5).clip(0, 255).astype("uint8")).save(path, compress_level=2)
        result[channel + "_image"] = path
    return result


def handling_marks(n, large):
    """Faded, one-colour flexographic print on the long face."""
    image = Image.new("L", (n, n))
    draw = ImageDraw.Draw(image)
    ink = 220
    x = 154 if large else 1470
    draw.rounded_rectangle((x, 1430, x + 354, 1784), 26, outline=ink, width=14)
    draw.line((x + 58, 1722, x + 296, 1722), ink, 19)
    for c in (x + 114, x + 238):
        draw.rectangle((c - 15, 1558, c + 15, 1690), ink)
        draw.polygon(((c, 1481), (c - 54, 1574), (c + 54, 1574)), ink)
    stamp = np.asarray(image).copy()
    origin = (1375 if large else 172, 1712)
    cv2.putText(stamp, "BX  26/31" if large else "BX  24/28", origin, cv2.FONT_HERSHEY_SIMPLEX,
                2.7, 205, 6, cv2.LINE_AA)
    return stamp.astype(np.float32) / 255


def kraft(out, root, name):
    n = 2048
    large = name.startswith("lower")
    rng = np.random.default_rng(36 + sum(map(ord, name)))
    y, x = np.ogrid[:n, :n]
    x, y = x.astype(np.float32), y.astype(np.float32)
    fine = grain(rng, n, 1)
    fibre = grain(rng, n, 2, 3)
    cloud = grain(rng, n, 85)
    edge = np.minimum(np.minimum(x, n - x), np.minimum(y, n - y))
    fold = np.exp(-((edge - 16 - cloud * 1.7) / 6) ** 2)
    corner = np.exp(-edge / 10)
    flute = np.sin(x * (.12 if large else .11) + .4 * cloud)
    tone = .027 * fine + .017 * fibre + .006 * cloud + .009 * flute - .178 * fold + .16 * corner
    # Compressed fibres along the folded flaps and short diagonal corner creases.
    band = np.minimum(abs(y - 59), abs(n - y - 64)) + cloud
    score = np.exp(-(band / 3.3) ** 2)
    diagonal = np.exp(-((y + x * .65 - 153 + cloud * 2) / 5) ** 2)
    tone -= .132 * score + .081 * diagonal
    height = -1.5 * score - 1.9 * diagonal + .085 * fine + .09 * fibre - 2.8 * fold - 5 * corner + .48 * flute
    base = np.array([.707, .523, .337] if large else [.795, .626, .42], np.float32)
    rgb = tone[:, :, None] + base
    rough = .74 + .038 * fibre + .033 * cloud
    if name.endswith("_top"):
        # Keep the native shipping artwork, including the two individual barcodes.
        stock = Image.open(root / "assets" / (name + "_albedo.png")).convert("RGB")
        label = np.asarray(stock.resize((n, n), Image.Resampling.BICUBIC), np.float32) / 255
        mark = (label[:, :, 0] > .83) | (label[:, :, 0] < .48)
        tape = np.abs(y - n / 2) < n * .09
        seam = np.abs(y - n / 2) < 4
    elif name.endswith("_face"):
        ink = handling_marks(n, large) * np.clip(1.06 + fibre * .12, 0, 1)
        rgb *= 1 - .86 * ink[:, :, None]
        return maps(out, name, rgb, rough, height)
    else:
        tape = (np.abs(x - n / 2) < 174) & ((y < 428 + .046 * (x - n / 2) + fibre) | (y > 1795 + fibre))
        seam = (np.abs(x - n / 2) < 4) & tape
    rgb *= 1 - tape[:, :, None] * np.array([.15, .25, .33], np.float32)
    rgb -= .16 * seam[:, :, None]
    height = np.where(tape, height * .27 + .75 + .24 * cloud, height) - 1.1 * seam
    rough = np.where(tape, .28 + .028 * cloud + .022 * fibre, rough)
    if name.endswith("_top"):
        rgb[mark] = label[mark] * .972 + tone[mark, None] * .22
        rough[mark] = .57
        height[mark] = .87
    return maps(out, name, rgb, rough, height)


def concrete(out):
    n = 4096
    rng = np.random.default_rng(821)
    y, x = np.ogrid[:n, :n]
    x, y = (x.astype(np.float32) / n - .5) * 6.8, (.5 - y.astype(np.float32) / n) * 5.6
    aggregate = grain(rng, n, 1)
    mottling = grain(rng, n, 12) * .52 + grain(rng, n, 60) * .7 + grain(rng, n, 250) * .76
    joint = np.minimum(abs(abs(x) - 1.37), abs(y + 1.46))
    cut = np.exp(-((joint / .004) ** 2))
    dirt = grain(rng, n, 4)
    rub = np.zeros((n, n), np.float32)
    for _ in range(130):
        start = rng.integers(200, n - 200, 2)
        end = start + rng.integers((-380, -61), (510, 67))
        cv2.line(rub, start, end, float(rng.uniform(-.078, .022)), int(rng.choice([1, 1, 3, 12])))
    rub = cv2.GaussianBlur(rub, (7, 7), 1.1) * (1 + .35 * dirt)
    tone = .021 * mottling + .024 * aggregate + .009 * dirt - .168 * cut + rub
    rgb = np.array([.557, .552, .526], np.float32) + tone[:, :, None]
    paint = (abs(abs(y) - 1.073) < .029) & (abs(x) < 2.69)
    mask = paint * (.82 + .09 * dirt + .12 * aggregate + .08 * mottling).clip(0, 1)
    rgb += mask[:, :, None] * np.array([.324, .082, -.37], np.float32)
    rough = .414 + .047 * mottling - .065 * mask + .05 * dirt + rub
    height = .04 * aggregate + .066 * dirt + .15 * mottling - 1.74 * cut + .24 * mask
    return maps(out, "slab", rgb, rough, height)


def wheel(out):
    """One atlas for both sidewalls (lower UV half) and unwrapped tread (upper half)."""
    rng = np.random.default_rng(43)
    n = 2048
    y, x = np.ogrid[:n, :n]
    x, y = (x.astype(np.float32) + .5) / n, (y.astype(np.float32) + .5) / n
    grit = grain(rng, n, 1)
    bloom = grain(rng, n, 37)
    radius = np.hypot((x - .5) / .24, (y - .75) / .24)
    rib = np.exp(-((radius - .87) / .011) ** 2) + np.exp(-((radius - .615) / .014) ** 2)
    lip = np.exp(-((radius - .996) / .025) ** 2)
    side = .157 + .061 * rib - .045 * lip
    across = (y - .25) / .22
    groove = np.abs(((x * 49 + .47 * abs(across)) % 1) - .5)
    slot = np.clip((.115 - groove) * 23, 0, 1)
    tread = .194 - .092 * slot + .031 * np.cos(1.73 * across)
    wall = y > .5
    tone = np.where(wall, side, tread) + grit * .018 + bloom * .017
    height = np.where(wall, 1.8 * rib - 4 * lip, -2.7 * slot) + grit * .07
    rgb = tone[:, :, None] * np.array([.985, 1., 1.024], np.float32)
    return maps(out, "wheel", rgb, .58 + bloom * .052 - .09 * rib, height)


def hub(out):
    n = 1024
    rng = np.random.default_rng(109)
    y, x = np.ogrid[:n, :n]
    x, y = (x.astype(np.float32) + .5) * 2 / n - 1, (y.astype(np.float32) + .5) * 2 / n - 1
    radius = np.hypot(x, y)
    angle = np.arctan2(y, x)
    rim = np.exp(-((radius - .88) / .038) ** 2)
    stamp = np.exp(-((radius - .69) / .03) ** 2) + np.exp(-((radius - .306) / .018) ** 2)
    punch = np.hypot(radius - .495, ((angle + np.pi / 3) % (np.pi / 3) - np.pi / 6) * .49)
    pits = ((.089 - punch) * 120).clip(0, 1)
    brushed = grain(rng, n, 1) + .48 * np.sin(697 * radius)
    reflectance = .77 + .083 * rim - .26 * stamp - .474 * pits + .026 * brushed
    rgb = reflectance[:, :, None] * np.array([.96, .98, 1.], np.float32)
    height = 7.6 * rim - stamp * 3.5 - 9 * pits + .043 * brushed
    return maps(out, "pressed", rgb, .31 + .24 * pits + .03 * brushed, height)


def paint(out):
    """Worn enamel with steel showing through along rolled edges."""
    rng = np.random.default_rng(75)
    n = 1536
    y, x = np.ogrid[:n, :n]
    edge = np.minimum(np.minimum(x, n - x), np.minimum(y, n - y)).astype(np.float32)
    rough = grain(rng, n, 13)
    speckle = grain(rng, n, 1)
    scuff = np.zeros((n, n), np.float32)
    for _ in range(63):
        start = rng.integers(0, n, 2)
        cv2.line(scuff, start, start + rng.integers((-23, -48), (23, 84)), float(rng.uniform(.1, .51)), 2)
    bare = ((7 + 5 * rough + 2 * speckle - edge) / 4).clip(0, 1)
    sheen = np.exp(-((edge - 11) / 8) ** 2)
    exposed = np.maximum(bare, scuff)
    rgb = np.array([.837, .291, .098], np.float32) + (.012 * speckle + .012 * rough + .12 * sheen)[:, :, None]
    rgb += exposed[:, :, None] * (np.array([.49, .467, .405], np.float32) - rgb)
    return maps(out, "enamel", rgb, .307 + .05 * rough + .17 * exposed,
                .037 * speckle - .81 * bare - .55 * scuff - 2 * np.exp(-edge / 8))


def grip(out):
    n = 1024
    rng = np.random.default_rng(133)
    y, x = np.ogrid[:n, :n]
    polish = np.exp(-((abs(y.astype(np.float32) - n / 2) - 235) / 127) ** 2)
    ribs = np.cos(x.astype(np.float32) * np.pi / 8) * np.cos(y.astype(np.float32) * np.pi / 5)
    texture = grain(rng, n, 2)
    tint = .018 * texture + .018 * polish + .01 * ribs
    rgb = np.array([.166, .179, .178], np.float32) + tint[:, :, None]
    return maps(out, "grip", rgb, .58 + .046 * texture - .183 * polish, .105 * texture + .323 * ribs)


def industrial(out, brushed=False):
    """Satin rail stock and service marks on the robot's ivory clearcoat."""
    n = 1024
    rng = np.random.default_rng(211)
    fleck = grain(rng, n, 1)
    variation = grain(rng, n, 69)
    if brushed:
        tool = grain(rng, n, 1, 192)
        rgb = np.array([.741, .773, .788], np.float32) + (.036 * tool + .022 * fleck)[:, :, None]
        return maps(out, "steel", rgb, .34 + .084 * tool + .024 * variation, .053 * tool + .031 * fleck)
    rub = np.zeros((n, n), np.float32)
    for _ in range(18):
        origin = rng.integers(30, n - 30, 2)
        cv2.line(rub, origin, origin + rng.integers(-40, 40, 2), float(rng.uniform(.01, .083)), 1)
    rgb = np.array([.781, .785, .774], np.float32) + (.004 * variation + .009 * fleck - rub)[:, :, None]
    return maps(out, "shell", rgb, .315 + .023 * variation + .035 * fleck + rub, .023 * fleck - rub)
