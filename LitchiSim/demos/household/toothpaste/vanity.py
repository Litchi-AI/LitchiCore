"""Static bathroom fittings, finishes and photography for the OVRTX replay."""

import numpy as np
from pxr import UsdLux
from scipy.interpolate import PchipInterpolator

from demos.household.bead_sweeping.tools import panels, rounded
from litchisim.render.ovrtx.film import area_light, film_camera, new_stage
from litchisim.render.ovrtx.usd import set_mdl_surface
from litchisim.render.ovrtx.workshop import tube

from .finishes import coordinates, normals, quartz, texture
from .objects import WHITE, SLATE, finish, profile

STONE = (0.31, 0.27, 0.228)
BONE = (0.76, 0.755, 0.691)
CHROME = (0.60, 0.64, 0.65)
AMBER = (0.147, 0.044, 0.012)


def vessel(sc, xy, rows, color, kind="", width=1.0):
    """Lathe profile in mm. Width scales the Y axis of an elliptical bowl."""
    p = profile([(h, r, width * r) for h, r in rows], n=128)
    v = np.roll(p, 2, axis=-1).reshape(-1, 3)
    sc.mesh((v + [*xy, 0]) * 0.001, panels(*p.shape[:2], caps=True),
            color, kind, smooth=True)


def bathroom(sc):
    # Original bench and robot meshes, re-finished locally to this replay.
    quartz(sc, STONE)
    finish(sc, WHITE, "", 0.28)
    finish(sc, SLATE, "", 0.22)
    finish(sc, BONE, "", 0.16)
    finish(sc, CHROME, "metal", 0.17).GetInput("metallic").Set(0.95)
    glass = sc.coat(AMBER, "")
    set_mdl_surface(glass, glass.GetPath().AppendChild("Glass"), "OmniGlass.mdl",
                    "OmniGlass", dict(glass_color=(.56, .216, .045),
                                     glass_ior=1.49, depth=.042))

    # A vessel sink stands entirely on the existing (uncut) countertop.
    vessel(sc, (37, 454), [
        (0, 139), (3, 140), (8, 140), (10, 147), (13, 156),
        (20, 171), (32, 185), (51, 199), (70, 209), (91, 216),
        (103, 218), (106, 217), (107, 214), (106, 211), (101, 209),
        (85, 205), (63, 194), (48, 181), (36, 166), (27, 142),
        (21, 117), (17, 75), (14, 37), (12, 28),
    ], BONE, width=0.66)
    sc.disk([.037, .454, .014], .028, .004, CHROME, n=72)
    sc.disk([.037, .454, .017], .022, .002, SLATE, "")
    sc.disk([.037, .454, .019], .020, .002, CHROME)
    faucet = (37, 650)
    vessel(sc, faucet, [(0, 30), (4, 30), (6, 28), (7, 23),
                         (151, 23), (153, 22), (155, 20), (158, 15)], CHROME, "metal")
    a = np.linspace(0, np.pi, 64)
    arch = np.c_[np.full_like(a, .037), .573 + .077 * np.cos(a),
                 .201 + .077 * np.sin(a)]
    spout = np.vstack([[.037, .650, .158], arch, [.037, .496, .175]])
    sc.mesh(*tube(spout, .012, 48), CHROME, "metal", smooth=True)
    sc.disk([.037, .496, .168], .013, .014, CHROME)
    sc.disk([.037, .496, .160], .010, .002, SLATE, "")
    sc.disk([.065, .650, .111], .017, .022, CHROME, axis="x")
    sc.disk([.072, .650, .151], .004, .052, CHROME)

    # Glazed splashback and a shallow ledge above the grouted field.
    sc.box([0, .757, -.185], [2.72, .022, 1.23], (.32, .346, .313), "")
    rng = np.random.default_rng(89)
    for j in range(3):
        for i in range(-17, 17):
            tone = float(rng.choice([.90, 1.0, 1.06, 1.1]))
            glaze = tuple(tone * np.array([.122, .255, .231]))
            finish(sc, glaze, "", .16)
            rounded(sc, [80*i + 40, 743.5, 69.5 + j*140],
                    [78, 5, 138], 1.45, glaze, bevel=1.3)
    rounded(sc, [0, 707, 441], [2720, 122, 22], 6, (.35, .30, .26), "rubber", 2)
    sc.box([0, 1.69, .7], [4.5, .06, 3.0], (.54, .51, .444), "")
    sc.box([0, -1.50, .7], [4.5, .06, 3.0], (.43, .445, .39), "")

    # Hand wash with a wrap label and pump.
    x, y = -354, 247
    vessel(sc, (x, y), [(0, 30), (2, 33), (6, 35), (112, 35),
                        (116, 34), (120, 32), (123, 28), (128, 14),
                        (130, 13), (137, 13)], AMBER)
    label(sc, x, y)
    sc.disk([x*.001, y*.001, .143], .0165, .016, SLATE, "")
    sc.disk([x*.001, y*.001, .159], .006, .016, CHROME)
    rounded(sc, [x+16, y-3, 171], [56, 17, 8], 7, SLATE)
    sc.disk([(x+40)*.001, (y-3)*.001, .163], .004, .008, SLATE, "")
    face_cloth(sc)


def face_cloth(sc):
    """A folded cotton hand towel. Warp follows the long axis round each fold."""
    # Wind the longitudinal warp around each front fold. Match the height
    # on the shared face of two layers and leave the underside flat at z=0.
    span = np.linspace(-1, 1, 64)
    edge = np.linspace(0, np.pi, 12)[1:-1]
    y = np.r_[54*span, 54+5.5*np.sin(edge), -54*span, -54-5.5*np.sin(edge)]
    z = np.r_[np.full(64, -5.5), -5.5*np.cos(edge), np.full(64, 5.5), 5.5*np.cos(edge)]
    section = np.column_stack([y, z])
    arc = np.linalg.norm(np.diff(np.vstack([section, section[0]]), axis=0), axis=1)
    distance = np.r_[0, arc.cumsum()]
    f = panels(len(span), len(y), caps=True)
    xx, yy = np.meshgrid(79*span, y, indexing="ij")
    layers = []
    for k, offset in enumerate((0, -2.4, 2.1)):
        lateral = xx + 1.3*np.sin(.079*yy) - 1.4*k
        depth = yy + offset + 2.1*np.sin(.068*xx + .31*k) + .4*np.cos(.16*xx)
        height = (z + 5.5 + 11*k) * (
            1 + .047*np.sin(.047*lateral + .042*depth) + .029*np.cos(.09*depth - .14*lateral)
        )
        xyz = np.stack([lateral-.13*depth-224, depth+.13*lateral+197, height], axis=-1)
        layers.append(xyz.reshape(-1, 3))
    st = np.stack(np.broadcast_arrays(distance[:-1], xx + 79), axis=-1).reshape(-1, 2)[f]
    sections = f % len(y)
    seam = (np.ptp(sections, axis=1) > len(y)//2)[:, None] & (sections == 0)
    st[..., 0][seam] = distance[-1]
    end = np.ptp(f // len(y), axis=1) == 0
    st[end] = section[sections[end]] + [60, 79]
    uv = np.tile(st / [distance[-1], 158], (len(layers), 1, 1))
    fabric = (.52, .35, .217)
    mesh = sc.geo(np.vstack(layers) * .001, np.vstack([f+i*len(layers[0]) for i in range(len(layers))]),
                  fabric, "cotton", "/World", smooth=True)
    coordinates(mesh, uv)
    mat = sc.coat(fabric, "cotton")
    y, x = np.mgrid[:1024, :1536].astype("f")
    rng = np.random.default_rng(732)
    fuzz = rng.standard_normal(x.shape, dtype="f")
    loops = np.cos(2*np.pi*x/7) * np.sin(2*np.pi*y/6)
    border = np.minimum(y, 1024-y)
    line = (((border > 57) & (border < 111)) | ((border > 130) & (border < 141)) |
            ((border > 156) & (border < 167)))
    cloth = np.where(line[..., None], [79, 101, 98], [204, 205, 189])
    texture(sc, mat, "cotton", "diffuseColor", cloth + (19*loops + 16*fuzz)[..., None])
    texture(sc, mat, "cotton", "normal", normals(.25*loops + .19*fuzz))
    finish(sc, fabric, "cotton", .89)


def label(sc, x, y):
    """A printed paper wrap over the cylindrical part of the pump bottle."""
    from PIL import Image, ImageDraw, ImageFont

    theta = np.linspace(-np.pi, np.pi, 112)
    xyz = np.c_[x + 35.14*np.sin(theta), y - 35.14*np.cos(theta), np.zeros_like(theta)]
    v = np.vstack([xyz + [0, 0, z] for z in (33, 97)])
    i = np.arange(len(theta)-1)
    j = i + len(theta)
    f = np.vstack([np.c_[i, i+1, j+1], np.c_[i, j+1, j]])
    mesh = sc.geo(v*.001, f, BONE, "paper", "/World", smooth=True)
    u = .5 + theta / (2*np.pi)
    coordinates(mesh, np.c_[np.tile(u, 2), np.repeat([0, 1], len(u))], "vertex")
    panel = Image.new("RGB", (1536, 448), "#eadfbd")
    d = ImageDraw.Draw(panel)
    for y, size, text in [(85, 24, "H A N D    W A S H"), (177, 56, "Cedar leaf"),
                          (265, 21, "G E N T L E    C L E A N S E R"), (380, 23, "300 mL")]:
        d.text((828, y), text, anchor="mm", fill="#34332b", font=ImageFont.load_default(size))
    d.line((655, 223, 1000, 223), fill="#443d2e", width=3)
    texture(sc, sc.coat(BONE, "paper"), "wash", "diffuseColor", np.asarray(panel))


def photography(path, times, control, fps):
    """Keep the calibrated inspection cameras on the original layer."""
    stage = new_stage(path, frames=len(times), fps=fps)
    target = (-.02, .01, .084)
    area_light(stage, "/Window", (.225, .49), (-.51, -.205, .42),
               target, 10800, (1.0, .962, .904))
    area_light(stage, "/Bounce", (.58, .43), (.38, -.53, .31),
               target, 1540, (.85, .93, 1.0))
    area_light(stage, "/MirrorLamp", (.71, .118), (.07, .481, .526),
               target, 4100, (1.0, .925, .84))
    area_light(stage, "/SideLight", (.225, .38), (.331, -.167, .225),
               target, 1490, (.8, .92, 1.0))
    area_light(stage, "/Transom", (.064, .46), (.12, -.36, .30),
               target, 3350, (.92, .96, 1.0))
    UsdLux.DomeLight.Define(stage, "/Ambient").CreateIntensityAttr(78)
    if control == "default":
        # Target, eye offset in millimetres, focal length and aperture.
        keys = np.array([
            [0, -7, 27, 35, 47, -356, 186, 27, 6.3],
            [1.1, -7, 27, 35, 47, -356, 186, 27, 6.3],
            [1.9, -9, 0, 106, 26, -212, 105, 21, 6.3],
            [2.65, -21, 7, 132, 12, -173, 62, 23, 6.3],
            [3.33, -22, 8, 117, 12, -161, 52, 25, 6.3],
            [6.1, -22, 8, 117, 12, -161, 52, 25, 6.3],
            [6.55, -10, -11, 138, 16, -168, 59, 23, 6.3],
            [7.25, -4, -19, 106, 20, -278, 112, 24, 6.3],
            [7.8, -3, -21, 69, 24, -330, 155, 26, 6.3],
            [8.65, -3, -21, 69, 24, -330, 155, 26, 6.3],
        ])
        shot = PchipInterpolator(keys[:, 0], keys[:, 1:])(times)
        macro = (times >= 3.34) & (times < 6.11)
        shot[macro] = [-24, 9, 90.9, 46, -85, 20, 55, 23]
        # Back off slightly during thread separation to retain both ends.
        release = np.clip((times[macro] - 5.42) / .55, 0., 1.)
        release = release**2 * (3 - 2 * release)
        shot[macro, 2] += 4.8 * release
        shot[macro, 6] -= 11 * release
        shot[times >= 7.96] = [31, -57, 115, -2, -89, 63, 58, 22]
        aim = shot[:, :3] * .001
        eye = aim + shot[:, 3:6] * .001
        film_camera(stage, "/World/ReleaseCamera", eye, aim, aim, shot[:, 6], shot[:, 7])
    stage.GetRootLayer().Save()


def inspection_light(path, fps):
    """Light the far wall and the arm bases visible in the reverse view."""
    layer = path.with_name("wide.usda")
    room = new_stage(layer, fps=fps)
    room.GetRootLayer().subLayerPaths = ["./" + path.name]
    area_light(room, "/Ceiling", (1.45, .68), (.50, -.60, 1.44),
               (.55, -.87, .12), 1620, (.92, .96, 1.0))
    area_light(room, "/Clerestory", (1.4, .91), (-.70, .91, 1.36),
               (.46, -.26, .30), 1270, (1.0, .93, .83))
    room.GetRootLayer().Save()
    return layer
