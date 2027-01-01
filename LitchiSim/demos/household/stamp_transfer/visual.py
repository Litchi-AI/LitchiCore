"""OVRTX playback of the free wooden stamp, measured pressure print and right hand."""

from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh as tm
from pxr import Gf, UsdGeom, Vt
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, zoom
from scipy.spatial.transform import Rotation

from demos.food.lime_slicing.citrus import surface
from litchisim.engine.robot.panda_grasp import coupled_pose
from litchisim.render.finish import encoded, linear
from litchisim.render.ovrtx.ego_camera import ego_camera
from litchisim.render.ovrtx.film import look_at, write_mesh
from litchisim.render.ovrtx.film import matrix as pose_matrix
from litchisim.render.ovrtx.solids import creased, height_field, rounded_box, smoothstep
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.workshop import ROOT, Workshop, matrix

from .model import (
    ANGLE,
    BASE,
    CELL,
    COLS,
    HALF,
    LEAF,
    MOTIF,
    PAD,
    PADROT,
    RACK,
    ROWS,
    YAW,
    build,
)
from .motion import FPS
from .study import Design, cloth, fibres, furnish, light, normals, store, textured, timber, wear

RED = (0.32, 0.009, 0.018)
PIGMENT = np.array([0.40, 0.013, 0.018])
FIBRE_PX, FIBRE_N = 24000, 2688  # paper texture: pixels per metre, pixels per tile

# Every shot is a list of keys: time (s), eye, target, focus, lens (mm) and f-number.
SHOTS = (
    (
        (0.00, (0.125, -0.490, 0.275), (0.045, 0.010, 0.050), (0.049, 0.025, 0.050), 29.0, 5.6),
        (1.30, (0.200, -0.350, 0.270), (0.030, 0.012, 0.050), (0.049, 0.025, 0.050), 35.0, 5.6),
        (2.60, (0.185, -0.360, 0.270), (-0.045, -0.002, 0.082), (-0.060, -0.010, 0.100), 33.0, 5.6),
    ),
    (
        (2.60, (-0.055, -0.435, 0.165), (-0.200, -0.072, 0.084), (-0.2100, -0.0950, 0.060), 37.0, 5.6),
        (3.50, (-0.070, -0.395, 0.135), (-0.207, -0.072, 0.045), (-0.2185, -0.0950, 0.016), 49.0, 5.6),
        (4.80, (-0.078, -0.383, 0.131), (-0.207, -0.072, 0.045), (-0.2185, -0.0950, 0.016), 50.0, 5.6),
        (5.25, (-0.053, -0.425, 0.160), (-0.194, -0.065, 0.074), (-0.2150, -0.0950, 0.070), 39.0, 5.6),
        (5.85, (0.040, -0.485, 0.205), (-0.085, -0.030, 0.072), (-0.1200, -0.0600, 0.080), 32.0, 5.6),
        (6.60, (0.095, -0.500, 0.215), (0.080, -0.010, 0.056), (0.150, -0.050, 0.080), 29.0, 5.6),
    ),
    (
        (6.60, (0.445, -0.290, 0.205), (0.192, -0.042, 0.078), (0.200, -0.060, 0.080), 36.0, 5.6),
        (7.60, (0.418, -0.260, 0.178), (0.198, -0.045, 0.030), (0.210, -0.060, 0.012), 47.0, 5.6),
        (8.40, (0.410, -0.255, 0.175), (0.200, -0.046, 0.026), (0.210, -0.060, 0.010), 48.0, 5.6),
        (9.10, (0.360, -0.220, 0.165), (0.211, -0.049, 0.014), (0.210, -0.050, 0.005), 48.0, 5.6),
    ),
    (
        (9.10, (0.450, -0.415, 0.275), (0.112, -0.004, 0.045), (0.090, -0.010, 0.050), 36.0, 5.6),
        (11.60, (0.430, -0.395, 0.268), (0.112, -0.004, 0.036), (0.090, -0.010, 0.040), 36.0, 5.6),
    ),
)


def bake(s, folder, name, data, rough=0.55):
    """A look from 0..255 sRGB ``data`` whose rows run up, embossed by its own brightness."""
    tone = np.clip(data, 0, 255) / 255
    slope = normals(gaussian_filter(tone.mean(axis=2), 0.65) * 9.0, 1.0)
    return textured(s, name, store(folder, name, color=tone, normal=slope), specular_reflection_roughness=rough)


def quad(s, name, p, w, h, mat, uv=None):
    v = np.array([[-w, -h, 0], [w, -h, 0], [w, h, 0], [-w, h, 0]]) * 0.5 + p
    f = np.array([[0, 1, 2], [2, 3, 0]])
    if uv is None:
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    return surface(s, name, v, f, mat, uv)


def stock(s, folder, r, indices):
    """The sheet: one fibre texture throughout, and an atlas of the recorded ink states where it was printed."""
    paper, relief = fibres(FIBRE_N, FIBRE_PX)
    base = store(folder, "paper", color=paper, normal=normals(relief, 1 / FIBRE_PX))
    look = dict(specular_reflection_weight=0.3, specular_reflection_roughness=0.7)
    plain = textured(s, "paper", base, **look)
    top = LEAF + [0.0, 0.0, 0.000031]
    size = np.array([COLS, ROWS]) * CELL
    tile = FIBRE_N / FIBRE_PX

    def sheet(name, lo, hi, mat, uv=None):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        plane = quad(s, f"{ROOT}/{name}", [*((lo + hi - size) / 2), 0.0], *(hi - lo), mat,
                     np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]]) / tile if uv is None else uv)
        spin(plane.GetPrim(), top, YAW)
        return plane

    images = r["image"][indices]
    inked = images.max(0) > 0
    if not inked.any():
        sheet("Sheet", (0, 0), size, plain)
        return
    rows, cols = np.flatnonzero(inked.any(1)), np.flatnonzero(inked.any(0))
    lo = np.maximum([cols[0] - 5, rows[0] - 5], 0)
    hi = np.minimum([cols[-1] + 6, rows[-1] + 6], [COLS, ROWS])
    a, b = lo * CELL, hi * CELL
    sheet("SheetSouth", (0, 0), (size[0], a[1]), plain)
    sheet("SheetNorth", (0, b[1]), size, plain)
    sheet("SheetWest", (0, a[1]), (a[0], b[1]), plain)
    sheet("SheetEast", (b[0], a[1]), (size[0], b[1]), plain)

    # Group identical frames in one atlas. Only the recorded ink grid
    # affects the impression, including location and successive deposits.
    images = images[:, lo[1] : hi[1], lo[0] : hi[0]]
    _, first, inv = np.unique(images.sum((1, 2)), return_index=True, return_inverse=True)
    q = int(np.ceil(np.sqrt(len(first))))
    scale = int(min(FIBRE_PX * CELL, 7600 // (q * (hi - lo).max())))
    rim = scale  # a millimetre of paper around every state keeps the mip levels apart
    w, h = (hi - lo) * scale + 2 * rim
    x = np.arange(w) - rim + lo[0] * scale
    y = np.arange(h) - rim + lo[1] * scale
    step = FIBRE_PX * CELL / scale
    pick = np.ix_(np.int64(y * step) % FIBRE_N, np.int64(x * step) % FIBRE_N)
    ground, tooth = linear(paper[pick]), relief[pick]
    grip = tooth / tooth.std()
    colors = np.ones((h * q, w * q, 3), "f")
    for i, k in enumerate(first):
        # The cells are a millimetre wide; a rubber edge is smooth on that scale.
        density = np.pad(zoom(images[k], scale, order=1, grid_mode=True, mode="nearest"), rim)
        density = gaussian_filter(density, 0.62 * scale)
        cover = impression(density, grip)[..., None]
        row, col = divmod(i, q)
        ink = PIGMENT * (1 + 0.10 * np.clip(grip, -2, 2))[..., None]
        colors[row * h : (row + 1) * h, col * w : (col + 1) * w] = encoded(ground * (1 - cover) + ink * cover)
    maps = store(folder, "print", color=colors, normal=np.tile(normals(tooth, CELL / scale), (q, q, 1)))
    plane = sheet("SheetPrint", a, b, textured(s, "print", maps, **look))
    st = UsdGeom.PrimvarsAPI(plane.GetPrim()).GetPrimvar("st")
    corners = np.array([[rim, rim], [w - rim, rim], [w - rim, h - rim], [rim, h - rim]])
    for i, k in enumerate(inv):
        row, col = divmod(int(k), q)
        uv = (corners + [col * w, row * h]) / [q * w, q * h]
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, "f")), i)


def impression(density, grip):
    """Coverage of the paper by the recorded pigment: ink sits on the raised fibres first."""
    return 0.97 * smoothstep((density / 0.0190 + 0.030 * grip - 0.355) / 0.26)


def block(s, name, center, dims, mat, seed):
    """A box with worn edges in a tiling look."""
    solid = rounded_box(dims, center, min(0.0007, 0.24 * min(dims)))
    return write_mesh(s, name, solid.v, solid.f, solid.n, solid.uv + 0.0147 * seed, mat, tile=0.084)


def motif(env, pos, rad, count, color):
    """Petals around a dot on the design ``env``."""
    for angle in np.arange(count) * 2.0 * np.pi / count:
        c, sn = np.cos(angle), np.sin(angle)
        env.mark(pos[0] + 0.63 * rad * c, pos[1] + 0.63 * rad * sn, 0.40 * rad, 0.19 * rad, angle, color)
    env.mark(pos[0], pos[1], 0.20 * rad, 0.20 * rad, 0.0, color)


def spin(obj, cen, angle):
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_euler("z", angle).as_matrix()
    mat[:3, 3] = cen
    UsdGeom.Xformable(obj).AddTransformOp().Set(Gf.Matrix4d(mat.T.tolist()))


def cuboid(s, mat, k, ctr, size, yaw=0, seed=7):
    path = "/World/" + k
    block(s, path, np.zeros(3), size, mat, seed)
    spin(s.GetPrimAtPath(path), ctr, yaw)


def veneer(s, name, center, w, h, angle, mat):
    plane = quad(s, ROOT + "/" + name, np.zeros(3), w, h, mat)
    spin(plane.GetPrim(), center, angle)
    return plane


def grain_material(s, folder, name, rgb, amount=1.0, rough=0.71):
    rng = np.random.default_rng(len(name) * 18 + 711)
    a = rng.normal(0.0, 1.0, (512, 512))
    streaks = gaussian_filter(a, (0.65, 15), mode="wrap") * 27.0
    specks = gaussian_filter(a, (2.2, 2.2), mode="wrap") * 3.5
    grain = a * 2.2 + streaks + specks
    return bake(s, folder, name, np.array(rgb) + grain[:, :, None] * amount, rough)


def stamps(env, m, wood, base, rubber):
    """The tray and its spare blocks; ``wood`` and ``base`` cut a named block of the blocks' and the tray's timber."""
    s = env.s

    def put(cut, name, center, dims, yaw=0.0, **more):
        spin(cut("/World/" + name, dims, **more).GetPrim(), center, yaw)

    put(base, "Tray", [0, 0, 0.0035], [0.17, 0.23, 0.007], seed=3, along=1, px=6000)
    for k, name in enumerate(["front", "back", "rail0", "rail1"]):
        g = m.geom(name)
        put(base, name, g.pos, 2 * g.size, seed=61 + k, along=int(k > 1), px=9000)
    for i, (x, y, w, h, z, rot) in enumerate(RACK):
        angle = np.deg2rad(rot)
        ctr = np.array([x, y, 7 + z * 0.5]) / 1000
        # Small stamped designs printed into the grain of each spare's top face.
        side = min(w, h) * 0.00039
        color = [
            (0.25, 0.032, 0.024),
            (0.22, 0.066, 0.025),
            (0.045, 0.12, 0.065),
            (0.24, 0.052, 0.095),
            (0.16, 0.048, 0.022),
        ][i % 5]
        design = Design()

        def ellipse(x, y, a, b, t, ink):
            design.mark(x * side, y * side, a * side, b * side, t, ink)

        if i % 4 == 0:
            for k in (-0.27, 0.27):
                ellipse(k, -0.12, 0.33, 0.34, 0, color)
                ellipse(k * 0.64, 0.35, 0.041, 0.38, k * 1.43, (0.168, 0.18, 0.062))
            for k in (-0.27, 0.27):
                ellipse(k - 0.07, 0.01, 0.078, 0.078, 0, (0.78, 0.49, 0.22))
            ellipse(0.19, 0.69, 0.32, 0.109, -0.25, (0.057, 0.203, 0.08))
        elif i % 4 == 1:
            motif(design, (0.0, 0.0), 0.79 * side, 4 + (i // 4) % 5, color)
            ellipse(0, -0.64, 0.075, 0.22, 0.38, (0.17, 0.22, 0.069))
        elif i % 4 == 2:
            ellipse(0.0, 0.0, 0.59, 0.53, 0, color)
            for k in (-1, 1):
                ellipse(k * 0.37, 0.48, 0.18, 0.30, -k * 0.46, color)
            for k in (-1, 1):
                ellipse(k * 0.236, 0.054, 0.201, 0.201, 0, (0.69, 0.49, 0.26))
                ellipse(k * 0.236, 0.054, 0.075, 0.075, 0, (0.03, 0.016, 0.009))
            ellipse(0, -0.147, 0.116, 0.077, 0, (0.117, 0.031, 0.01))
        else:
            for k in (-1, 1):
                ellipse(k * 0.371, 0.217, 0.242, 0.52, -k * 0.63, color)
                ellipse(k * 0.331, -0.25, 0.231, 0.347, k * 0.61, color)
                ellipse(k * 0.438, 0.273, 0.12, 0.154, 0, (0.71, 0.36, 0.27))
            ellipse(0, 0, 0.079, 0.47, 0, (0.107, 0.024, 0.021))
        put(wood, "Block%d" % i, ctr, np.array([w, h, z]) / 1000, angle, seed=100 + i, along=(2, 0, 1)[i % 3], design=design)
        cuboid(
            s,
            rubber,
            "Band%d" % i,
            ctr + [0, 0, (3.5 - 0.5 * z) / 1000],
            [(w + 0.22) / 1000, (h + 0.22) / 1000, 0.0031],
            angle,
        )


def relief(env, folder, r, idx):
    """The seven rubber features; their colour and gloss follow the recorded ink on each one."""
    n = 256
    rng = np.random.default_rng(17)
    film = smoothstep(np.linspace(0, 1, n))[None] * np.ones((n, 1))
    mottle = gaussian_filter(rng.normal(size=(n, n)), (3, 1), mode=("wrap", "nearest"))
    mottle /= mottle.std()
    film = np.clip(film * (1 + 0.10 * mottle), 0, 1)
    dry, wet = np.array([0.115, 0.040, 0.030]), np.array([0.47, 0.010, 0.014])
    maps = store(folder, "relief", color=encoded(dry * (1 - film[..., None]) + wet * film[..., None]), rough=0.62 - 0.45 * film)
    look = textured(env.s, "relief", maps, specular_reflection_weight=1.0)
    for j, (u, v) in enumerate(MOTIF):
        if j == 6:
            g = tm.creation.icosphere(subdivisions=3, radius=0.0034)
            points = g.vertices + [0.0, 0.0, 0.0034]
        else:
            g = tm.creation.capsule(height=0.0054, radius=0.0025, count=[16, 20])
            basis = Rotation.from_euler("ZY", [ANGLE[j], np.pi / 2]).as_matrix()
            points = (g.vertices - g.bounds.mean(0)) @ basis.T + [u, v, 0.0025]
        solid = creased(points, g.faces, 60)
        across = 40 * (solid.v[:, 0] + 0.7 * solid.v[:, 1])
        mesh = write_mesh(env.s, f"{env.parent}/Relief{j}", solid.v, solid.f, solid.n, np.c_[across, across], look)
        st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
        for i, k in enumerate(idx):
            fill = np.clip(float(r["ink"][k, j]), 0.004, 0.996)
            st.Set(Vt.Vec2fArray.FromNumpy(np.c_[np.full(len(across), fill), across].astype("f")), i)


def inkpad(s, folder, black):
    """A tin case with an ink-soaked cloth pad, level with the simulated contact plane."""
    cuboid(s, black, "Case", PAD - [0.0, 0.0, 0.008], [0.061, 0.060, 0.01], PADROT)
    lip = [rounded_box((0.061, 0.0009, 0.0082), (0, k * 0.0296, -0.0081), 0.0004) for k in (-1, 1)]
    lip += [rounded_box((0.0009, 0.060, 0.0082), (k * 0.0301, 0, -0.0081), 0.0004) for k in (-1, 1)]
    for k, part in enumerate(lip):
        spin(write_mesh(s, f"{ROOT}/Lip{k}", *part, black, tile=0.084).GetPrim(), PAD, PADROT)
    a = np.linspace(-1, 1, 97)
    half = np.array([0.0275, 0.0270])
    drop = lambda t: 0.0034 * (1 - np.sqrt(np.clip(1 - np.clip((abs(t) - 0.90) / 0.10, 0, 1) ** 2, 0, 1)))
    pad = height_field(a * half[0], a * half[1], -np.maximum.outer(drop(a), drop(a)))
    look = textured(s, "cloth", cloth(folder, 2 * half[0]), specular_reflection_weight=1.0, specular_reflection_ior=1.45)
    spin(write_mesh(s, f"{ROOT}/Cloth", pad.v, pad.f, pad.n, pad.uv / (2 * half) + 0.5, look).GetPrim(), PAD, PADROT)


def set_up(env, m, file, r, idx):
    s = env.s
    folder = file.with_name(file.stem + "_maps")
    folder.mkdir(exist_ok=True)
    env.parent = ROOT
    furnish(s, folder)
    rubber = grain_material(s, folder, "cushion", [122, 62, 54], 0.5, 0.62)
    black = grain_material(s, folder, "bakelite", [40, 38, 38], 0.18, 0.34)
    edge = grain_material(s, folder, "edge", [226, 218, 200], 0.35, 0.8)

    def cut(species, **fixed):
        return lambda path, dims, **more: timber(s, folder, path, dims, species, **fixed | more)

    stamps(env, m, cut("beech"), cut("walnut", radius=0.0007), rubber)
    # Loose block, with the relief protruding below the rubber cushion.
    env.group(m, "stamp")
    flower = Design()
    motif(flower, [0.0, 0.0], 0.012, 6, RED)
    body = timber(s, folder, env.parent + "/Carved", 2.0 * HALF, "pear", 12, along=2, px=26000, design=flower, radius=0.0013)
    spin(body.GetPrim(), [0.0, 0.0, 0.007 + HALF[2]], 0.0)
    block(s, env.parent + "/Cushion", np.array([0.0, 0.0, 0.0057]), [0.046, 0.026, 0.0026], rubber, 1)
    block(s, env.parent + "/Glue", np.array([0.0, 0.0, 0.0095]), [0.0482, 0.0282, 0.0014], black, 2)
    relief(env, folder, r, idx)
    env.parent = ROOT
    inkpad(s, folder, black)
    for k in range(6):
        cuboid(
            s,
            edge,
            "Leaf%d" % k,
            LEAF - [0, 0, (5.5 - k) * 0.00083],
            [
                COLS * 0.001 + 0.00012 * (5 - k),
                ROWS * 0.001 + 0.00012 * (5 - k),
                0.00082,
            ],
            YAW + 0.0018 * k - 0.009,
        )
    stock(s, folder, r, idx)
    env.flush()
    wear(s, folder)


def camera(s, view, aspect, idx):
    if view == "ego":
        return ego_camera(s, __file__, aspect, idx)
    cam = UsdGeom.Camera.Define(s, "/World/ReleaseCamera")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.003, 30.0))
    if view == "overview":
        cam.CreateHorizontalApertureAttr(24.0 * aspect)
        cam.CreateVerticalApertureAttr(24.0)
        cam.CreateFocalLengthAttr(40.0)
        eye, target = (0.038, -0.526, 0.737), (0.028, 0.002, 0.045)
        cam.AddTransformOp().Set(pose_matrix(look_at(eye, target)))
        return cam
    cam.CreateHorizontalApertureAttr(20.25 * aspect)
    cam.CreateVerticalApertureAttr(20.25)
    op = cam.AddTransformOp()
    lens = cam.CreateFocalLengthAttr(), cam.CreateFStopAttr(), cam.CreateFocusDistanceAttr()
    paths = [PchipInterpolator([key[0] for key in keys], [np.hstack(key[1:]) for key in keys]) for keys in SHOTS]
    starts = np.array([keys[0][0] for keys in SHOTS])
    for i, k in enumerate(idx):
        shot = np.count_nonzero(starts <= k / FPS + 1e-6) - 1
        eye, target, focus, (mm, stop) = np.split(paths[shot](k / FPS), (3, 6, 9))
        pose = look_at(eye, target)
        op.Set(pose_matrix(pose), i)
        # USD lens lengths are tenths of a scene unit, here a metre, so the f-number grows by 100.
        mm = mm * 1.25 if view == "close" else mm
        for attribute, value in zip(lens, (mm, 100.0 * stop, (eye - focus) @ pose[:3, 2])):
            attribute.Set(float(value), i)
    return cam


def export(file, r, indices, view, aspect):
    env = Workshop(file, len(indices))
    m, (model, art), _ = build()
    env.pair(m, model, art, [BASE])
    set_up(env, m, file, r, indices)
    camera(env.s, view, aspect, indices)
    d = mj.MjData(m)
    for i, k in enumerate(indices):
        coupled_pose(m, d, r["q"][k], r["v"][k])
        for j, op in env.links.items():
            op.Set(matrix(d.xmat[j], d.xpos[j]), i)
    env.s.GetRootLayer().Save()


def shoot(
    r,
    output,
    *,
    python,
    view="hands",
    frames=None,
    spp=12,
    width=1280,
    height=720,
    device="cuda:0",
):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    idx = list(range(len(r["q"]))) if frames is None else frames
    source = output / (view + ".usdc")
    export(source, r, idx, view, width / height)
    return render_usd(
        source,
        output / view,
        start=0,
        end=len(idx) - 1,
        fps=FPS,
        resolution=(width, height),
        samples=spp,
        denoise=True,
        max_bounces=6,
        texture_streaming=False,
        environment=light(output / "light.usda", len(idx), FPS),
        studio_lights=False,
        background_color=(0.30, 0.29, 0.26),
        python=Path(python) if python else None,
        device=device,
        write_png=frames is not None,
    )
