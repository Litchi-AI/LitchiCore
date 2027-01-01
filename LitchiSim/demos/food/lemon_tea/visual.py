"""Film the recorded poses, deformed fracture surfaces and liquid in a lemon-tea shop."""

import shutil
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh as tm
from PIL import Image
from pxr import UsdGeom, Vt
from scipy.spatial.transform import Rotation

from litchisim.render.finish import encode_frames
from litchisim.render.ovrtx.film import film_camera
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.workshop import STEEL, matrix

from ..lime_slicing.citrus import coordinates, normals, points, surface
from ..lime_slicing.surfaces import material_mesh, surfaces
from . import arms, bar, fruit, shop
from .look import Studio
from .motion import (
    BOARD,
    CUTTER,
    FILM_FPS,
    GRIP,
    HANDLE_TWIST,
    HEAD,
    HEIGHT,
    PAPER,
    PAPER_BASE,
    PAPER_HEIGHT,
    PAPER_RADIUS,
    RADIUS,
    ROD,
    SPOUT,
    TABLE,
)

INK = (0.022, 0.023, 0.025)

# Full-frame lenses on a tripod: (eye, look-at, focus point, focal length in mm, f-number).
BAR = ((1.10, -0.32, 0.47), (-0.10, 0.05, 0.120), (0.0, 0.0, 0.03), 29.53, 6.75)
SHOTS = {   # by the second each one starts
    0.0: BAR,
    2.55: ((0.105, -0.600, 0.175), (0.016, 0.000, 0.082), (0.0, -0.01, 0.02), 50.63, 6.75),
    6.65: ((0.370, -0.490, 0.270), (0.005, 0.020, 0.050), (0.0, 0.0, 0.02), 46.41, 6.75),
    10.98: ((0.770, -0.375, 0.250), (0.216, 0.012, 0.086), (0.23, -0.03, 0.07), 46.41, 6.75),
    14.65: BAR,
    17.91: ((0.211, -0.02, 0.489), (-0.313, 0.296, 0.233), (-0.313, 0.296, 0.2), 27.0, 6.75),
    20.45: ((0.241, -0.208, 0.423), (0.0, 0.0, 0.121), (0.0, 0.0, 0.1), 27.0, 6.75),
    22.95: ((-0.161, 0.021, 0.287), (0.0, 0.0, 0.096), (0.0, 0.0, 0.08), 27.0, 6.75),
    25.5: BAR,
    29.28: ((0.416, 0.18, 0.322), (-0.178, 0.0, 0.209), (-0.182, 0.0, 0.2), 27.0, 6.75),
    33.15: BAR,
    35.65: ((0.086, 0.037, 0.261), (-0.185, -0.225, 0.099), (-0.2, -0.2, 0.1), 27.0, 6.75),
    38.2: BAR,
}
VIEWS = {
    "ego": ((0.714, -0.007, 0.978), (0.017, 0.0, 0.064), (0.0, 0.0, 0.05), 27.0, 13.5),
    "wide": ((1.69, -0.47, 1.32), (0.0, 0.0, 0.19), (0.0, 0.0, 0.05), 27.0, 13.5),
}


def camera(stage, view, times):
    if view in VIEWS:
        shots = [VIEWS[view]] * len(times)
    else:
        shots = [list(SHOTS.values())[k] for k in np.searchsorted(list(SHOTS), times, "right") - 1]
    film_camera(stage, "/World/ReleaseCamera", *zip(*shots))


def cradle_pins(w, m):
    """The palm cradle's contact beads, drawn as rubber studs that reach back to the cradle plate."""
    w.parent = "/World/palm0"
    plate = m.geom("rest0_cap").pos[2]
    for i in range(m.ngeom):
        if m.geom(i).name.startswith(("rest0_lip", "rest0_end")):
            x, y, z = m.geom_pos[i]
            size = float(m.geom_size[i, 0])
            w.disk([x, y, (z + plate) / 2], size * 0.95, plate - z, INK, "rubber", n=24)
            bead = tm.creation.icosphere(subdivisions=3, radius=size * 1.03)
            w.mesh(bead.vertices + [x, y, z], bead.faces, INK, "rubber", smooth=True)


def install(w):
    """Board, urn and tool rests at their simulated places."""
    w.parent = "/World"
    bar.board(w, (BOARD[0], BOARD[1], 0.0), (2 * BOARD[2], 2 * BOARD[3], -TABLE))
    lever = bar.dispenser(w, SPOUT, TABLE, np.pi / 2)
    for x, y, _ in arms.BASE:
        w.disk([x, y, TABLE * 0.5], 0.101, -TABLE, STEEL, n=96)
    # Slotted HDPE knife rest with two shoes and a bored steel tool socket.
    x, y, z = CUTTER
    for sign in [-1, 1]:
        w.box([x + sign * 0.012, y, z - 0.011], [0.018, 0.197, 0.053], INK, "rubber")
        w.box([x + sign * 0.012, y, z + 0.016], [0.016, 0.195, 0.004], STEEL)
    w.box([x, y, (TABLE + z) * 0.5 - 0.008], [0.052, 0.214, z - TABLE - 0.016], INK, "satin")
    x, y, z = ROD
    w.disk([x, y, (z + TABLE) * 0.5], 0.046, z - TABLE, INK, "satin", n=96)
    socket = [(0.022, 0.0), (0.023, 0.031), (0.026, 0.032), (0.030, 0.028), (0.035, 0.001), (0.022, 0.0)]
    w.lathe([x, y, z], socket, STEEL, "metal")
    return lever


def project(v, section):
    rest = v / fruit.RADIUS
    if section:
        rest[:, 1:] /= np.sqrt(np.maximum(0.005, 1.0 - rest[:, 0:1] ** 2))
    return rest


def patches(stage, materials, meshes, pieces, i):
    for cut in (False, True):
        if not any((p[-1] == cut).any() for p in pieces):
            if cut in meshes:
                meshes[cut].GetVisibilityAttr().Set("invisible", i)
            continue
        x, f, rest = material_mesh(pieces, cut, project)
        uv = coordinates(rest, f, cut)
        if cut not in meshes:
            path = "/World/Pulp" if cut else "/World/Rind"
            meshes[cut] = surface(stage, path, x, f, materials[int(cut)], uv)
            meshes[cut].GetVisibilityAttr().Set("invisible", 0)
        m = meshes[cut]
        m.GetVisibilityAttr().Set("inherited", i)
        m.GetPointsAttr().Set(points(x), i)
        m.GetNormalsAttr().Set(points(normals(x, f)), i)
        m.GetFaceVertexCountsAttr().Set(
            Vt.IntArray.FromNumpy(np.full(len(f), 3, "i")), i
        )
        m.GetFaceVertexIndicesAttr().Set(
            Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel(), "i")), i
        )
        st = UsdGeom.PrimvarsAPI(m.GetPrim()).GetPrimvar("st")
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), "f")), i)


def export(file, r, indices, view):
    """Write the animated stage and return the path of its light stage."""
    w = Studio(file, len(indices))
    m, (model, art) = arms.build()
    w.pair(m, model, art, arms.BASE)
    # The common rig also contains a calibration handle for the meat demo.
    # This shot uses the green handle on the free blade in its place.
    del w.links[m.body("cleaver").id]
    for a, rot in enumerate(arms.MOUNT):
        w.parent = f"/World/palm{a}"
        start = -rot @ m.body(f"palm{a}").pos
        end = np.array([0.0, 0.0, 0.109 if a == 0 else 0.038])
        w.wire(np.linspace(start, end, 6), 0.018, bar.SATIN)
    cradle_pins(w, m)
    lever = install(w)
    mats = bar.lemon_materials(w)
    shop.build(w, mats[0])

    blade = w.node("/World/Cleaver")
    bar.cleaver(w, 0.182, 0.107, grip=GRIP, twist=HANDLE_TWIST)
    cup = w.node("/World/Tumbler")
    bar.tumbler(w, RADIUS, HEIGHT)
    tea = bar.Pool(w, RADIUS, HEIGHT)
    juice = bar.Pool(w, RADIUS, HEIGHT, juice=True)
    rod = w.node("/World/Pestle")
    bar.muddler(w, 0.277, HEAD)
    w.node("/World/Paper", PAPER)
    bar.paper_cup(w, PAPER_RADIUS, PAPER_HEIGHT, PAPER_BASE)
    paper = bar.Pool(w, PAPER_RADIUS, PAPER_HEIGHT, PAPER_BASE, True)
    jets = {}
    for name in ("fill", "pour"):
        w.node("/World/" + name)
        jets[name] = bar.Stream(w, SPOUT if name == "fill" else None)
    w.flush()
    w.s.RemovePrim("/World/cleaver")
    camera(w.s, view, r["time"][indices])
    # The spare fruit never takes part and has no contact with the hands, which reach through its
    # place while scooping. It is left out of the picture; the recording keeps it.
    owner = r["owner"].copy()
    owner[:, 1] = -1
    r = dict(r, owner=owner)
    d = mj.MjData(m)
    postures = arms.postures(m)
    meshes = {}
    for i, (k, pieces) in enumerate(
        surfaces(r, indices, radii=fruit.RADIUS, bottom=fruit.BOTTOM)
    ):
        q = r["q"][k]
        d.qpos[arms.hand.JOINTS] = q[:14]
        for a, post in enumerate(postures):
            b = 27 * a + 7
            v = q[14 + a]
            j = min(int(v), len(post) - 2)
            d.qpos[b : b + 20] = post[j] + (v - j) * (post[j + 1] - post[j])
        mj.mj_kinematics(m, d)
        for j, op in w.links.items():
            op.Set(matrix(d.xmat[j], d.xpos[j]), i)
        tool = r["tool"][k]
        rot = Rotation.from_quat(tool[:, 3:]).as_matrix()
        for op, p, R in zip((blade, cup, rod), tool, rot, strict=True):
            op.Set(matrix(R, p[:3]), i)
        lever.Set(float(-22.5 * r["sample"][k, 12]), i)
        state = r["liquid"][k]
        surface_n = rot[1].T @ state[:3]
        has_tea = state[5] > 1.0e-9 and state[9] > 1.0e-6
        juice.sample(
            i, surface_n, state[3] if not has_tea and state[5] > 1.0e-9 else -1.0
        )
        tea.sample(i, surface_n, state[3] if has_tea else -1.0)
        paper.sample(i, [0.0, 0.0, 1.0], state[4])
        for name, jet in jets.items():
            jet.sample(
                i, r[name + "_position"][k], r[name + "_amount"][k], r["tick"][k]
            )
        patches(w.s, mats, meshes, pieces, i)
    w.save()
    return w.environment


def photograph(files):
    """Add the lens falloff and fine grain of a camera to rendered frames."""
    rng = np.random.default_rng(7)
    for file in files:
        image = np.asarray(Image.open(file).convert("RGB"), np.float32)
        h, w = image.shape[:2]
        y, x = np.ogrid[-h / 2 : h / 2, -w / 2 : w / 2]
        falloff = np.cos(0.30 * np.hypot(x, y) / np.hypot(w / 2, h / 2)) ** 4
        grain = rng.normal(0.0, 1.7, (h, w, 1))
        yield np.rint(np.clip(image * falloff[..., None] + grain, 0, 255)).astype(np.uint8)


def shoot(r, output, *, python, view="hands", spp=64, width=1920, height=1080, device="cuda:0", preroll=0):
    """Render the recording, omitting optional cache warm-up frames from the encoded view."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    source, frames = output / f"{view}.usdc", range(len(r["q"]))
    raw = render_usd(
        source,
        output / view,
        environment=export(source, r, frames, view),
        studio_lights=False,
        background_color=(0.0, 0.0, 0.0),
        start=0,
        end=len(frames) - 1,
        fps=FILM_FPS,
        resolution=(width, height),
        samples=spp,
        denoise=True,
        max_bounces=10,
        python=Path(python) if python else None,
        device=device,
        write_png=True,
    )
    images = output / view / "rgb"
    files = sorted(images.glob("*.png"))[preroll:]
    film = encode_frames(photograph(files), output / f"{view}.mp4", FILM_FPS, crf=17)
    shutil.rmtree(images)
    raw.unlink()
    return film
