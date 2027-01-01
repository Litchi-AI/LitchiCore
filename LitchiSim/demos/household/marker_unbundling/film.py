"""Film the recorded action on the working desk: replay, one continuous camera move, grade and encode.

Every picture shows one recorded state. The record holds 100 states per second and the film uses every
second one at 50 fps, so nothing is interpolated and the action keeps its real speed.
"""

import hashlib
import inspect
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from PIL import Image
from pxr import UsdGeom
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter

from demos.industrial.insole_trimming.replay import DATA, surface
from litchisim.render.finish import LUMA, encode_frames, encoded, exposure, save_map
from litchisim.render.ovrtx.film import film_camera, matrix, set_points, write_mesh
from litchisim.render.ovrtx.solids import creased, grid_faces, unit
from litchisim.render.ovrtx.stage import render_usd

from . import desk as room
from .scene import BAND, N, create

FPS = 50
SIZE = 1920, 1080
FINER = 1.5  # rendered pixels per film pixel along each side
SAMPLES = 32  # the most OVRTX traces in one submission; moving geometry can restart a second one for ever
LEAD = 18  # moments before every take, see ``shoot``
CUTS = 66, 178  # takes start here, in fast camera moves: a new take can differ by 0.5 of 255 from a settled one
FINE, AROUND = 8, 20  # band sections per simulated node and points around the cord
# Printed maker's marks of the arm covers take the finish of the part they sit on.
LETTERS = {0: ("cover", "joint"), 5: ("joint", "cover"), 6: ("cover", "joint"), 7: ("cover", "joint")}
MARK = 6, 0.045  # link whose cover carries a black emblem, and the height above which its dark parts are only that
# Finish of a hand part by the first key found in its body and mesh name; all others are the moulded shell.
HAND = (("elastomer", "pad"), ("sensor", "pad"), ("flange", "joint"), ("_VL", "joint"),
        ("MP_visual", "anodised"), ("PP_visual", "alloy"))

# Camera keys over the 5.5 s action: time, eye, aim, focal length in mm and f-number.
CAMERA = np.array([
    (0.0, 0.44, 1.08, 0.56, 0.070, -0.05, 0.115, 43.0, 5.0),
    (1.0, 0.36, 0.94, 0.47, 0.045, -0.01, 0.085, 52.0, 5.0),
    (2.0, 0.26, 0.80, 0.39, 0.022, 0.00, 0.152, 70.0, 5.6),
    (3.1, 0.24, 0.79, 0.38, 0.034, 0.00, 0.152, 70.0, 5.6),
    (4.0, 0.26, 0.82, 0.42, 0.062, -0.01, 0.095, 61.0, 5.6),
    (5.5, 0.28, 0.84, 0.45, 0.060, -0.02, 0.040, 60.0, 5.6),
])


def load(folder):
    """Every second recorded state with its model and band nodes."""
    with np.load(folder / "record.npz") as solved:
        state = solved["qpos"][::2].copy()
        model, band = create(1 / float(solved["hz"]), float(solved["shift"]))
    return model, state, band.origin + state[:, -3 * N :].reshape(len(state), N, 3)


def covers(link):
    """Yield (finish, triangles) of one Franka link, sorted by the colours of the CAD model."""
    path = DATA / f"robots/dual_fr3_linker_l20/meshes/fr3v2/visual/link{link}.dae"
    sorted_ = {}
    lettering, ground = LETTERS.get(link, (None, None))
    for part in trimesh.load(path, force="scene", process=False).dump():
        rgb = np.asarray(part.visual.material.main_color[:3], float) / 255
        if np.ptp(rgb) > 0.3:
            continue  # tiny coloured service marks
        finish = "joint" if rgb.mean() < 0.2 else "trim" if rgb.mean() < 0.8 else "cover"
        pieces = [part]
        emblem = link == MARK[0] and finish == "joint"
        if finish == lettering or emblem:
            part.merge_vertices(merge_norm=True, merge_tex=True)
            pieces = part.split(only_watertight=False)
        for piece in pieces:
            letter = finish == lettering and piece.extents.max() < 0.05
            hidden = "cover" if emblem and piece.centroid[2] > MARK[1] else ground if letter else finish
            sorted_.setdefault(hidden, []).append(piece.triangles)
    for finish, triangles in sorted_.items():
        yield finish, np.concatenate(triangles)


def add_bodies(desk, model, states):
    """Arms, hands and markers under one moving frame per simulated body."""
    links = {}

    def frame(body):
        if body not in links:
            links[body] = f"/World/Moving/{model.body(body).name}"
        return links[body]

    for link in range(8):
        for finish, triangles in covers(link):
            part = creased(triangles.reshape(-1, 3), np.arange(3 * len(triangles)).reshape(-1, 3), 38.0)
            for side in ("left", "right"):
                desk.add(finish, part, parent=frame(model.body(f"{side}_fr3v2_link{link}").id))
    for i in range(model.ngeom):
        body = model.geom_bodyid[i]
        name = model.body(body).name
        hidden = model.geom_contype[i] or model.geom_conaffinity[i] or model.geom_rgba[i, 3] < 0.1
        if hidden or not name.startswith(("left_", "right_")):
            continue
        label = model.mesh(model.geom_dataid[i]).name
        finish = next((x for key, x in HAND if key in label + name), "hand")
        desk.add(finish, creased(*surface(model, i), 38.0), parent=frame(body))
    for name in room.PENS:
        room.add_marker(desk, name, frame(model.body(name).id))

    data = mj.MjData(model)
    poses = {body: np.tile(np.eye(4), (len(states), 1, 1)) for body in links}
    for k, q in enumerate(states):
        data.qpos[:] = q
        mj.mj_kinematics(model, data)
        for body, pose in poses.items():
            pose[k, :3, :3], pose[k, :3, 3] = data.xmat[body].reshape(3, 3), data.xpos[body]
    for body, path in links.items():
        transform = UsdGeom.Xform.Define(desk.stage, path).AddTransformOp()
        for k, pose in enumerate(poses[body]):
            transform.Set(matrix(pose), k)


def band_frames(nodes):
    """Centre line, tangent-frame normals and binormals of the closed cord in every state.

    The frame follows the material: it is carried along the cord without twist, the closing angle is
    spread over the loop, and the starting direction is carried from one state to the next. The surface
    map therefore neither slides nor spins.
    """
    s = np.arange(N * FINE + 1) / FINE
    start = np.array([1.0, 0.0, 0.0])
    lines, sides, ups = [], [], []
    for raw in nodes:
        curve = CubicSpline(np.arange(N + 1), np.vstack([raw, raw[:1]]), bc_type="periodic")
        p, t = curve(s), unit(curve(s, 1))
        start = unit(start - t[0] * (t[0] @ start))
        x = [start]
        for d in t[1:]:
            x.append(unit(x[-1] - d * (d @ x[-1])))
        x = np.array(x)
        y = np.cross(t, x)
        gap = np.arctan2(start @ y[-1], start @ x[-1]) * (s / s[-1])[:, None]
        lines.append(p)
        sides.append(np.cos(gap) * x + np.sin(gap) * y)
        ups.append(np.cos(gap) * y - np.sin(gap) * x)
    return np.array(lines), np.array(sides), np.array(ups)


def add_band(desk, frames, index):
    line, side, up = (x[index] for x in frames)
    a = np.linspace(0, 2 * np.pi, AROUND + 1)[:, None]
    n = side[:, :, None] * np.cos(a) + up[:, :, None] * np.sin(a)
    v = line[:, :, None] + BAND * n
    rows = line.shape[1]
    u, w = np.meshgrid(np.linspace(0, 1, rows), np.linspace(0, 1, AROUND + 1), indexing="ij")
    f = grid_faces(rows, AROUND + 1)
    mesh = write_mesh(desk.stage, "/World/Band", v[0].reshape(-1, 3), f, n[0].reshape(-1, 3),
                      np.c_[u.ravel(), w.ravel()], desk.finishes["band"][0])
    for k in range(len(v)):
        set_points(mesh, v[k].reshape(-1, 3), n[k].reshape(-1, 3), k)


def add_camera(desk, times):
    """One move that follows the lift, holds on the pull and eases back while the hands let go."""
    key = PchipInterpolator(CAMERA[:, 0], CAMERA[:, 1:])(np.clip(times, 0, CAMERA[-1, 0]))
    eye, aim = key[:, :3], key[:, 3:6]
    film_camera(desk.stage, "/World/FilmCamera", eye, aim, aim + (0.0, 0.03, -0.015), key[:, 6], key[:, 7])


def shrink(light, size):
    """Average a linear picture down to the film size."""
    return np.dstack([np.asarray(Image.fromarray(x).resize(size, Image.BICUBIC)) for x in np.moveaxis(light, 2, 0)])


def identity(maps, record, size, lead):
    """Name a set of frames by what decides the pictures: code, maps, recorded states and settings."""
    _, states, nodes = record
    seen = hashlib.sha256(repr((tuple(size), lead, FPS, FINER, SAMPLES, states.shape)).encode())
    code = (create, room, room.textures, load, surface, encoded, film_camera, creased, render_usd)
    for path in [*map(inspect.getfile, code), *sorted(x for kinds in maps.values() for x in kinds.values())]:
        seen.update(Path(path).name.encode() + Path(path).read_bytes())
    seen.update(states.tobytes() + nodes.tobytes())
    return seen.hexdigest()[:16]


def shoot(folder, maps, record, frames, *, size=SIZE, lead=LEAD, python=None):
    """Render the missing film frames as linear pictures ``NNNN.png`` and return the directory that holds them.

    That directory is ``folder/IDENTITY``, so frames of another size, record or look are never taken for these.
    Every take is built in a new directory beside the maps and stays there.

    The first frame of a run has coarse textures and the next dozen settle by 1-2%, so every take starts
    with the moments before its first frame and drops them. The very first take runs up to the opening
    from the states that follow it, in reverse.
    """
    model, states, nodes = record
    folder = folder / identity(maps, record, size, lead)
    folder.mkdir(parents=True, exist_ok=True)
    todo = [k for k in frames if not (folder / f"{k:04d}.png").exists()]
    if not todo:
        return folder
    beside = maps["oak"]["color"].parents[1]  # a stage names its maps as ../maps
    cord = band_frames(nodes)
    breaks = [i for i in range(1, len(todo)) if todo[i] != todo[i - 1] + 1 or todo[i] in CUTS]
    for a, b in zip([0, *breaks], [*breaks, len(todo)]):
        take = todo[a:b]
        moments = np.r_[np.arange(take[0] - lead, take[0]), take]
        index = np.abs(moments)
        work = Path(tempfile.mkdtemp(prefix=f"take_{take[0]:04d}_", dir=beside))
        desk = room.build(work, maps, len(moments), FPS)
        add_bodies(desk, model, states[index])
        add_band(desk, cord, index)
        add_camera(desk, index / FPS)
        desk.save()
        render_usd(work / "stage.usdc", work / "render", start=0, end=len(moments) - 1, fps=FPS,
                   resolution=tuple(2 * round(FINER * x / 2) for x in size), samples=SAMPLES, max_bounces=8,
                   denoise=True, camera_name="FilmCamera", python=python, write_png=True,
                   environment=work / "lights.usda", studio_lights=False, background_color=None)
        images = sorted((work / "render/rgb").glob("*.png"))[lead:]
        for k, image in zip(take, images, strict=True):
            whole = save_map(work / f"{k:04d}.png", encoded(shrink(exposure([image]), size)))
            whole.replace(folder / whole.name)  # an interrupted write never looks like a finished frame
        print(f"frames {take[0]}-{take[-1]} of {len(states)}", flush=True)
    return folder


def grade(path, seed):
    """Print one frame: exposure, a soft shoulder, faint halation, vignette and fine grain."""
    light = exposure([path])
    h, w = light.shape[:2]
    glow = np.maximum(light - 0.80, 0)
    light = light + gaussian_filter(glow, (0.008 * h, 0.008 * h, 0)) * np.float32([0.30, 0.20, 0.14])
    y, x = np.mgrid[-1:1:h * 1j, -1:1:w * 1j].astype(np.float32)
    light = light * (1 - 0.13 * (x * x + 0.5 * y * y) / 1.5)[..., None]
    out = encoded(np.where(light < 0.7, light, 0.7 + 0.3 * np.tanh((light - 0.7) / 0.3)))
    out = out + 0.10 * (out - 0.5) * 4 * out * (1 - out)
    grain = gaussian_filter(np.random.default_rng(seed).standard_normal((h, w)), 0.6 * h / 1080)
    grey = np.clip(out @ LUMA, 0, 1)
    out = out + (0.006 * grain / grain.std() * (0.35 + 1.3 * np.sqrt(grey * (1 - grey))))[..., None]
    return np.round(255 * np.clip(out, 0, 1)).astype(np.uint8)


def film(folder, python=None):
    """Render the whole recorded action to ``folder/film/demo.mp4``.

    Maps, stages and raw pictures of every run stay in its own ``film/work_*``. A finished film is not replaced.
    """
    out = folder / "film"
    movie = out / "demo.mp4"
    if movie.exists():
        raise FileExistsError(f"refusing to overwrite {movie}")
    record = load(folder)
    out.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="work_", dir=out))
    maps = room.bake(work / "maps")
    count = len(record[1])
    frames = shoot(out / "frames", maps, record, range(count), python=python)
    pictures = (grade(frames / f"{k:04d}.png", k) for k in range(count))
    return encode_frames(pictures, work / "demo.mp4", FPS, crf=16).rename(movie)
