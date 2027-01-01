"""Film a recorded launch in the playroom: every frame shows one recorded pose of every object."""

import hashlib
import json
from pathlib import Path
import tempfile

import h5py
import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy.ndimage import gaussian_filter1d

from litchisim.render.finish import encode_frames
from litchisim.render.ovrtx.film import film_camera
from litchisim.render.ovrtx.solids import Part, box_uv, creased, unit

from . import finishes, playroom

LEAD = 3                                            # frames rendered and dropped while a take settles
FOCUS, LENS_MM, F_STOP = (0.0, -0.036, 0.04), 50.0, 7.1   # the lens stays focused on the near wheels
# One continuous shot: seconds, eye and aim. It closes in while the car is wound back, then drifts along with the run.
SHOT = ((0.0, (0.110, -0.955, 0.310), (0.048, 0.05, 0.096)),
        (2.7, (0.000, -0.800, 0.235), (-0.020, 0.04, 0.076)),
        (5.2, (0.175, -0.810, 0.225), (0.125, 0.04, 0.066)))

LOOKS = dict(oak="table", study_wall="wall", sill="trim", bodywork="body", cabin="cabin", bumper="chrome")
CREASE = dict(r_panda_link0_visual_0=52, r_panda_link7_visual_0=52)


def look_of(name):
    """Material of a recorded object."""
    if name in LOOKS:
        return LOOKS[name]
    robot = (("link0", "graphite"), ("link7", "graphite"), ("panda", "shell"), ("coupler", "coupler"), ("tip_sensor", "pad"),
             ("distal", "joint"), ("abd", "joint"), ("", "hand"))
    car = (("window", "glazing"), ("windscreen", "glazing"), ("lamp", "lamp"), ("spoke", "spoke"), ("hub", "hub"), ("", "tyre"))
    return next(look for key, look in (robot if name.startswith("r_") else car) if key in name)


def define_finishes(room):
    maps = room.folder / "maps"
    f = finishes
    for name, seed, base, size, roundel in (("body", 21, (0.50, 0.026, 0.010), (0.065, 0.033, 0.018), (0.0, 0.0030, 0.0064)),
                                            ("cabin", 22, (0.72, 0.30, 0.012), (0.037, 0.0255, 0.022), None)):
        room.finish(name, f.PAINT_SPAN, f.paint(maps, name, seed, base, size, roundel), specular_reflection_weight=0.4,
                    specular_reflection_roughness=0.42, coat_weight=1.0)
    room.finish("glazing", diffuse_reflection_color=(0.006, 0.012, 0.016), specular_reflection_roughness=0.05,
                coat_weight=1.0, coat_roughness=0.03)
    room.finish("lamp", diffuse_reflection_color=(0.78, 0.70, 0.50), specular_reflection_roughness=0.12, coat_weight=1.0,
                coat_roughness=0.04)
    room.finish("trim", diffuse_reflection_color=(0.030, 0.031, 0.034), specular_reflection_roughness=0.46, round_edges_radius=0.0008)
    room.finish("chrome", diffuse_reflection_color=(0.78, 0.78, 0.77), metalness=1.0, specular_reflection_roughness=0.13,
                round_edges_radius=0.0012)
    room.finish("spoke", diffuse_reflection_color=(0.80, 0.80, 0.78), metalness=1.0, specular_reflection_roughness=0.20,
                round_edges_radius=0.0003)
    room.finish("hub", 0.022, f.hub(maps, 0.011), specular_reflection_weight=0.9)
    room.finish("tread", (2 * np.pi * 0.019, 0.011), f.tread(maps, 2 * np.pi * 0.019, 0.011), specular_reflection_weight=0.5,
                round_edges_radius=0.0011)
    room.finish("sidewall", 0.038, f.sidewall(maps, 0.019), specular_reflection_weight=0.5, round_edges_radius=0.0011)
    shell = f.shell(maps, "shell", 61, 5e-6, 7)
    cast = f.shell(maps, "cast", 63, 1.6e-5, 4)
    room.finish("shell", 0.08, shell, diffuse_reflection_color=(0.66, 0.655, 0.63), specular_reflection_weight=0.8)
    room.finish("hand", 0.08, shell, diffuse_reflection_color=(0.47, 0.475, 0.48), specular_reflection_weight=0.9)
    room.finish("joint", 0.08, cast, diffuse_reflection_color=(0.30, 0.31, 0.325), specular_reflection_weight=0.9)
    room.finish("graphite", 0.08, cast, diffuse_reflection_color=(0.045, 0.050, 0.056), round_edges_radius=0.003)
    room.finish("coupler", 0.08, cast, diffuse_reflection_color=(0.09, 0.30, 0.40), metalness=0.85, round_edges_radius=0.0008)
    room.finish("pad", diffuse_reflection_color=(0.155, 0.260, 0.350), specular_reflection_roughness=0.55)


def surfaces(name, v, f):
    """The recorded triangles of one object with render normals and texture coordinates, by material."""
    look = look_of(name)
    if look == "tyre" or look == "hub":
        part = creased(v, f, 40)
        cap = np.abs(part.n[:, 2]) > 0.5
        flip = np.where(part.n[:, 2] > 0, 1.0, -1.0)
        uv = np.c_[flip * part.v[:, 0], part.v[:, 1]] + v[:, 0].max()
        if look == "hub":
            return [("hub", part._replace(uv=uv))]
        turn = np.arctan2(part.v[:, 1], part.v[:, 0]).reshape(-1, 3)
        turn = np.where(turn < turn.max(1, keepdims=True) - np.pi, turn + 2 * np.pi, turn).ravel()
        around = np.c_[turn * v[:, 0].max(), part.v[:, 2] - v[:, 2].min()]
        return [(material, Part(part.v[rows], np.arange(rows.sum()).reshape(-1, 3), part.n[rows], coordinates[rows]))
                for material, rows, coordinates in (("sidewall", cap, uv), ("tread", ~cap, around))]
    if look in ("body", "cabin", "glazing", "lamp"):          # ellipsoids: exact normals, flat paint projections
        p = v[f].reshape(-1, 3)
        flat = np.repeat(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), 3, 0)
        side = np.abs(flat[:, 1]) > 0.75 * np.abs(flat[:, 2])
        quarter = finishes.PAINT_SPAN / 4
        uv = np.where(side[:, None], np.c_[np.where(flat[:, 1] > 0, -1, 1) * p[:, 0], p[:, 2] + quarter], np.c_[p[:, 0], p[:, 1] + 3 * quarter])
        return [(look, Part(p, np.arange(len(p)).reshape(-1, 3), unit(p / np.abs(v).max(0) ** 2), uv + [2 * quarter, 0]))]
    part = creased(v, f, CREASE.get(name, 38))
    if look == "table":
        part = part._replace(uv=part.uv - [finishes.TABLE_X[0], finishes.TABLE_Y[0]])
    if look == "wall":
        part = part._replace(uv=np.where(np.abs(part.n[:, 1:2]) > 0.5, part.v[:, [0, 2]], box_uv(part.v, part.n)))
    return [(look, part)]


def replay(room, bundle):
    """Write every recorded object with its recorded points and poses; return the poses."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    with h5py.File(bundle / manifest["trajectory"]) as record:
        poses = record["world_from_object_xyzw"][:]
    for item in manifest["objects"]:
        asset = Usd.Stage.Open(str(bundle / item["asset"]))
        mesh = UsdGeom.Mesh(asset.GetPrimAtPath("/Asset/Geometry"))
        v = np.array(mesh.GetPointsAttr().Get(), float)
        f = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        path = f"/World/Record/{item['prim_name']}"
        xform = UsdGeom.Xform.Define(room.stage, path)
        place, orient = xform.AddTranslateOp(), xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        for frame, (*p, x, y, z, w) in enumerate(poses[:, item["index"]].astype(float)):
            place.Set(Gf.Vec3d(*map(float, p)), frame)
            orient.Set(Gf.Quatd(float(w), float(x), float(y), float(z)), frame)
        for material, part in surfaces(item["name"], v, f):
            room.write(f"{path}/{material}", material, part)
    return poses


def camera_path(frames, fps):
    """Eye and aim of every frame, eased so that the camera never starts or stops abruptly."""
    clock, keys = np.arange(frames) / fps, [key[0] for key in SHOT]
    return [gaussian_filter1d(np.stack([np.interp(clock, keys, axis) for axis in zip(*(key[k] for key in SHOT))], 1),
                              0.44 * fps, axis=0, mode="nearest") for k in (1, 2)]


def author(bundle, folder):
    """Write the film stage, its lights and its maps into ``folder``."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    room = playroom.build(folder, manifest["frames"], float(manifest["fps"]))
    define_finishes(room)
    replay(room, bundle)
    film_camera(room.stage, "/World/FilmCamera", *camera_path(manifest["frames"], manifest["fps"]), FOCUS, LENS_MM, F_STOP)
    room.save()


def takes(missing, size):
    """Split the missing frames into runs of consecutive frames of at most ``size``."""
    runs = []
    for frame in missing:
        if runs and frame == runs[-1][-1] + 1 and len(runs[-1]) < size:
            runs[-1].append(frame)
        else:
            runs.append([frame])
    return runs


def edition(bundle):
    """Name of the working folder of this record and this look; a change to either gives another name."""
    look = [Path(__file__).with_name(name) for name in ("film.py", "finishes.py", "playroom.py")]
    record = sorted(path for path in bundle.rglob("*") if path.is_file())
    names = [path.name for path in look] + [path.relative_to(bundle).as_posix() for path in record]
    digests = [hashlib.sha256(path.read_bytes()).hexdigest() for path in look + record]
    return hashlib.sha256(json.dumps([names, digests]).encode()).hexdigest()[:16]


def shoot(bundle, folder, *, resolution, samples, frames=None, take=44, device="cuda:0", python=None):
    """Render the missing frames of the film and return the pictures, in order.

    Each record and look has its own folder below ``folder``, and each take its own folder in there. Nothing is deleted.
    """
    from litchisim.render.ovrtx.stage import render_usd

    manifest = json.loads((bundle / "manifest.json").read_text())
    root, folder = folder, folder / edition(bundle)
    if not folder.is_dir():                         # it gets its name once complete, so an interrupted one is never reused
        draft = Path(tempfile.mkdtemp(prefix="draft-", dir=root))
        author(bundle, draft)
        draft.rename(folder)
    pictures = folder / "frames_{}x{}_{}".format(*resolution, samples)
    pictures.mkdir(exist_ok=True)
    wanted = [k for k in (frames if frames is not None else range(manifest["frames"]))]
    missing = [k for k in wanted if not (pictures / f"{k:06d}.png").is_file()]
    for run in takes(missing, take):
        first, scratch = max(0, run[0] - LEAD), Path(tempfile.mkdtemp(prefix=f"take-{run[0]:06d}-", dir=folder))
        render_usd(folder / "stage.usdc", scratch, start=first, end=run[-1], fps=float(manifest["fps"]), resolution=resolution,
                   samples=samples, denoise=True, path_tracing_caches=False, texture_streaming=False, camera_name="FilmCamera",
                   device=device, python=python, write_png=True, environment=folder / "lights.usda", studio_lights=False)
        for k in run:
            (scratch / f"rgb/{k:06d}.png").replace(pictures / f"{k:06d}.png")
    return [pictures / f"{k:06d}.png" for k in wanted]


def encode(pictures, output, fps):
    from PIL import Image

    return encode_frames((np.asarray(Image.open(path).convert("RGB")) for path in pictures), Path(output), fps, crf=15)
