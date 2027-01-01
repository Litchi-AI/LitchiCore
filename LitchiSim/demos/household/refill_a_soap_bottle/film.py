"""Film a recorded refill in the washstand set.

Every pose comes from the OVRTX bundle of a finished run; surfaces are redrawn inside the recorded outlines and nothing is
simulated, interpolated or retimed.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdGeom
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial.transform import Rotation

from litchisim.render.finish import LUMA, encode_frames
from litchisim.render.ovrtx.bundle import load_bundle
from litchisim.render.ovrtx.film import film_camera, matrix, new_stage, omni_surface, set_points, write_mesh
from litchisim.render.ovrtx.solids import creased, smoothstep
from litchisim.render.ovrtx.stage import render_usd

from . import film_maps, film_parts, film_set
from .film_set import clear, metal, paint

EYE, TARGET, FOCUS = (-.240, -.880, .260), (-.022, .020, .116), (.010, .018, .150)
LENS, STOP = 58., 5.6
BIN_RADII = (.00055, .00095, .00145, .00205)                    # what the record's flow meshes are drawn with
CHAINS, NODES = 3, 120
GAP = .0032                                                     # segments farther apart than this were drawn apart
PEARL = (.01, .10, .18, .26, .29, .32)                          # light a pool scatters back, by depth; see ``pearl``
PARKED = np.array([0., 0., -3.])
LEAD, BLOCK = 2, 48                                             # frames rendered ahead of a block and dropped; block length


class Record:
    """Measured poses of a bundle, as 4x4 matrices per frame."""

    def __init__(self, bundle):
        self.manifest, self.root = load_bundle(bundle)
        self.objects = {item["name"]: item for item in self.manifest["objects"]}
        self.fps = float(self.manifest["fps"])
        with h5py.File(self.root / self.manifest["trajectory"]) as h:
            self.rows = h["world_from_object_xyzw"][:].astype(float)
        self.flow = [(item["index"], BIN_RADII[int(name.split("_")[1])])
                     for name, item in self.objects.items() if name.startswith("flow_")]

    def __len__(self):
        return len(self.rows)

    def pose(self, name):
        row = self.rows[:, self.objects[name]["index"]]
        pose = np.tile(np.eye(4), (len(row), 1, 1))
        pose[:, :3, :3], pose[:, :3, 3] = Rotation.from_quat(row[:, 3:]).as_matrix(), row[:, :3]
        return pose

    def base(self, name, height):
        """Poses of the body frame whose part ``name`` sits ``height`` up its axis."""
        pose = self.pose(name)
        pose[:, :3, 3] -= height * pose[:, :3, 2]
        return pose

    def mesh(self, name):
        stage = Usd.Stage.Open(str(self.root / self.objects[name]["asset"]))
        mesh = next(UsdGeom.Mesh(prim) for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh))
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        return creased(np.asarray(mesh.GetPointsAttr().Get(), float), faces, 32.)

    def stream(self, frame, outlet, surface):
        """Chains of (points, radii) through the recorded flow segments; a gap in the record stays a gap.

        ``outlet`` is the nozzle's mouth and ``surface`` the pose of what the jet lands on.
        """
        cells = np.array([(*self.rows[frame, index, :3], radius) for index, radius in self.flow
                          if self.rows[frame, index, 2] > -1.]).reshape(-1, 4)
        cells = cells[np.argsort(-cells[:, 2])]
        breaks = np.flatnonzero(np.linalg.norm(np.diff(cells[:, :3], axis=0), axis=1) > GAP) + 1
        chains = []
        for run in np.split(cells, breaks) if len(cells) else ():
            points, radii = run[:, :3], run[:, 3]
            step = np.diff(points, axis=0) if len(run) > 1 else np.array([[0., 0., -.0016]])
            points = np.vstack([points[0] - step[0] / 2, points, points[-1] + step[-1] / 2])
            radii = radii[[0, *range(len(run)), -1]]
            fed = np.linalg.norm(points[0] - outlet) < GAP      # still leaving the nozzle
            depth = (points[-1] - surface[:3, 3]) @ surface[:3, 2]
            wet = depth < GAP                                   # running into the pool
            if fed:
                points[0] = outlet + [0., 0., .0012]
            if wet:
                points = np.vstack([points, points[-1] - surface[:3, 2] * (max(depth, 0.) + .0003)])
                radii = np.r_[radii, radii[-1]]
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            t = np.linspace(0, s[-1], NODES)
            chord = points[0] + np.outer(t / s[-1], points[-1] - points[0])
            path = np.column_stack([np.interp(t, s, column) for column in points.T])
            path = chord + gaussian_filter1d(path - chord, .001 / t[1], axis=0, mode="nearest")
            radius = gaussian_filter1d(np.interp(t, s, radii), .0025 / t[1], mode="nearest")
            for free, ahead in ((not fed, t), (not wet, s[-1] - t)):
                if free:                                        # surface tension rounds a loose end
                    radius = radius * np.sqrt(np.clip(1 - np.clip(1 - ahead / np.maximum(radius, 1e-6), 0, 1) ** 2, 0, 1))
            chains.append((path, radius))
        return chains


def looks(maps):
    shell, steel, body, handled, label = (maps[k] for k in ("shell", "steel", "frosted", "handled_glass", "label"))
    cover = dict(geometry_normal_image=shell["normal"])
    return dict(
        frosted=clear((.90, .965, .94), .004, body["rough"], 1.5, weight=body["clear"], diffuse_reflection_color=[.80, .84, .82],
                      geometry_normal_image=body["normal"]),
        amber=clear((.70, .41, .10), .0021, handled["rough"], 1.52),
        store=clear((.95, .80, .42), .060, .02, 1.40),
        soap=clear((.975, .84, .36), .005, .02, 1.40, weight=.82, diffuse_reflection_color=[.84, .50, .11]),
        **{f"pool_{k}": clear((.975, .84, .36), .005, .02, 1.40, weight=1 - pearl, diffuse_reflection_color=[.88, .50, .09])
           for k, pearl in enumerate(PEARL)},
        green=clear((.80, .90, .85), .0021, handled["rough"], 1.52),
        tonic=clear((.72, .36, .12), .030, .02, 1.38),
        syrup=clear((.90, .66, .30), .030, .02, 1.38),
        paper=paint(label["colour"], .78, specular_reflection_weight=.4),
        black=paint([.017, .0175, .018], shell["rough"], **cover),
        rubber=paint([.030, .031, .032], .62),
        straw=paint([.62, .60, .55], .4),
        steel=metal([.62, .60, .57], steel["rough"]),
        shell=paint([.54, .54, .528], shell["rough"], **cover),
        joint=paint([.20, .205, .21], shell["rough"], **cover),
        mount=metal([.10, .102, .106], shell["rough"]),
        pad=paint([.36, .37, .385], .62, geometry_normal_image=shell["normal"]))


REPEAT = dict(black=.11, steel=film_maps.STEEL, shell=film_maps.SHELL, joint=film_maps.SHELL, mount=film_maps.SHELL, pad=.05)


def pearl(depth):
    """The entry of ``PEARL`` for a pool of this depth: a film on the glass is clear, a millimetre of soap is not."""
    return np.abs(np.array(PEARL) - .345 * (1 - np.exp(-depth / .0005))).argmin()


def finish(link):
    """The look of a robot link by its name in the record."""
    for part, look in (("tip_sensor", "pad"), ("mount", "mount"), ("proximal", "joint")):
        if part in link:
            return look
    return "shell"


def author(path, record, frames, maps):
    """Write the listed record frames, one per time code, with the camera."""
    stage = new_stage(path, frames=len(frames), fps=record.fps)
    film_camera(stage, "/World/Film", EYE, TARGET, FOCUS, LENS, STOP)
    # A line of sight through a filled bottle crosses ten faces; the renderer's default ends it, black, at six.
    product = stage.DefinePrim("/Render/Camera", "RenderProduct")
    product.CreateAttribute("omni:rtx:pt:limits:maxGlossyBounces", Sdf.ValueTypeNames.UInt).Set(16)
    materials = {name: omni_surface(stage, f"/World/Looks/{name}", **inputs) for name, inputs in looks(maps).items()}

    def mover(name, poses):
        xform = UsdGeom.Xform.Define(stage, f"/World/{name}")
        op = xform.AddTransformOp()
        for k, frame in enumerate(frames):
            op.Set(matrix(poses[frame]), k)

    def add(name, part, look):
        return write_mesh(stage, f"/World/{name}", *part, materials[look], tile=REPEAT.get(look, 1.))

    parts = film_parts
    mover("Donor", record.base("source_base", .004))
    for name, part, look in (("foot", parts.foot(), "rubber"), ("glass", parts.donor(), "amber"),
                             ("soap", parts.fill(.0458), "store"), ("label", parts.label(), "paper"), ("straw", parts.dip_tube(), "straw")):
        add(f"Donor/{name}", part, look)
    for name, source, part, look in (("Collar", "screw_collar", parts.collar(), "black"), ("Stem", "shaft", parts.stem(), "steel"),
                                     ("Head", "pump_pad", parts.pump_head(), "black")):
        mover(name, record.pose(source))
        add(f"{name}/skin", part, look)
    receiver = record.base("receiver_base", .002)
    mover("Receiver", receiver)
    add("Receiver/glass", parts.receiver(), "frosted")
    for i, tonic in enumerate(("tonic", "syrup")):
        mover(f"Spare_{i}", record.base(f"spare_fill_{i}", .034))
        add(f"Spare_{i}/glass", parts.donor(), "green")
        add(f"Spare_{i}/fill", parts.fill(.062), tonic)
        add(f"Spare_{i}/cap", parts.cap().moved((0., 0., .163)), "steel")

    pool, head = record.pose("fill_surface"), record.pose("pump_pad")
    idle = PARKED + np.outer(np.arange(NODES), [0., 0., -.001]), np.full(NODES, 1e-4)
    pools, ropes = [None] * len(PEARL), [None] * CHAINS
    for k, frame in enumerate(frames):
        body, floor = receiver[frame], receiver[frame] @ [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, .004], [0, 0, 0, 1]]
        filled = pool[frame, 2, 3] > -1.
        level = (pool[frame, :3, 3] - body[:3, 3]) @ body[:3, 2] if filled else 0.
        rest = parts.turned(parts.pool_outline(level), parts.RECEIVER_HEIGHT, 96, 180.)    # one topology for every level
        shade = pearl(level - .004) if filled else None
        for j in range(len(PEARL)):
            part = rest.moved(body[:3, 3], body[:3, :3]) if j == shade else rest.moved(PARKED)
            if pools[j] is None:
                pools[j] = add(f"Pool_{j}", part, f"pool_{j}")
            set_points(pools[j], part.v, part.n, k)
        outlet = head[frame] @ [parts.NOZZLE_X, 0., parts.OUTLET_Z, 1.]
        chains = record.stream(frame, outlet[:3], pool[frame] if filled else floor)
        if len(chains) > CHAINS:
            raise ValueError(f"frame {frame} has {len(chains)} separate pieces of stream")
        for j, (points, radius) in enumerate(chains + [idle] * (CHAINS - len(chains))):
            rope = parts.rope(points, radius)
            if ropes[j] is None:
                ropes[j] = add(f"Stream_{j}", rope, "soap")
            set_points(ropes[j], rope.v, rope.n, k)
    for name in record.objects:
        if name.endswith("_skin"):
            mover(f"Hand/{name}", record.pose(name))
            add(f"Hand/{name}/skin", record.mesh(name), finish(name))
    stage.GetRootLayer().Save()
    return path


def graded(rgb, frame):
    """The finishing pass on one uint8 image: faint halation, a gentle contrast curve, lens falloff and fine grain."""
    x = rgb.astype(np.float32) / 255
    h, w = x.shape[:2]
    bright = gaussian_filter(np.clip(x[::4, ::4] - .80, 0, 1), (h * .0022, h * .0022, 0))
    glow = np.dstack([Image.fromarray(channel).resize((w, h), Image.BILINEAR) for channel in np.moveaxis(bright, 2, 0)])
    x = 1 - (1 - x) * (1 - .08 * glow)
    x += .14 * (smoothstep(x) - x)
    luma = x @ LUMA
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    x *= (1 - .13 * (((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (w * w / 4 + h * h / 4)) ** 1.3)[..., None]
    grain = gaussian_filter(np.random.default_rng(1000 + frame).standard_normal((h, w), np.float32), .55 * h / 1080)
    x += (.007 * grain / grain.std() * (1 - .6 * np.abs(2 * luma - 1)))[..., None]
    return np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)


def workspace(record, work, **settings):
    """The directory in ``work`` for this record, this code and these settings; a change to any of them gives another one."""
    shared = [Path(inspect.getfile(used)) for used in (encode_frames, film_camera, creased, render_usd)]
    code = [Path(module.__file__) for module in (film_maps, film_parts, film_set)]
    data = [record.root / name for name in (record.manifest["trajectory"], *(item["asset"] for item in record.objects.values()))]
    digest = hashlib.sha256(json.dumps([record.manifest, settings], sort_keys=True).encode())
    for file in (Path(__file__), *code, *shared, shared[-1].with_name("usd_worker.py"), *data):
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return Path(work).resolve() / digest.hexdigest()[:16]


def shoot(bundle, work, *, frames=None, size=(1920, 1080), oversample=1.5, samples=32, bounces=16, device="cuda:0"):
    """Render the listed record frames (default all) and return their PNG plates.

    Plates are kept in a ``workspace`` and reused only from there. Each call that renders writes its stages and raw frames to a
    new ``run_*`` directory beside them, so what an earlier or interrupted call left is never cleared.
    """
    record = Record(bundle)
    frames = list(range(len(record))) if frames is None else list(frames)
    work = workspace(record, work, size=list(size), oversample=oversample, samples=samples, bounces=bounces)
    plates = work / "plates"
    plates.mkdir(parents=True, exist_ok=True)
    finished = [plates / f"{frame:06d}.png" for frame in frames]
    missing = [frame for frame, png in zip(frames, finished) if not png.exists()]
    if not missing:
        return finished
    run = Path(tempfile.mkdtemp(prefix="run_", dir=work))
    maps = {name: {channel: Path(os.path.relpath(file, run)) for channel, file in files.items()}
            for name, files in film_maps.build(work / "maps").items()}
    environment = film_set.build(run / "washstand.usdc", maps)
    wide = tuple(2 * round(side * oversample / 2) for side in size)
    for block in (missing[i:i + BLOCK] for i in range(0, len(missing), BLOCK)):
        lead = [abs(block[0] - k) for k in range(LEAD, 0, -1)]
        source = author(run / f"from_{block[0]:06d}.usdc", record, lead + block, maps)
        shot = run / f"shot_{block[0]:06d}"
        render_usd(source, shot, start=0, end=len(lead + block) - 1, fps=record.fps, resolution=wide, samples=samples,
                   max_bounces=bounces, camera_name="Film", device=device, denoise=True, write_png=True,
                   path_tracing_caches=False, texture_streaming=False, environment=environment, studio_lights=False,
                   background_color=None)
        images = sorted((shot / "rgb").glob("*.png"))[len(lead):]
        for frame, png in zip(block, images, strict=True):
            Image.open(png).convert("RGB").resize(size, Image.LANCZOS).save(plates / f"{frame:06d}.png")
    return finished


def cut(plates, output, fps, *, crf=16):
    """Grade the plates and encode them in order at the record's own rate."""
    images = ((graded(np.asarray(Image.open(png).convert("RGB")), int(png.stem)) for png in plates))
    return encode_frames(images, output, fps, crf=crf)
