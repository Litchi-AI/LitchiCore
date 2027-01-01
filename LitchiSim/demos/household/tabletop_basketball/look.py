"""OVRTX presentation from saved physical states."""

import hashlib
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

from litchisim.render.finish import LUMA, encode_frames, encoded, exposure
from litchisim.render.ovrtx.film import film_camera
from litchisim.render.ovrtx.solids import smoothstep
from litchisim.render.ovrtx.stage import render_usd

from .court import court
from .finishes import OAK, Studio, define
from .net import Mesh
from .objects import basketball, launch, stitches
from .room import DATA, furnish, robots
from .scene import HZ, model

LENS = 38.0, 36.0, 38.0  # full-frame millimetres for each view
STOP = 10.0, 14.0, 10.0
RUN_IN = 3  # samples rendered ahead of every part and thrown away
PART = 40  # film frames in one renderer session
DITHER = np.array([[-1, -3], [3, -1], [1, 3], [-3, 1]]) / 8  # pixels


def view(t, mode):
    def smooth(x):
        a = np.clip(x, 0.0, 1.0)
        return a * a * (3.0 - 2 * a)

    def shift(a, b, u):
        return (1 - u[:, None]) * a + u[:, None] * b

    u = smooth((t - 0.15) / 2.3)
    if mode == 0:
        target = shift([0.026, 0, 0.151], [0.019, 0, 0.150], u)
        delta = shift([0.539, -0.69, 0.271], [0.451, -0.666, 0.259], u)
    elif mode == 1:
        near = smooth((t - 1.06) / 0.52)
        ret = smooth((t - 1.71) / 0.98)
        keys = np.array(
            [
                [0, 0.158, 0.13],
                [0.48, 0.156, 0.127],
                [0.98, 0.145, 0.111],
                [1.105, 0.139, 0.118],
                [1.175, 0.116, 0.164],
                [1.245, 0.061, 0.227],
                [1.355, -0.036, 0.257],
                [1.475, -0.125, 0.247],
                [1.555, -0.151, 0.224],
                [1.715, -0.157, 0.179],
                [1.895, -0.14, 0.118],
                [2.08, -0.088, 0.092],
                [2.39, -0.022, 0.083],
                [3.5, 0.001, 0.08],
            ]
        )
        h, z = PchipInterpolator(keys[:, 0], keys[:, 1:], axis=0)(t).T
        target = np.c_[h, h * 0, z]
        delta = shift([0.081, -0.306, 0.091], [0.216, -0.3, 0.126], near) + shift(
            [0, 0, 0], [0.075, -0.114, 0.142], ret
        )
    else:
        target = shift([0.017, 0, 0.157], [0.007, 0, 0.154], u)
        delta = shift([0.213, -0.691, 0.404], [0.33, -0.640, 0.40], u)
    return target + delta, target


def author(data, folder, times, mode, width, fps, moments, maps):
    """Write the stage. Each film frame holds a few consecutive recorded states."""
    ids = np.rint(np.asarray(times) * HZ).astype(int)[:, None] + np.arange(moments)
    ids = np.r_[ids[0, 0] - np.arange(RUN_IN, 0, -1), ids.ravel()]
    ids = ids.clip(0, len(data["poses"]) - 1)
    poses = data["poses"][ids]
    net = Mesh()
    sc = Studio(folder, maps, model(net=net), poses, fps)
    define(sc)
    furnish(sc)
    robots(sc)
    court(sc)
    launch(sc, poses[:, int(data["hinge"])])
    stitches(sc, poses, net)
    basketball(sc)
    clock = np.r_[np.full(RUN_IN, times[0]), np.repeat(times, moments)]
    eye, target = view(clock, mode)
    # The lens moves by less than a pixel between samples, which smooths edges.
    step = DITHER[(np.arange(len(clock)) - RUN_IN) % len(DITHER)]
    ahead = target - eye
    pixel = np.linalg.norm(ahead, axis=1) * 36 / LENS[mode] / width
    right = np.cross(ahead, [0, 0, 1])
    right /= np.linalg.norm(right, axis=1)[:, None]
    up = np.cross(right, ahead)
    up /= np.linalg.norm(up, axis=1)[:, None]
    shift = pixel[:, None] * (step[:, :1] * right + step[:, 1:] * up)
    film_camera(sc.stage, "/World/ReleaseCamera", eye, target + shift, target, LENS[mode], STOP[mode])
    sc.save()


def finish(light, seed):
    """Lens and sensor: slight halation, vignette, a soft shoulder and fine grain."""
    h, w = light.shape[:2]
    glow = np.dstack([gaussian_filter(np.maximum(light[..., k] - 0.8, 0), h * 0.008) for k in range(3)])
    y, x = np.mgrid[:h, :w]
    corner = 4 * ((x / w - 0.5) ** 2 + (y / h - 0.5) ** 2 * (h / w) ** 2)
    x = (light + glow * [0.24, 0.15, 0.10]) * (1 - 0.13 * corner)[..., None]
    x = encoded(np.where(x < 0.6, x, 0.6 + 0.4 * np.tanh((x - 0.6) / 0.4)))
    x = x + (smoothstep(x) - x) * 0.16
    grey = (x @ LUMA)[..., None]
    grain = gaussian_filter(np.random.default_rng(seed).standard_normal((h, w)), 0.6 * h / 1080)
    grain = grain[..., None] / grain.std() * (0.35 + 1.3 * np.sqrt(np.clip(grey * (1 - grey), 0, 1)))
    return np.uint8(np.round(255 * np.clip(x + 0.0045 * grain, 0, 1)))


def digest(*items):
    """Name a cache after its content: files, arrays and plain settings."""
    total = hashlib.sha256()
    for item in items:
        if isinstance(item, Path):
            item = item.read_bytes()
        elif isinstance(item, np.ndarray):
            item = item.tobytes()
        else:
            item = repr(item).encode()
        total.update(hashlib.sha256(item).digest())
    return total.hexdigest()[:16]


def shoot(data, folder, python, times, mode=0, width=1920, spp=20, fps=25, moments=1, maps=None):
    """Render one take and return its film.

    Finished frames are reused only by a call with the same record, settings and look, so a second call fills the
    gaps. Every call works in a new directory and deletes nothing.
    """
    look = digest(*sorted(Path(__file__).parent.glob("*.py")), OAK, DATA / "measure_board/shop.hdr")
    maps = (maps or folder / "maps") / look
    states = np.asarray(data["poses"]), int(data["hinge"]), np.asarray(times, float)
    home = folder / digest(look, *states, mode, width, spp, fps, moments)
    for place in (maps, home / "frames"):
        place.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run-", dir=home))
    frames = [home / f"frames/{k:04d}.png" for k in range(len(times))]
    if not all(p.exists() for p in frames):
        author(data, work, times, mode, width, fps, moments, maps)
    for a in range(0, len(times), PART):
        part = range(a, min(a + PART, len(times)))
        if all(frames[k].exists() for k in part):
            continue
        out = work / f"part{a:04d}"
        render_usd(
            work / "game.usdc",
            out,
            start=a * moments,
            end=RUN_IN + part.stop * moments - 1,
            fps=fps,
            resolution=(width, width * 9 // 16),
            samples=spp,
            denoise=True,
            path_tracing_caches=False,
            texture_streaming=False,
            python=python,
            write_png=True,
            environment=work / "desk.usda",
            studio_lights=False,
        )

        def develop(k):
            first = RUN_IN + k * moments
            shots = [out / f"rgb/{i:06d}.png" for i in range(first, first + moments)]
            draft = out / f"{k:04d}.png"
            Image.fromarray(finish(exposure(shots), 1000 * mode + k)).save(draft)
            draft.replace(frames[k])  # only whole frames count as finished

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(develop, [k for k in part if not frames[k].exists()]))
    pictures = (np.asarray(Image.open(p)) for p in frames)
    return encode_frames(pictures, work / "screen.mp4", fps)
