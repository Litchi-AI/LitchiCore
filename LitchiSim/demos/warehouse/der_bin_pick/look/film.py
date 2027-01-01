"""The film take: one move from the jaws closing on the connector to the lead hanging free."""

import numpy as np
from PIL import Image
from pxr import Sdf

from litchisim.render.finish import encode_frames
from litchisim.render.ovrtx.film import film_camera, new_stage
from litchisim.render.ovrtx.stage import render_usd

SIZE = 1920, 1080
SAMPLES = 384
PRE_ROLL = 18  # the renderer brightens by 1-2 % over its first frames; these are not in the film
# Time (s), eye, aim, focal length (mm, full frame) and f-number. The camera eases from key to key.
KEYS = (
    (0.00, (0.270, -0.590, 0.335), (-0.070, -0.120, 0.070), 46.0, 6.3),
    (1.40, (0.200, -0.440, 0.245), (-0.088, -0.130, 0.038), 50.0, 8.0),
    (1.85, (0.200, -0.440, 0.245), (-0.088, -0.130, 0.038), 50.0, 8.0),
    (4.10, (0.800, -1.000, 0.560), (0.005, -0.020, 0.280), 38.0, 5.6),
)
DRIFT = 0.010, 0.018, 0.004  # metres of slow travel over the take, so that no key is a dead stop


def plan(record):
    """Eye, aim, focus point, focal length and f-number of every frame. Focus stays on the connector."""
    t = np.arange(record.frames) / record.fps
    times = np.array([key[0] for key in KEYS])
    k = np.clip(np.searchsorted(times, t, "right") - 1, 0, len(KEYS) - 2)
    u = np.clip((t - times[k]) / (times[k + 1] - times[k]), 0, 1)
    u = (u**3 * (10 - 15 * u + 6 * u**2))[:, None]
    eyes, aims, lens, stop = (
        values[k] * (1 - u) + values[k + 1] * u
        for values in (np.array([np.atleast_1d(key[i]) for key in KEYS], float) for i in range(1, 5))
    )
    eyes = eyes + np.multiply(DRIFT, (t / t[-1])[:, None])
    return eyes, aims, record.pose("plug/shell")[0], lens[:, 0], stop[:, 0]


def write(folder, record, episode, station):
    """Stages of the take: the capture and the station, both delayed by the pre-roll, and the film camera."""
    held = [np.concatenate([x[:1].repeat(PRE_ROLL, 0), x]) for x in plan(record)]
    stages = []
    for name, layer in (("film", episode), ("film_station", station)):
        stage = new_stage(folder / f"{name}.usda", frames=PRE_ROLL + record.frames, fps=record.fps)
        root = stage.GetRootLayer()
        root.subLayerPaths = [f"./{layer.relative_to(folder).as_posix()}"]
        root.subLayerOffsets[0] = Sdf.LayerOffset(PRE_ROLL)
        if name == "film":
            film_camera(stage, "/World/FilmCamera", *held)
        root.Save()
        stages.append(folder / f"{name}.usda")
    return stages


def render(output, record, station, args):
    """Render the take, drop the pre-roll and encode the film."""
    source, environment = write(output, record, output / "episode.usdc", station)
    folder = output / "film"
    render_usd(source, folder, start=0, end=PRE_ROLL + record.frames - 1, fps=record.fps, resolution=SIZE,
               samples=SAMPLES, camera_name="FilmCamera", device=args.device, python=args.python,
               oidn_library=args.oidn_library, denoise=args.oidn_library is None, write_png=True,
               environment=environment, studio_lights=False, path_tracing_caches=False)
    images = sorted((folder / "rgb").glob("*.png"))[PRE_ROLL:]
    return encode_frames((np.asarray(Image.open(p).convert("RGB")) for p in images), folder / "film.mp4", record.fps)
