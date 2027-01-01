"""Camera, takes and finishing. Film frames are the recorded frames, at the recorded rate, with nothing in between."""

import hashlib
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from litchisim.render import finish
from litchisim.render.finish import LUMA, encode_frames, encoded, linear
from litchisim.render.ovrtx.film import film_camera
from litchisim.render.ovrtx.stage import render_usd

from . import station, subjects

SAMPLES = 96
TAKE = 76               # film frames per renderer run
LEAD = 6                # real neighbouring frames rendered first and dropped while the renderer warms up
EYE = (.575, -.350, .240), (.550, -.334, .234)          # a slow push over the whole film
AIM = (.030, -.026, .090)
FOCUS = (.066, -.030, .062)
LENS, STOP = 54., 8.
EXPOSURE, CONTRAST, SATURATION = 1.12, .24, 1.

HERE, RENDER = Path(__file__).parent, Path(finish.__file__).parent
SOURCES = (*sorted(HERE.glob('*.py')), HERE.parent/'geometry.py', HERE.parent/'robot.py', RENDER/'finish.py',
           *(RENDER/'ovrtx'/f'{name}.py' for name in ('film', 'solids', 'stage', 'usd', 'usd_worker')))


def workspace(folder, cfg, record, *, width, samples, **_):
    """Directory in ``folder`` for one record, size, sample count and version of the drawing code."""
    digest = hashlib.sha256(json.dumps([cfg, width, samples], sort_keys=True).encode())
    for name, values in sorted(record.items()):
        digest.update(f'{name} {values.dtype} {values.shape}'.encode())
        digest.update(np.ascontiguousarray(values))
    for path in SOURCES:
        digest.update(path.read_bytes())
    return folder/digest.hexdigest()[:12]


def shoot(folder, cfg, record, runs, *, width, samples, device, python=None):
    """Render ``runs`` of consecutive record frames and return {frame: ungraded PNG}, kept in ``workspace``/frames.

    Every call works in a new take directory. Nothing is deleted, and a finished frame is never replaced.
    """
    order, wanted = [], []
    for run in runs:
        order += [*np.abs(np.arange(run[0]-LEAD, run[0])), *run]
        wanted += [None]*LEAD+list(run)
    space = workspace(folder, cfg, record, width=width, samples=samples)
    frames = space/'frames'
    frames.mkdir(parents=True, exist_ok=True)
    take = Path(mkdtemp(prefix='take-', dir=space))
    stage, maps = take/'stage', take/'maps'
    stage.mkdir()
    maps.mkdir()
    fps = 1/(cfg['sim']['dt']*cfg['render']['every'])
    scene = station.build(stage, maps, len(order), fps)
    subjects.add(scene, maps, cfg, record, np.array(order))
    push = np.array(order)[:, None]/(len(record['times_s'])-1)
    film_camera(scene.stage, '/World/FilmCamera', EYE[0]+push*np.subtract(EYE[1], EYE[0]), AIM, FOCUS, LENS, STOP)
    scene.save()
    render_usd(stage/'stage.usdc', take/'render', start=0, end=len(order)-1, fps=fps, resolution=(width, width*9//16),
               samples=samples, denoise=True, path_tracing_caches=False, texture_streaming=False,
               camera_name='FilmCamera', device=device, python=python, write_png=True,
               environment=stage/'lights.usda', studio_lights=False)
    images = {}
    for frame, image in zip(wanted, sorted((take/'render/rgb').glob('*.png')), strict=True):
        if frame is not None:
            images[frame] = frames/f'{frame:06d}.png'
            if not images[frame].exists():
                image.rename(images[frame])
    return images


def develop(path, frame):
    """Lens and sensor: faint halation, a slight vignette, a soft shoulder and fine grain. Returns 8-bit pixels."""
    light = linear(np.asarray(Image.open(path).convert('RGB'), np.float32)/255)*EXPOSURE
    h, w = light.shape[:2]
    glow = np.dstack([gaussian_filter(c, h*.009) for c in np.moveaxis(np.maximum(light-.78, 0), 2, 0)])
    y, x = np.mgrid[0:h, 0:w]
    corner = 4*((x/w-.5)**2+(y/h-.5)**2*(h/w)**2)
    light = (light+glow*(.26, .17, .12))*(1-.13*corner)[..., None]
    out = encoded(np.where(light < .6, light, .6+.4*np.tanh((light-.6)/.4)))
    grey = (out @ LUMA)[..., None]
    out = grey+(out-grey)*SATURATION
    out = out+CONTRAST*(out-.5)*4*out*(1-out)
    grain = gaussian_filter(np.random.default_rng(frame).standard_normal((h, w)), .6*h/1080)[..., None]
    out = out+grain/grain.std()*.0055*(.4+1.2*np.sqrt(np.clip(grey*(1-grey), 0, 1)))
    return np.round(np.clip(out, 0, 1)*255).astype(np.uint8)


def stills(output, cfg, record, frames, **options):
    """Write single graded frames to their workspace in ``output/stills``."""
    folder = output/'stills'
    space = workspace(folder, cfg, record, **options)
    images = {frame: space/'frames'/f'{frame:06d}.png' for frame in sorted(set(frames))}
    missing = [range(frame, frame+1) for frame, path in images.items() if not path.is_file()]
    if missing:
        shoot(folder, cfg, record, missing, **options)
    for frame, path in images.items():
        Image.fromarray(develop(path, frame)).save(space/path.name)
    return space


def film(output, cfg, record, **options):
    """Render the frames that are still missing, then grade and encode the complete action in ``output/station``."""
    folder = output/'station'
    space = workspace(folder, cfg, record, **options)
    count = len(record['times_s'])
    images = [space/'frames'/f'{frame:06d}.png' for frame in range(count)]
    for start in range(0, count, TAKE):
        missing = [frame for frame in range(start, min(start+TAKE, count)) if not images[frame].is_file()]
        if missing:
            shoot(folder, cfg, record, [range(missing[0], missing[-1]+1)], **options)
    fps = 1/(cfg['sim']['dt']*cfg['render']['every'])
    pictures = (develop(path, frame) for frame, path in enumerate(images))
    return encode_frames(pictures, space/'meat-cutting.mp4', fps, crf=15)
