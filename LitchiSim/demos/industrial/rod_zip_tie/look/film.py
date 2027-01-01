"""Shots, shutter, finishing and rendering of the film. The recording is replayed and never solved again."""

import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import yaml

from litchisim.render.finish import LUMA, encode_frames, encoded, exposure, save_map
from litchisim.render.ovrtx.solids import smoothstep

FPS = 30
SIZE = 1920, 1080
SAMPLES = 24                # per shutter sample
TAKE = 24                   # film frames per USD stage
LEAD = 4                    # discarded samples that settle textures at the start of a run of frames
SHUTTER = .5                # the shutter is open for half of each frame
BLUR_STEP, LEAST, MOST = 3., 4, 10      # pixels of travel between shutter samples, and their number
EXPOSURE, WARMTH, CONTRAST, SATURATION = 0., (1.02, 1., .97), .16, 1.04
VIGNETTE, GRAIN, HALATION = .14, .007, (.24, .17, .12)

# Real time, in order, without a gap: the reach, the pinch, the lock while the strap runs through it,
# then the end of the pull, the release and the loaded lock with the fingers in view.
SHOTS = (
    dict(start=0., eye=(.800, -.700, .500), to=(.735, -.655, .468), aim=(-.075, -.140, .215), aim_to=(-.060, -.130, .195),
         lens=42, stop=3.2, focus=(0, -.060, .150)),
    dict(start=2.10, eye=(.190, -.285, .245), to=(.182, -.268, .232), aim=(-.004, -.080, .138), aim_to=(-.004, -.072, .132),
         lens=52, stop=11., focus=(0, -.045, .143)),
    dict(start=3.50, eye=(.122, -.158, .195), to=(.114, -.146, .190), aim=(0, -.041, .133), aim_to=(0, -.039, .133),
         lens=60, stop=14., focus=(0, -.022, .138)),
    dict(start=4.80, eye=(.322, -.252, .226), to=(.292, -.230, .216), aim=(-.004, -.108, .140), aim_to=(-.004, -.099, .139),
         lens=50, stop=11., focus=(0, -.090, .135)),
)


class Film:
    def __init__(self, replay, width):
        self.replay, self.width = replay, width
        self.end = replay.clock[-1]
        self.frames = round(self.end*FPS)+1

    def shot(self, frame):
        return max(k for k, shot in enumerate(SHOTS) if shot['start'] <= frame/FPS+1e-6)

    def view(self, frame, time):
        """Eye, aim, focus point, focal length and f-number."""
        k = self.shot(frame)
        shot, end = SHOTS[k], SHOTS[k+1]['start'] if k+1 < len(SHOTS) else self.end
        u = (time-shot['start'])/(end-shot['start'])
        eye, aim = (np.add(shot[a], np.subtract(shot[b], shot[a])*u) for a, b in (('eye', 'to'), ('aim', 'aim_to')))
        return eye, aim, np.array(shot['focus']), shot['lens'], shot['stop']

    def shutter(self, frame):
        """Sample times of one film frame: enough of them to blur the hand and the teeth without visible steps."""
        start, duration = frame/FPS, SHUTTER/FPS
        eye, aim, focus, lens, _ = self.view(frame, start)
        eye_to, aim_to, *_ = self.view(frame, start+duration)
        k = self.shot(frame)
        if not hasattr(self, 'speeds'):
            self.speeds = [self.replay.speed(shot['focus'], .6*np.linalg.norm(np.subtract(shot['eye'], shot['focus']))) for shot in SHOTS]
        now = min(int(round(start/self.replay.cinch.dt)), len(self.speeds[k])-1)
        travel = (self.speeds[k][now]*duration+np.linalg.norm(eye_to-eye)+np.linalg.norm(aim_to-aim))*lens/36*self.width/np.linalg.norm(focus-eye)
        count = int(np.clip(np.ceil(travel/BLUR_STEP), LEAST, MOST))
        return start+(np.arange(count)+.5)/count*duration

    def schedule(self, frames):
        """(film frame, time, kept) of every render sample; each new run of frames begins with discarded samples."""
        rows, last = [], None
        for frame in frames:
            times = self.shutter(frame)
            if last is None or frame != last+1 or self.shot(frame) != self.shot(last):
                rows += [(frame, times[0]-(k+1)*.002, False) for k in reversed(range(LEAD))]
            rows += [(frame, time, True) for time in times]
            last = frame
        return rows


def finish(light, seed):
    """Lens, sensor and print: faint halation, vignette, a soft shoulder, a gentle grade and luminance grain."""
    h, w = light.shape[:2]
    glow = np.dstack([gaussian_filter(c, h*.009) for c in np.moveaxis(np.maximum(light-.80, 0), 2, 0)])
    y, x = np.mgrid[0:h, 0:w]
    corner = 4*((x/w-.5)**2+(y/h-.5)**2*(h/w)**2)
    light = (light+glow*HALATION)*(1-VIGNETTE*corner)[..., None]*2**EXPOSURE*WARMTH
    out = encoded(np.where(light < .6, light, .6+.4*np.tanh((light-.6)/.4)))
    out = out+(smoothstep(out)-out)*CONTRAST
    grey = (out @ LUMA)[..., None]
    out = grey+(out-grey)*SATURATION
    grain = gaussian_filter(np.random.default_rng(seed).standard_normal((h, w)), .6*h/1080)[..., None]
    return out+grain*GRAIN/grain.std()*(.35+1.3*np.sqrt(np.clip(grey*(1-grey), 0, 1)))


def digest(*arrays):
    code = hashlib.sha256()
    for array in map(np.ascontiguousarray, arrays):
        code.update(f'{array.dtype.str}{array.shape}'.encode())
        code.update(array.tobytes())
    return code.hexdigest()


def inputs(replay, width, samples):
    """What decides the pixels of a developed frame, as JSON text: size, sampling, cameras, recording, robot and code."""
    from ..render_ovrtx import source_hashes

    record, cinch = replay.record, replay.cinch
    return json.dumps(dict(
        width=width, samples=samples, shots=SHOTS, fixture=dict(cinch.p, dt=cinch.dt, radius=cinch.radius),
        recording={name: digest(record[name]) for name in record},
        robot={name: digest(mesh.vertices, mesh.faces) for name, _, _, mesh, _ in cinch.robot.parts},
        sources=source_hashes()), indent=2, sort_keys=True)+'\n'


def edition(replay, width, samples):
    """Directory name of the frames that share these inputs."""
    code = hashlib.sha256(inputs(replay, width, samples).encode()).hexdigest()
    return f'{width}x{width*SIZE[1]//SIZE[0]}-s{samples}-{code[:12]}'


def claim(output, text):
    """Reserve ``output`` for frames made from the inputs ``text``; refuse one that holds anything else."""
    note = output/'inputs.json'
    if note.exists():
        if note.read_text() != text:
            raise FileExistsError(f'{output} holds frames made from other inputs; choose a new directory')
        return
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f'{output} holds files without a record of their inputs; choose a new directory')
    note.write_text(text)


def render(replay, output, frames=None, *, width=SIZE[0], samples=SAMPLES, take=TAKE, device='cuda:0', python=None):
    """Render film frames that ``output/frames`` lacks and return the plan. Developed frames are kept as PNG.

    One directory takes frames of one set of ``inputs``. Every take works in a new directory, and nothing is deleted.
    """
    from litchisim.render.ovrtx.film import film_camera
    from litchisim.render.ovrtx.stage import render_usd
    from . import bench, subject, textures

    output = Path(output)
    film, done = Film(replay, width), output/'frames'
    claim(output, inputs(replay, width, samples))
    done.mkdir(exist_ok=True)
    wanted = [k for k in (range(film.frames) if frames is None else frames) if not (done/f'{k:06d}.png').exists()]
    maps = textures.write(output/'maps') if wanted else None
    for chunk in (wanted[k:k+take] for k in range(0, len(wanted), take)):
        folder = Path(tempfile.mkdtemp(prefix=f'take_{chunk[0]:06d}_', dir=output))
        plan = film.schedule(chunk)
        times = np.array([time for _, time, _ in plan])
        scene = bench.build(folder, maps, len(plan), FPS)
        subject.add(scene, replay, np.maximum(times, 0))
        film_camera(scene.stage, '/World/FilmCamera', *map(np.array, zip(*(film.view(k, t) for k, t, _ in plan))))
        scene.save()
        render_usd(folder/'stage.usdc', folder/'render', start=0, end=len(plan)-1, fps=FPS,
                   resolution=(width, width*SIZE[1]//SIZE[0]), samples=samples, denoise=True, path_tracing_caches=False,
                   camera_name='FilmCamera', device=device, python=python, write_png=True,
                   environment=folder/'lights.usda', studio_lights=False)
        images = sorted((folder/'render/rgb').glob('*.png'))
        for k in chunk:
            light = exposure([image for image, (frame, _, kept) in zip(images, plan, strict=True) if kept and frame == k])
            save_map(folder/f'{k:06d}.png', finish(light, k+1)).replace(done/f'{k:06d}.png')     # never half a frame
    return film


def replay_of(capture):
    """The recording in a capture directory, checked against its own configuration."""
    from ..cinch import Cinch
    from .subject import Replay

    cinch = Cinch(yaml.safe_load((capture/'config.yaml').read_text()))
    return Replay(dict(np.load(capture/'recording.npz')), cinch)


def shoot(capture, frames=None, **options):
    """Film a capture into its own directory under ``capture/film``; the same inputs resume a stopped run."""
    replay = replay_of(capture)
    output = capture/'film'/edition(replay, options.get('width', SIZE[0]), options.get('samples', SAMPLES))
    film = render(replay, output, frames, **options)
    images = [output/'frames'/f'{k:06d}.png' for k in range(film.frames)]
    if not all(image.exists() for image in images):
        return None
    return encode_frames((np.asarray(Image.open(image)) for image in images), output/'rod-zip-tie.mp4', FPS, crf=16)
