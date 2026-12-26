"""Camera plan, shutter sampling and finishing of the noodle film."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from litchisim.render.finish import LUMA, encode_frames, encoded, exposure, linear, save_map
from litchisim.render.ovrtx.solids import smoothstep

SHUTTER = .5          # the shutter is open for half of each frame (180 degrees)
BLUR_STEP = 3.5     # pixels the fastest dough node or grip may move between shutter samples
LEAST, MOST = 3, 14
HALATION = .30, .18, .12


class Film:
    def __init__(self, cfg, record):
        self.fps, self.width, self.shots, self.start = (cfg[k] for k in ('fps', 'width', 'shots', 'start_s'))
        self.clock = record['time_s']
        self.frames = int((self.clock[-1]-self.start)*self.fps)+1
        self.speed = np.max([np.linalg.norm(np.diff(record[k], axis=0), axis=2).max(axis=1)
                             for k in ('centreline_m', 'grips_m')], axis=0)/np.diff(self.clock)

    def shutter(self, frame):
        """Sample times of one film frame: enough of them to blur fast hands without visible steps."""
        start, duration = self.start+frame/self.fps, SHUTTER/self.fps
        near = (self.clock[:-1] >= start-.011) & (self.clock[:-1] <= start+duration)
        eye, _, focus, lens, _ = self.view(frame, start)
        travel = self.speed[near].max(initial=0)*duration*lens/36*self.width/np.linalg.norm(focus-eye)
        count = int(np.clip(np.ceil(travel/BLUR_STEP), LEAST, MOST))
        return np.minimum(start+(np.arange(count)+.5)/count*duration, self.clock[-1])

    def shot(self, frame):
        return [s for s in self.shots if s['start_s'] <= self.start+frame/self.fps+1e-6][-1]

    def loop(self):
        """Film frames of the short loop: every shot that keeps the dough in clear view."""
        return [k for k in range(self.frames) if self.shot(k).get('loop', True)]

    def view(self, frame, time):
        """Eye, aim, focus point, focal length and f-number; the camera dollies at constant speed."""
        shot = self.shot(frame)
        end = min([s['start_s'] for s in self.shots if s['start_s'] > shot['start_s']], default=self.clock[-1])
        along = (time-shot['start_s'])/(end-shot['start_s'])-.5
        eye = np.add(shot['eye_m'], np.multiply(shot['travel_m'], along))
        aim = np.add(shot['aim_m'], np.multiply(shot.get('travel_aim_m', (0, 0, 0)), along))
        return eye, aim, np.array(shot['focus_m']), shot['lens_mm'], shot['f_stop']


def finish(light, grade, seed):
    """Lens and sensor: faint halation, vignette, a gentle grade and fine luminance grain."""
    h, w = light.shape[:2]
    glow = np.dstack([gaussian_filter(c, h*.010) for c in np.moveaxis(np.maximum(light-.75, 0), 2, 0)])
    y, x = np.mgrid[0:h, 0:w]
    corner = 4*((x/w-.5)**2+(y/h-.5)**2*(h/w)**2)
    out = encoded((light+glow*HALATION)*(1-grade['vignette']*corner)[..., None])
    grey = (out @ LUMA)[..., None]
    out = grey+(out-grey)*grade['saturation']
    out = out+grade['contrast']*(out-.5)*4*out*(1-out)
    grain = gaussian_filter(np.random.default_rng(seed).standard_normal((h, w)), .6*h/1080)[..., None]
    return out+grain*grade['grain']/grain.std()*(.35+1.3*np.sqrt(np.clip(grey*(1-grey), 0, 1)))


def develop(samples, folder, film, frames, grade):
    """Average the shutter samples of every film frame in linear light and write the finished frames."""
    folder.mkdir(parents=True, exist_ok=True)
    images = iter(sorted(samples.glob('*.png')))
    for frame in frames:
        light = exposure([next(images) for _ in film.shutter(frame)])
        save_map(folder/f'{frame:06d}.png', finish(light, grade, frame+1))


def print_table(look):
    """One 8-bit curve per channel for the finished picture: exposure, warmth, contrast and a soft shoulder."""
    x = linear(np.arange(256)/255)[:, None]*2**look['exposure_ev']*np.asarray(look['warmth'])
    x = encoded(np.where(x < .6, x, .6+.4*np.tanh((x-.6)/.4)))
    return np.round(255*(x+(smoothstep(x)-x)*look['contrast'])).astype(np.uint8)


def encode(images, output, fps, look):
    """Print every frame with the same look and encode the film."""
    table = print_table(look)
    return encode_frames((table[np.asarray(Image.open(path)), range(3)] for path in images), output, fps)
