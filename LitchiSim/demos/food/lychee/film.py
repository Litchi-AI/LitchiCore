"""Film the recorded lychee solve: camera moves, shutter average, grade and cuts, and a cut beside what the
fingertips feel (``sensors``)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import yaml

from litchisim.render.finish import LUMA, encode_frames, encoded, exposure, save_map
from litchisim.render.ovrtx.solids import smoothstep
from litchisim.render.ovrtx.stage import render_usd

from .kitchen import PLACE
from .record import capture
from .replay import Episode, author_set, author_shot
from .textures import bake

ROOT = Path(__file__).resolve().parents[3]
LEAD = 18           # extra frames at the start of every render, see render_shot
CHUNK = 160         # moments per render


def schedule(shot, fps, times):
    """Moments under a 180-degree shutter, in recorded samples, and the progress of the camera move, both per film frame.

    A frame averages every sample under the shutter, or ``moments`` of them where fast motion would show as steps.
    """
    speed, rate = shot.get('speed', 1.), round(1 / np.median(np.diff(times)))
    count = round((shot['end'] - shot['start']) / speed * fps)
    shutter = shot.get('moments', max(1, round(.5 * speed * rate / fps)))
    frames = np.arange(count)[:, None] + .5 * np.arange(shutter) / shutter
    return np.minimum((shot['start'] + frames * speed / fps) * rate, len(times) - 1), frames / max(count - 1, 1)


def camera_move(shot, episode, progress):
    """Slow moves of eye, aim and focus, each given as one or two offsets from where the fruit starts, in the set's axes."""
    along, home = smoothstep(progress)[:, None], episode.fruit_centre(0)

    def path(points):
        start, end = np.broadcast_to(points, (2, 3)) @ PLACE[:3, :3].T
        return home + start + (end - start) * along

    return dict(eyes=path(shot['offset']), targets=path(shot['aim']), focus=path(shot.get('focus', [0, -.012, .006])),
                lens_mm=shot['lens_mm'], f_stop=shot['f_number'])


def render_shot(episode, scene, shot, folder, *, only, fps, width, height, samples, device):
    """Render the film frames ``folder/NNNN.png`` of a shot; finished ones are kept, so a run can resume."""
    index, progress = schedule(shot, fps, episode.times)
    shutter = index.shape[1]
    folder.mkdir(parents=True, exist_ok=True)
    todo = [f for f in range(len(index))[only] if not (folder / f'{f:04d}.png').exists()]
    step = max(1, CHUNK // shutter)
    for part in (todo[i:i + step] for i in range(0, len(todo), step)):
        # The first frame of a run has coarse textures, and the next dozen brighten by 1-2% while the denoiser gathers
        # its history. Every run therefore starts with the moments before its first frame and throws them away.
        before = np.arange(-LEAD, 0)
        moments = np.r_[np.maximum(index[part[0], 0] + before, 0), index[part].ravel()]
        camera = camera_move(shot, episode, np.r_[progress[part[0], 0] + before / progress.size, progress[part].ravel()])
        work = folder / f'work_{part[0]:04d}'
        shutil.rmtree(work, ignore_errors=True)
        stage, lights = author_shot(work / 'shot.usdc', scene, episode, moments, camera, fps=fps, sun=shot['sun'],
                                    card=shot.get('card'))
        render_usd(stage, work / 'render', start=0, end=len(moments) - 1, fps=fps, resolution=(width, height),
                   samples=max(16, samples // shutter), max_bounces=48, denoise=True, camera_name='camera', device=device,
                   write_png=True, environment=lights, studio_lights=False, background_color=None)
        images = sorted((work / 'render/rgb').glob('*.png'))[LEAD:]
        for i, f in enumerate(part):
            save_map(folder / f'{f:04d}.png', encoded(exposure(images[i * shutter:(i + 1) * shutter])))
        shutil.rmtree(work)
        print(f'{folder.name}: {part[-1] + 1}/{len(index)} frames', flush=True)


def grade(light, seed, stops, shade=()):
    """Exposure, a little bloom, vignette, contrast and grain of one linear frame.

    ``shade`` holds soft spots to darken: across and down the frame, radius (in frame widths) and depth in stops.
    """
    h, w = light.shape[:2]
    light = light * stops * np.array([1.02, 1., .98], np.float32)
    for x, y, radius, depth in shade:
        down, across = np.ogrid[:h, :w]
        reach = ((across / w - x) ** 2 + ((down - y * h) / w) ** 2) / radius ** 2
        light = light * np.exp2(-depth * np.exp(-reach ** 2)).astype(np.float32)[..., None]
    small = np.clip(light - .75, 0, None)[:h // 4 * 4, :w // 4 * 4].reshape(h // 4, 4, w // 4, 4, 3).mean((1, 3))
    halo = sum(gaussian_filter(small, (size * w / 7680, size * w / 7680, 0)) for size in (6, 22, 60)) / 3
    halo = [Image.fromarray(channel).resize((w, h), Image.BILINEAR) for channel in np.moveaxis(halo, 2, 0).astype(np.float32)]
    light = light + .2 * np.dstack(halo)
    grey = (light @ LUMA)[..., None]
    light = grey + 1.04 * (light - grey)
    v, u = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing='ij')
    s = encoded(light * (1 - .16 * np.clip((u ** 2 + .6 * v ** 2) / 1.6, 0, 1) ** 1.5)[..., None])
    s = s + .44 * (s - .5) * s * (1 - s)
    rng = np.random.default_rng(seed)
    grain = gaussian_filter(rng.normal(size=(h, w)), .55 * w / 1920 + .2)
    grain = (grain / grain.std())[..., None] + .35 * rng.normal(size=(h, w, 3))
    s = s + .007 * grain * (.35 + 2.6 * s * (1 - s))
    return (np.clip(s, 0, 1) * 255 + .5).astype(np.uint8)


def graded(cut, shots, frames):
    files = [(name, file) for name in cut for file in sorted((frames / name).glob('[0-9]*.png'))]
    for count, (name, file) in enumerate(files):
        yield grade(exposure([file]), count, shots[name]['exposure'], shots[name].get('shade', ()))


def main():
    parser = argparse.ArgumentParser(description='Solve the lychee task, film the recorded result in the kitchen set and cut it.')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/lychee.yaml')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--record', type=Path, help='film this record.npz instead of solving again')
    parser.add_argument('--shot', nargs='+', metavar='SHOT[:FIRST:LAST]', help='only render these film frames, without cutting')
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--samples', type=int, default=48, help='paths per pixel and film frame')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text()) | {'device': args.device}
    film = cfg['render']['film']
    shots, cuts, fps = film['shots'], film['cuts'], film['fps']
    record = args.record or args.out / 'record/record.npz'
    if args.record is None and not record.exists():
        capture(cfg, record)
    maps = bake(args.out / 'maps')
    episode = Episode(dict(np.load(record)), maps)
    scene = author_set(args.out.resolve() / 'set', episode, maps)
    for item in args.shot or dict.fromkeys(name for cut in cuts.values() for name in cut):
        name, *span = item.split(':')
        render_shot(episode, scene, shots[name], args.out / 'frames' / name, only=slice(*map(int, span)) if span else slice(None),
                    fps=fps, width=args.width, height=args.height, samples=args.samples, device=args.device)
    if not args.shot:
        for name, cut in cuts.items():
            print(encode_frames(graded(cut, shots, args.out / 'frames'), args.out / f'render/{name}.mp4', fps), flush=True)
        if 'sensors' in film and 'contact_start' not in np.load(record).files:
            print(f'{record} has no contacts: add them with `python -m demos.food.lychee.record` for render/sensors.mp4')
        elif 'sensors' in film:
            print(encode_frames(with_sensors(cfg, record, episode, maps, args.out / 'frames'), args.out / 'render/sensors.mp4',
                                fps), flush=True)


def with_sensors(cfg, record, episode, maps, frames):
    """The ``sensors`` cut beside the fingertips' tactile images and forces, frame by frame."""
    from .sensors import Fingertips, dashboard

    film = cfg['render']['film']
    shots, cut, rate = film['shots'], film['sensors'], round(1 / np.median(np.diff(episode.times)))
    times, speeds = [], []
    for name in cut:
        moments = schedule(shots[name], film['fps'], episode.times)[0]
        times.append(moments.mean(axis=1) / rate)
        speeds.append(np.full(len(moments), shots[name].get('speed', 1.)))
    report = record.with_name('verification.json')
    crack = json.loads(report.read_text()).get('first_tear_s') if report.exists() else None
    tips = Fingertips(dict(np.load(record)), cfg['robot']['source_mounts'], np.load(maps['relief']), cfg['device'])
    return dashboard(graded(cut, shots, frames), np.concatenate(times), np.concatenate(speeds), tips, crack)
