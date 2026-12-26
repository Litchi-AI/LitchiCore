"""Isolated native OVRTX worker for time-sampled USD stages."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import ovrtx
import ovstage
from PIL import Image


def _pixels(renderer, dt: float, ordinal: int, samples: int) -> np.ndarray:
    # OVRTX 0.4 exposes progressive PT frames before the requested sample cap.
    # Keep the USD state fixed until the renderer confirms convergence.
    limit = max(64, math.ceil(samples / 32) * 8)
    for iteration in range(limit):
        outputs = renderer.step({'/Render/Camera'}, dt, ordinal=ordinal)
        frames = outputs['/Render/Camera'].frames
        if not frames:
            raise RuntimeError('OVRTX did not return a camera frame')
        if frames[-1].converged:
            break
        if iteration in (31, 127, 511):
            print(f'OVRTX accumulating ordinal {ordinal}: submission {iteration + 1}, '
                  f'progression {frames[-1].progression}', flush=True)
        del frames, outputs
    else:
        raise RuntimeError(f'OVRTX did not converge within {limit} submissions at ordinal {ordinal}; '
                           'animated geometry may invalidate accumulation; try --samples 32')
    variables = frames[-1].render_vars
    # The pinned 0.4 SDK keys results by sourceName; newer SDKs use USD paths.
    color = variables.get('LdrColor') or variables.get('/Render/Camera/LdrColor')
    if color is None:
        raise RuntimeError(f'OVRTX did not return LdrColor; available outputs: {list(variables)}')
    mapping = color.map(device=ovrtx.Device.CPU)
    try:
        view = np.from_dlpack(mapping)
        pixels = np.ascontiguousarray(view[..., :3]).copy()
        del view
    finally:
        mapping.unmap()
    return pixels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--end', type=int, required=True)
    parser.add_argument('--fps', type=float, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--height', type=int, required=True)
    parser.add_argument('--samples', type=int, required=True)
    parser.add_argument('--light-scale', type=float, default=1.0)
    parser.add_argument('--denoise', action='store_true')
    parser.add_argument('--temporal-denoise', action='store_true')
    parser.add_argument('--no-path-tracing-caches', action='store_true')
    parser.add_argument('--no-texture-streaming', action='store_true')
    parser.add_argument('--oidn-library', type=Path)
    parser.add_argument('--device-index', required=True)
    parser.add_argument('--ffmpeg', required=True)
    parser.add_argument('--png', action='store_true', help='also keep every frame as rgb/NNNNNN.png')
    parser.add_argument('--texture-load-product',
                        help='render product that waits for loading on every request; rendered once per frame')
    args = parser.parse_args()
    if args.temporal_denoise and (not args.denoise or args.oidn_library):
        parser.error('temporal denoising requires native OptiX denoising')
    output = args.output
    video = output / 'demo.mp4'
    partial = output / 'demo.partial.mp4'
    if video.exists() or partial.exists():
        raise FileExistsError('refusing to overwrite an existing video')
    if args.png:
        (output / 'rgb').mkdir()
    renderer = None
    stage = None
    encoder = None
    denoiser = None
    started = time.monotonic()
    try:
        if args.oidn_library:
            from litchisim.render.ovrtx.denoise import OIDNDenoiser
            denoiser = OIDNDenoiser(args.oidn_library, args.width, args.height)
        print('Initializing OVRTX renderer', flush=True)
        renderer = ovrtx.Renderer(ovrtx.RendererConfig(
            active_cuda_gpus=args.device_index,
            # This isolated worker never reuses the native system after destroy().
            keep_system_alive=False,
            texture_streaming_mode='disable' if args.no_texture_streaming else None,
            log_level='warn', log_file_path=str(output / 'ovrtx.log'),
        ))
        stage = ovstage.Stage('litchisim.release')
        print('Loading evaluated USD animation', flush=True)
        renderer.attach_ovstage(stage)
        ordinal = 1
        ovstage.population.open_usd(stage, str(args.stage), ordinal=ordinal,
                                   time_code=args.start / args.fps)
        stage.advance_write_floor(ordinal, ovstage.Scope.ALL).wait()
        ordinal += 1
        ovstage.population.update_from_usd_time_async(stage, ordinal=ordinal, time_code=args.start / args.fps).wait()
        stage.advance_write_floor(ordinal, ovstage.Scope.ALL).wait()
        # Texture loading may settle after the first submitted frame.
        print('Warming up path tracing', flush=True)
        renderer.reset(time=args.start / args.fps)
        for _ in range(2):
            _pixels(renderer, 1 / args.fps, ordinal, args.samples)
        renderer.reset(time=args.start / args.fps)
        command = [args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-n',
                   '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                   '-s', f'{args.width}x{args.height}', '-r', str(args.fps),
                   '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'medium',
                   '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(partial)]
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        previews = {args.start, (args.start + args.end) // 2, args.end}
        # Seconds per stage: USD update, texture loads, path tracing, output.
        timing = {'update': 0.0, 'texture_load': 0.0, 'render': 0.0, 'output': 0.0}
        for frame in range(args.start, args.end + 1):
            ordinal += 1
            mark = time.monotonic()
            ovstage.population.update_from_usd_time_async(stage, ordinal=ordinal, time_code=frame / args.fps).wait()
            stage.advance_write_floor(ordinal, ovstage.Scope.ALL).wait()
            timing['update'] += time.monotonic() - mark
            mark = time.monotonic()
            if args.texture_load_product:
                # Finish the textures this update swapped before accumulating.
                renderer.step({args.texture_load_product}, 1 / args.fps, ordinal=ordinal)
            timing['texture_load'] += time.monotonic() - mark
            mark = time.monotonic()
            # Keep sensor history monotonic while geometry buffers are updated.
            # Resetting every frame prevents the SDK's deferred buffer GC and
            # can abort when changing mesh sizes require another allocation.
            rgb = _pixels(renderer, 1 / args.fps, ordinal, args.samples)
            timing['render'] += time.monotonic() - mark
            mark = time.monotonic()
            if rgb.shape != (args.height, args.width, 3) or rgb.dtype != np.uint8:
                raise RuntimeError(f'unexpected frame shape/type at source frame {frame}')
            if not rgb.any() or np.ptp(rgb) == 0:
                Image.fromarray(rgb).save(output / f'invalid_source_{frame:06d}.png')
                raise RuntimeError(f'empty OVRTX output at source frame {frame}: min={rgb.min()}, max={rgb.max()}')
            if denoiser is not None:
                rgb = denoiser(rgb)
            assert encoder.stdin is not None
            encoder.stdin.write(rgb.tobytes())
            if args.png:
                Image.fromarray(rgb).save(output / 'rgb' / f'{frame:06d}.png', compress_level=1)
            if frame in previews:
                Image.fromarray(rgb).save(output / f'source_{frame:06d}.png')
            timing['output'] += time.monotonic() - mark
            if frame == args.start or (frame - args.start + 1) % 25 == 0:
                print(f'OVRTX source frame {frame}/{args.end}', flush=True)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError('FFmpeg could not finalize OVRTX video')
        native_log = (output / 'ovrtx.log').read_text(errors='replace')
        if any('[Error]' in line for line in native_log.splitlines()):
            raise RuntimeError('OVRTX reported a native rendering/material error; inspect ovrtx.log')
        partial.rename(video)
        result = {
            'schema': 'litchisim.release-ovrtx-output/v1',
            'renderer': 'NVIDIA OVRTX',
            'ovrtx_version': importlib.metadata.version('ovrtx'),
            'source_stage': str(args.stage),
            'source_frames_inclusive': [args.start, args.end],
            'frames': args.end - args.start + 1,
            'fps': args.fps, 'resolution': [args.width, args.height],
            'samples_per_pixel': args.samples,
            'denoising': 'OIDN CPU RT (sRGB, spatial)' if denoiser else ('OptiX' if args.denoise else 'none'),
            'temporal_denoising': args.temporal_denoise,
            'path_tracing_caches': not args.no_path_tracing_caches,
            'all_frames_converged': True,
            'device': f'cuda:{args.device_index}',
            'lighting': 'neutral studio: distant key, dome fill and camera softboxes',
            'light_scale': args.light_scale,
            'elapsed_s': time.monotonic() - started,
            'seconds_per_frame': {key: value / (args.end - args.start + 1) for key, value in timing.items()},
            'video': video.name,
            'rgb': 'rgb/%06d.png' if args.png else None,
            'video_sha256': hashlib.file_digest(video.open('rb'), 'sha256').hexdigest(),
            'physics': 'render of evaluated USD animation; the renderer advances no simulation physics',
            'material_surface_approximations': json.loads((output / 'material-approximations.json').read_text())
                if (output / 'material-approximations.json').is_file() else [],
            'restored_fully_transparent_materials': json.loads((output / 'fully-transparent-materials.json').read_text())
                if (output / 'fully-transparent-materials.json').is_file() else [],
            'material_adjustments': json.loads((output / 'material-adjustments.json').read_text())
                if (output / 'material-adjustments.json').is_file() else [],
        }
        (output / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    finally:
        if denoiser is not None:
            denoiser.close()
        if encoder is not None and encoder.poll() is None:
            if encoder.stdin is not None and not encoder.stdin.closed:
                encoder.stdin.close()
            encoder.terminate()
            encoder.wait()
        if renderer is not None:
            if stage is not None:
                renderer.detach_ovstage()
                stage.destroy()
            renderer.destroy()


if __name__ == '__main__':
    main()
