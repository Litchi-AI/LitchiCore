"""Solve the native episode and render it in its warehouse presentation layer."""
import argparse
from pathlib import Path
import os
import sys

from litchisim.render.ovrtx.native_capture import NativeCapture, main
from litchisim.render.ovrtx.stage import environment_options, render_usd
from .scene import build


def _cli(argv=None):
    root = Path(__file__).resolve().parents[3]
    argv = list(sys.argv[1:] if argv is None else argv)
    cfg = shot = None

    def setup(loaded):
        nonlocal cfg
        cfg = loaded
        return build(loaded)

    class Capture(NativeCapture):
        def export_animation(self, fps):
            nonlocal shot
            source = super().export_animation(fps)
            render = cfg['render']
            textured = cfg.get('assets', {}).get('character_pack')
            if textured and not (render.get('ovrtx') or {}).get('environment'):
                from .warehouse import compose

                layer = compose(source, self.out_dir / 'aisle', render.get('light_scale', 1.))
                render.setdefault('ovrtx', {})['environment'] = os.path.relpath(layer, root)
            shot = source, len(self.deformations) - 1, fps
            return source

    # The shared command validates the arguments, solves and captures. It
    # leaves light and radiance reuse on, which makes whole frames of the
    # aisle flash, so the same options are rendered here with both off.
    report = main(setup, root / 'configs/digital_human.yaml', [*argv, '--capture-only'],
                  capture_type=Capture)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--capture-only', action='store_true')
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=540)
    parser.add_argument('--samples', type=int, default=128)
    parser.add_argument('--denoise', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--render-device')
    parser.add_argument('--python', type=Path)
    parser.add_argument('--oidn-library', type=Path)
    args, _ = parser.parse_known_args(argv)
    if args.capture_only:
        return report
    source, end, fps = shot
    video = render_usd(
        source, args.out.expanduser().resolve() / 'render', start=0, end=end, fps=fps,
        **environment_options(cfg), resolution=(args.width, args.height), samples=args.samples,
        camera_name='camera_source', light_scale=float(cfg['render'].get('light_scale', 1.)),
        device=args.render_device or (args.device if args.device.startswith('cuda:') else 'cuda:0'),
        python=args.python, oidn_library=args.oidn_library,
        denoise=args.denoise and args.oidn_library is None,
        path_tracing_caches=False, texture_streaming=False)
    print(video, flush=True)
    return report


if __name__ == '__main__':
    _cli()
