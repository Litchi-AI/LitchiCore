"""Record the solved refill and film it, or replay a finished record."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from litchisim.render.ovrtx.rigid_preview import main

NAME = "refill-a-soap-bottle"


def _cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog="Other options go to the recorder, see --view capture --help.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--view", choices=("film", "capture"), default="film",
                        help="film: the washstand set; capture: only the recorder's own view, which matches the source clip")
    parser.add_argument("--bundle", type=Path, help="film this finished OVRTX bundle instead of recording a new one")
    parser.add_argument("--frames", help="film only these record frames, such as 0:145 or 2,48,75; keeps PNG plates, no video")
    parser.add_argument("--film-size", type=int, nargs=2, default=(1920, 1080), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--oversample", type=float, default=1.5, help="render scale before the reduction to --film-size")
    parser.add_argument("--film-samples", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    args, capture = parser.parse_known_args(argv)
    if args.view == "capture":
        return main(NAME, [*capture, "--out", str(args.out), "--device", args.device])
    out = args.out.resolve()
    target = out / f"{NAME}.mp4"
    if args.frames is None and target.exists():
        raise FileExistsError(f"refusing to overwrite a finished film: {target}")
    bundle = args.bundle
    if bundle is None:
        bundle = out / "bundle"
        if not (bundle / "manifest.json").is_file():
            preview = main(NAME, [*capture, "--out", str(out), "--device", args.device])
            preview.rename(out / "capture.mp4")
    elif capture:
        parser.error(f"a replay takes no recorder options: {' '.join(capture)}")

    from . import film
    frames = None
    if args.frames:
        frames = (list(range(*map(int, args.frames.split(":")))) if ":" in args.frames
                  else [int(frame) for frame in args.frames.split(",")])
    plates = film.shoot(bundle, out / "film", frames=frames, size=tuple(args.film_size), oversample=args.oversample,
                        samples=args.film_samples, device=args.device)
    if frames is not None:
        print("\n".join(map(str, plates)))
        return plates
    print(film.cut(plates, target, film.Record(bundle).fps))
    return target


if __name__ == "__main__":
    _cli(sys.argv[1:])
