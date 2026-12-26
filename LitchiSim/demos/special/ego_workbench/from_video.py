"""Index a local clip for inspection, then bind an approved mechanism without uploading media."""
import argparse
import hashlib
import json
from pathlib import Path

from .runtime import TASKS
from .parameters import channels


def index(path, out, *, task=None, start=0., seconds=None, spread=1., seed=None, params=None, expected_sha=None):
    import cv2
    import numpy as np

    if not 0 <= spread <= 1 or start < 0 or (seconds is not None and seconds <= 0):
        raise ValueError("Expected spread in [0,1], non-negative start and positive duration")
    if task is not None and task not in TASKS:
        raise ValueError(f"Unsupported task {task}")
    if params:
        if not task:
            raise ValueError("Choose a mechanism before setting physical quantities")
        channels(task, params)
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if expected_sha and expected_sha != sha:
        raise ValueError(f"Source mismatch for {task}")
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or count <= 0 or not capture.isOpened():
            raise ValueError(f"Unreadable movie {path.name}")
        end = min(count/fps, start + seconds if seconds else count/fps)
        if end <= start:
            raise ValueError("Start outside the recording")
        times = np.linspace(start, end, 12, endpoint=False)
        samples = []
        for time in times:
            capture.set(cv2.CAP_PROP_POS_MSEC, time*1000.)
            ok, bgr = capture.read()
            if not ok:
                raise ValueError(f"Decode failed at {time:.3f}s")
            h, w = bgr.shape[:2]
            factor = min(320/w, 198/h)
            thumb = cv2.resize(bgr, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
            panel = np.full((222, 320, 3), 23, np.uint8)
            y, x = (198-thumb.shape[0])//2, (320-thumb.shape[1])//2
            panel[y:y+len(thumb), x:x+thumb.shape[1]] = thumb
            cv2.putText(panel, f"{time:.2f}s", (8, 215), 0, .47, (219, 219, 219), 1, cv2.LINE_AA)
            samples.append(panel)
    finally:
        capture.release()
    out.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(out/"contact.jpg"), np.vstack([np.hstack(samples[i:i+4])
                                                          for i in (0, 4, 8)])):
        raise IOError("Could not write contact sheet")
    recipe = dict(schema=1, task=task, sha256=sha, start_s=start, duration_s=end-start,
                  fps=fps, width=w, height=h, samples_s=times.tolist(), params=params or {},
                  seed=seed if seed is not None else int(sha[:7], 16), spread=spread)
    (out/"recipe.json").write_text(json.dumps(recipe, indent=2, allow_nan=False)+"\n")
    return recipe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Local video, or a JSON array of id, preview, sha256")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", choices=TASKS, help="Leave out to inspect the contact sheet first")
    p.add_argument("--start", type=float, default=0.)
    p.add_argument("--seconds", type=float)
    p.add_argument("--spread", type=float, default=1.)
    p.add_argument("--seed", type=int)
    p.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
    args = p.parse_args()
    if args.source.suffix.lower() == ".json":
        if args.task or args.start or args.seconds or args.param:
            p.error("Batch entries are already trimmed and bound")
        root = args.source.resolve().parent
        for entry in json.loads(args.source.read_text(encoding="utf8")):
            path = (root/entry["preview"]).resolve()
            if not path.is_relative_to(root) or entry["id"] not in TASKS:
                raise ValueError("Unknown task or media outside the manifest directory")
            index(path, args.output/entry["id"], task=entry["id"], params=entry.get("params"),
                  spread=args.spread, seed=args.seed, expected_sha=entry["sha256"])
    else:
        params = {k: float(v) for k, v in (item.split("=", 1) for item in args.param)}
        index(args.source, args.output, task=args.task, start=args.start,
              seconds=args.seconds, spread=args.spread, seed=args.seed, params=params)


if __name__ == "__main__":
    main()
