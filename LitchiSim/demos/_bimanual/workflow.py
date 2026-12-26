"""Command-line interface for offline, single-scene FR3/Sharpa recordings."""

import argparse
import os
import shutil
import subprocess
import tempfile
from importlib import import_module
from pathlib import Path

from litchisim.core.demo_registry import get_demo


def launch(package, trials, argv, prog):
    demo = get_demo(package.rsplit(".", 1)[1])
    parser = argparse.ArgumentParser(
        prog=prog, description=import_module(package).__doc__
    )
    parser.add_argument("--config", type=Path, default=demo.config_path)
    parser.add_argument(
        "--trial", choices=trials, help="Choose the action or a physical control."
    )
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument(
        "--record",
        type=Path,
        help="Save fresh physics and trajectories without rendering.",
    )
    destination.add_argument(
        "--out", type=Path, help="Record and render in a new directory."
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run the simulation without rendering.",
    )
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    views = (
        ("close", "wide")
        if demo.name == "yolk-separation"
        else ("close", "wide", "detail")
    )
    parser.add_argument(
        "--view",
        choices=views,
        help="Select the close-up, both arms, or a task-specific detail.",
    )
    parser.add_argument("--width", type=int)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--frame", type=int, help="Render just one zero-based frame.")
    args = parser.parse_args(argv)
    if args.headless and args.out:
        parser.error("Use --record with --headless. --out invokes Blender.")
    if not args.out and any(
        [
            args.frame is not None,
            args.view,
            args.width is not None,
            args.samples is not None,
        ]
    ):
        parser.error("Rendering options require --out.")
    import yaml

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    trial = args.trial or cfg["trial"]
    if trial not in trials:
        parser.error(f"Expected one of {trials} in the trial field.")
    width = cfg["render"]["width"] if args.width is None else args.width
    samples = cfg["render"]["samples"] if args.samples is None else args.samples
    if (
        width < 16
        or width % 2
        or samples < 1
        or (args.frame is not None and args.frame < 0)
    ):
        parser.error(
            "Use an even width of at least 16 pixels, positive samples and a nonnegative frame."
        )
    if args.out:
        blender = shutil.which(args.blender)
        if not blender or (args.frame is None and not shutil.which("ffmpeg")):
            parser.error(
                "Rendering requires Blender and video encoding requires FFmpeg."
            )
    if demo.problems:
        raise ValueError(
            f"Missing {demo.name} inputs. Run litchisim demo assets {demo.name} --fetch."
        )
    base = args.record or args.out
    if base:
        folder = base.expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=False)
    else:
        root = os.environ.get("LITCHI_OUTPUT")
        if root:
            Path(root).mkdir(exist_ok=True, parents=True)
        folder = Path(tempfile.mkdtemp(prefix=demo.name + "-", dir=root)).resolve()
    print("Recording", folder, flush=True)
    import_module(package + ".simulation").run(trial, folder)
    print("Metrics", folder / (trial + ".json"), flush=True)
    if args.out:
        from .export import export_robot

        export_robot(folder)
        command = [
            str(Path(blender).resolve()),
            "-b",
            "-t",
            "4",
            "--factory-startup",
            "--python-exit-code",
            "9",
            "-P",
            str(Path(__file__).with_name("record.py")),
            "--",
            package,
            trial,
            "all" if args.frame is None else str(args.frame),
            str(width),
            str(samples),
            args.view or "close",
        ]
        subprocess.run(command, cwd=folder, check=True)
        if args.frame is None:
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-n",
                    "-framerate",
                    "25",
                    "-i",
                    "frames/%04d.png",
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "6",
                    "-preset",
                    "fast",
                    "-crf",
                    "16",
                    "-movflags",
                    "+faststart",
                    demo.name + ".mp4",
                ],
                cwd=folder,
                check=True,
            )
