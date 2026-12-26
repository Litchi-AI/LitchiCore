"""Blender frame-rendering implementation for ``litchisim render frames``.

When invoked from a normal Python shell, spawns Blender as a subprocess and
re-enters this same script inside Blender. When invoked inside Blender
(detected via `bpy` import), runs the chosen style.
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _project_root() -> Path:
    configured = os.environ.get("LITCHISIM_PROJECT_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    source_checkout = Path(__file__).resolve().parents[3]
    if (source_checkout / "demos").is_dir():
        return source_checkout
    working_tree = Path.cwd().resolve()
    if (working_tree / "src/litchisim").is_dir() and (working_tree / "demos").is_dir():
        return working_tree
    raise RuntimeError(
        "render recipes are not installed as package data; run from a "
        "LitchiSim checkout or set LITCHISIM_PROJECT_ROOT"
    )


PROJECT_ROOT = _project_root()


def _running_in_blender() -> bool:
    try:
        import bpy  # noqa: F401
        return True
    except Exception:
        return False


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="litchisim.render")
    ap.add_argument("--demo", required=True,
                    help="demo name from litchisim demo list; resolves its render_recipe")
    ap.add_argument("--style", choices=["natural", "xray"], default="natural")
    ap.add_argument("--cache", required=True, type=Path,
                    help="recorder .npz produced by RecorderFrontend")
    ap.add_argument("--out", required=True, type=Path,
                    help="PNG output directory")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--use-gpu", action="store_true")
    ap.add_argument("--frames", default=None,
                    help="frame range as 'start:end' (end exclusive); default all")
    ap.add_argument("--engine", choices=["cycles", "eevee"], default="cycles",
                    help="render engine; only used by xray style")
    return ap.parse_args(argv)


def _split_argv() -> list[str]:
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1:]
    return sys.argv[1:]


def _resolve_recipe(demo: str):
    from litchisim.core.demo_registry import get_demo

    mod = importlib.import_module(f"{get_demo(demo).package}.render_recipe")
    return mod.RECIPE


def _parse_frames(s: str | None) -> tuple[int, int] | None:
    if not s:
        return None
    a, b = s.split(":")
    return int(a), int(b)


# ---------------- inside-Blender entry ----------------

def _run_in_blender(args: argparse.Namespace) -> int:
    # Blender's Python doesn't see this project's src/ on sys.path by default.
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    sys.path.insert(0, str(PROJECT_ROOT))

    from litchisim.render import cache as cache_mod
    recipe = _resolve_recipe(args.demo)
    cache = cache_mod.load(args.cache)
    if args.style == "natural":
        from litchisim.render.styles import NaturalStyle
        style = NaturalStyle(samples=args.samples, res=args.res, use_gpu=args.use_gpu)
    else:
        from litchisim.render.styles import XrayStyle
        style = XrayStyle(samples=args.samples, res=args.res, use_gpu=args.use_gpu,
                          engine=args.engine)
    style.setup_scene(recipe, cache)
    style.render_frames(recipe, cache, out_dir=args.out,
                        frame_range=_parse_frames(args.frames))
    return 0


# ---------------- outer (host shell) entry ----------------

def _spawn_blender(args: argparse.Namespace) -> int:
    configured = os.environ.get("LITCHISIM_BLENDER")
    blender = (
        str(Path(configured).expanduser().resolve())
        if configured
        else shutil.which("blender")
    )
    if blender is None or not Path(blender).is_file():
        raise FileNotFoundError(
            "Blender was not found; install it on PATH or set LITCHISIM_BLENDER"
        )
    cache = args.cache.resolve()
    out = args.out.resolve()
    fwd = [
        "--demo", args.demo,
        "--style", args.style,
        "--cache", str(cache),
        "--out", str(out),
        "--samples", str(args.samples),
        "--res", args.res,
        "--engine", args.engine,
    ]
    if args.use_gpu:
        fwd.append("--use-gpu")
    if args.frames:
        fwd += ["--frames", args.frames]
    cmd = [
        blender,
        "--background",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        *fwd,
    ]
    env = dict(os.environ)
    return subprocess.call(cmd, env=env)


def render_frames(args: argparse.Namespace) -> int:
    """Render frames for the unified ``litchisim render frames`` command."""

    return _spawn_blender(args)


def main() -> int:
    inside = _running_in_blender()
    args = _parse(_split_argv() if inside else sys.argv[1:])
    if inside:
        return _run_in_blender(args)
    return _spawn_blender(args)


if __name__ == "__main__":
    sys.exit(main())
