"""Film the press through the normal native capture or replay a saved take.

The default CLI solves the configured task and includes verification. To reuse
the headless runner's take without stepping the solver, pass its recording to
the same render command, for example

    litchisim demo render press-a-pot-of-coffee --record runs/take/record.npz \
        --out runs/film --width 1920 --height 1080

Keep the recording's sibling mesh folder. Omit --frames for a full-speed film.
"""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import yaml

from litchisim.render.ovrtx.native_capture import main, NativeCapture
from .scene import build

_CONFIG = Path(__file__).resolve().parents[3] / "configs/press_a_pot_of_coffee.yaml"
_STEM = "press-a-pot-of-coffee"


class PressCapture(NativeCapture):
    def __init__(self, out, fps):
        super().__init__(out, fps, physics="MuJoCo Warp")


def _film_setup(cfg):
    """Keep the solver, source views and native capture intact. Compose the look at render time."""
    from .counter import environment

    setup = build(cfg)
    render = cfg["render"]
    ovrtx = render.setdefault("ovrtx", {})
    register = setup.register

    def register_scene(capture):
        register(capture)
        if not ovrtx.get("environment"):
            fps = render["fps"]
            times = np.arange(round(setup.duration * fps) + 1) / fps
            ovrtx["environment"] = {"layer": str(environment(capture, times, fps))}

    setup.register = register_scene
    return setup


def _replay():
    """Use the native scene registration for full-precision rest geometry and the NPZ for all motion."""
    from litchisim.render.cache import load
    from litchisim.render.ovrtx.stage import render_usd
    from .counter import environment

    p = argparse.ArgumentParser(description="Film an existing press recording through OVRTX.")
    p.add_argument("--record", type=Path, required=True)
    p.add_argument("--config", type=Path, default=_CONFIG)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frames", help="Comma-separated indices or a half-open START:STOP for review")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--denoise", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--capture-only", action="store_true")
    a = p.parse_args()
    if min(a.width, a.height) < 1 or a.width % 2 or a.height % 2 or a.samples < 1:
        p.error("resolution must be positive/even and samples must be positive")
    cache = load(a.record)
    cfg = yaml.safe_load(a.config.read_text())
    fps = float(cache.meta["fps"])
    if cache.meta["demo"] != _STEM or not np.isclose(fps, cfg["render"]["fps"]):
        p.error("expected a press recording at the configured frame rate")
    frames = np.arange(cache.n_frames)
    if not np.allclose(cache.times, frames / fps, atol=1e-6, rtol=0):
        p.error("expected a contiguous recording at its native frame rate")
    if a.frames:
        if ":" in a.frames:
            start, stop = map(int, a.frames.split(":"))
            if start < 0 or stop > cache.n_frames:
                p.error("review range outside the recording")
            frames = frames[start:stop]
        else:
            frames = np.array(list(map(int, a.frames.split(","))))
        if not len(frames) or frames.min() < 0 or frames.max() >= cache.n_frames or np.any(np.diff(frames) <= 0):
            p.error("expected increasing frame indices within the recording")
    out = a.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    cfg["device"] = a.device
    cfg["render"]["camera"].update(width=a.width, height=a.height)
    setup = build(cfg)
    capture = PressCapture(out / "bundle", fps)
    setup.register(capture)
    if list(capture.meshes) != cache.mesh_names or list(capture.deformable) != cache.deformable_mesh_names:
        p.error("recording does not match the press fixture")
    surfaces = {n: cache.deformable_vertex_slice(n) for n in cache.deformable_mesh_names}
    for i in frames:
        # Preserve both comparison cameras on the base layer. Never advance the solver.
        setup.snapshot(capture, i / fps)
        for j, name in enumerate(cache.mesh_names):
            capture.update_pose(name, cache.pos[i, j], cache.quat[i, j])
        for name, span in surfaces.items():
            capture.update_mesh(name, cache.deformable_vertices[i, span])
        capture.frame(float(cache.times[i]))
    setup.close()
    capture.close()
    source = capture.export_animation(fps)
    layer = environment(capture, cache.times[frames], fps)
    if not a.capture_only:
        video = render_usd(
            source, out / "render", start=0, end=len(frames) - 1, fps=fps,
            resolution=(a.width, a.height), samples=a.samples, denoise=a.denoise,
            environment=layer, studio_lights=False, background_color=None,
            device=a.device, camera_name="camera_source", write_png=True,
        )
        print(shutil.copy2(video, out / (_STEM + ".mp4")), flush=True)


if __name__ == "__main__":
    if any(arg.split("=")[0] == "--record" for arg in sys.argv[1:]):
        _replay()
    else:
        main(_film_setup, _CONFIG, capture_type=PressCapture, media_stem=_STEM, camera_from_output=True)
