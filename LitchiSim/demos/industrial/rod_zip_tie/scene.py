from __future__ import annotations

from loguru import logger

from litchisim.engine.runner import DemoSetup

from .physics import RodZipTiePhysics
from .rendering import RodZipTieRenderer
from .storyboard import RodZipTieStoryboard


def build(cfg: dict) -> DemoSetup:
    mode = str(cfg.get("mode", "storyboard")).strip().lower()
    if mode == "cinch":
        from .cinch_setup import build_cinch
        return build_cinch(cfg)
    if mode == "physics":
        source = RodZipTiePhysics(cfg)
    elif mode == "storyboard":
        source = RodZipTieStoryboard(cfg)
    else:
        raise ValueError(f"unknown rod_zip_tie mode: {mode!r}")

    renderer = RodZipTieRenderer(source, cfg)
    logger.info(
        "RodZipTie {}: rods={} duration={:.2f}s dt={:.5f}",
        mode,
        int(cfg["rods"].get("count", 5)),
        source.duration,
        source.dt,
    )

    def register(fe):
        renderer.register(fe)

    def step(t, inputs):
        renderer.step(t)

    def snapshot(fe, t):
        renderer.snapshot(fe)

    def verify():
        from .audit import enclosed_rods
        import numpy as np

        frame = renderer._last_frame
        table_z = float(cfg["rods"].get("table_z", 0.0))
        min_rod_z = float(frame.rods[:, :, 2].min())
        enclosed = int(np.count_nonzero(abs(enclosed_rods(frame.zip_points, frame.rods)) == 1))
        driver = source.storyboard if mode == "physics" else source
        _, throat, pull = driver.lock_points_at(frame.zip_points[0], frame.t)
        axis = np.asarray(pull - throat, dtype=float)
        axis /= np.linalg.norm(axis)
        relative = frame.zip_points[-1] - throat
        progress = float(relative @ axis)
        radial = float(np.linalg.norm(relative - progress * axis))
        length_error = 0.0
        if mode == "physics":
            lengths = np.linalg.norm(np.diff(frame.zip_points, axis=0), axis=1)
            length_error = float(np.max(abs(lengths / source._zip_rest_lengths - 1)))
        complete = frame.t + source.dt >= source.timeline.tighten_end
        ok = (min_rod_z > table_z + float(cfg["rods"].get("table_clearance", 0.0))
              and enclosed == int(cfg["rods"]["count"])
              and progress >= .014 and radial <= float(cfg["zip_tie"]["lock_slot_radius"])
              and length_error <= .10)
        logger.info(
            "[verify] enclosed_rods={} tail_progress={:.4f}m radial={:.4f}m length_residual={:.4f} -> {}",
            enclosed, progress, radial, length_error,
            "PREVIEW" if mode == "storyboard" else "PARTIAL" if not complete else "GEOMETRY PASS" if ok else "FAILED",
        )
        if mode == "physics" and complete and not ok:
            raise RuntimeError("rod bundling failed: measured loop or lock geometry is invalid")

    return DemoSetup(
        dt=source.dt,
        duration=source.duration,
        every=int(cfg.get("render", {}).get("every", 1)),
        step=step,
        register=register,
        snapshot=snapshot,
        verify=verify,
    )
