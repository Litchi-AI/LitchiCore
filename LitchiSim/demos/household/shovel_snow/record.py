"""The record a film is made from: the snow particles, shovel and robot at real solver substeps of every exposure."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import warp as wp

from litchisim.render.ovrtx.native_capture import NativeCapture

from .contact import ToolSurface
from .shovel import ShovelSpec


def site_to_world(cfg: dict, p) -> np.ndarray:
    """A point given in the shovel's start frame (u along the push, v to the left, z) in world coordinates."""
    a = np.deg2rad(float(cfg["motion"]["yaw_deg"]))
    u, v, z = map(float, p)
    x0, y0 = cfg["motion"]["lip_start"]
    return np.array([x0 + np.cos(a) * u - np.sin(a) * v, y0 + np.sin(a) * u + np.cos(a) * v, z])


def _pose(row) -> wp.transform:
    """Captured stage pose row (x, y, z, qx, qy, qz, qw) as a Warp transform."""
    return wp.transform(wp.vec3(*row[:3]), wp.quat(*row[3:]))


class Shutter:
    """Solver extension that records the later ``render.shutter.moments`` of each exposure; the first is the frame itself.

    It only reads the solver, at the start of the substeps where the moments fall.
    """

    def __init__(self, cfg: dict):
        shutter, sim = cfg["render"]["shutter"], cfg["sim"]
        moments = int(shutter["moments"])
        step = float(shutter["open"]) * int(cfg["render"]["every"]) * int(sim["substeps"]) / moments
        if not np.isclose(step, round(step)) or round(step) < 1:
            raise ValueError("the moments of an exposure must fall on solver substeps")
        self.marks = [round(step) * j for j in range(1, moments)]
        self.capture = self.snapshot = None         # no capture while the snow settles
        self.substep, self.opened = 0, 0.0

    def open(self, capture, time_s: float) -> None:
        self.capture, self.substep, self.opened = capture, 0, time_s

    def add_to_builder(self, builder, newton) -> None:
        pass

    def bind(self, model, state_0, state_1) -> None:
        pass

    def before_substep(self, state, dt: float) -> None:
        if self.capture is not None and self.substep in self.marks:
            t = self.opened + self.substep * dt
            self.snapshot(self.capture, t)
            self.capture.record(t)
        self.substep += 1


class SnowCapture(NativeCapture):
    """Records the snow beside the robot and shovel poses, once per moment; ``bundle/episode.usdc`` counts the same records."""

    def __init__(self, output, fps, *, cfg: dict, shutter: Shutter):
        super().__init__(output, fps)
        shot = cfg["render"]["shots"][0]
        self.fallback_camera = {"position": tuple(site_to_world(cfg, shot["position"])),
                                "look_target": tuple(site_to_world(cfg, shot["target"])),
                                "width": 1920, "height": 1080, "vertical_fov_deg": 35.0}
        self.tool, self.shutter = ToolSurface(ShovelSpec(**cfg["shovel"])), shutter
        self.snow, self.shovel = [], []

    def add_particles(self, name, count, radius, color=None):
        self.spacing = 2.0 * float(radius)

    def update_particles(self, name, positions):
        self.points = np.array(positions, np.float32)

    def frame(self, time_s):
        self.record(time_s)
        self.shutter.open(self, time_s)

    def record(self, time_s):
        if not np.isfinite(self.points).all():
            raise ValueError(f"non-finite snow particle state at {time_s} s")
        super().frame(time_s)
        self.snow.append(self.points)
        self.shovel.append(self._stage_poses["shovel_blade"].copy())
        # Reject a capture with a particle inside the closed shovel rather than render it.
        depth = -self.tool.distances(wp.array(self.points, dtype=wp.vec3, device=self.tool.device), _pose(self.shovel[-1])).min()
        if depth > 0.0002:
            raise ValueError(f"t={time_s:.4f}: particle inside shovel by {depth:.6f} m")

    def export_animation(self, fps):
        """Beside the bundle, the particles as 16-bit fractions of their bounding box (steps of about 0.02 mm)."""
        path, folder = super().export_animation(fps), self.out_dir.parent
        lo, hi = np.min([p.min(0) for p in self.snow], 0), np.max([p.max(0) for p in self.snow], 0)
        packed = np.lib.format.open_memmap(folder / "particles.npy", mode="w+", dtype=np.uint16,
                                           shape=(len(self.snow), *self.points.shape))
        for k, p in enumerate(self.snow):
            packed[k] = np.round((p - lo) / (hi - lo) * 65535.0)
        packed.flush()
        np.savez(folder / "particles.npz", lo=lo, hi=hi, tool=np.stack(self.shovel), spacing=self.spacing,
                 moments=len(self.shutter.marks) + 1)
        return path


class Particles:
    """The recorded snow: ``snow[r]`` is record ``r``, ``snow.index(frame, moment)`` the record of a moment."""

    def __init__(self, folder: Path):
        self.packed = np.load(folder / "particles.npy", mmap_mode="r")
        with np.load(folder / "particles.npz") as d:
            self.lo, self.hi, self.tool = d["lo"], d["hi"], d["tool"]
            self.spacing, self.moments = float(d["spacing"]), int(d["moments"])
        self.frames = (len(self.packed) - 1) // self.moments + 1

    def index(self, frame: int, moment: int) -> int:
        return min(frame * self.moments + moment, len(self.packed) - 1)

    def __getitem__(self, record: int) -> np.ndarray:
        return (self.packed[record].astype(np.float32) / 65535.0 * (self.hi - self.lo) + self.lo).astype(np.float32)

    def shovel(self, record: int) -> wp.transform:
        return _pose(self.tool[record])
