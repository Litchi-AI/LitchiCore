from __future__ import annotations

from .geometry import ROD_COLORS, box_mesh
from .storyboard import RodZipTieStoryboard


class RodZipTieRenderer:
    def __init__(self, storyboard: RodZipTieStoryboard, cfg: dict):
        self.storyboard = storyboard
        self.cfg = cfg
        self._last_frame = storyboard.frame(0.0)

    def register(self, fe) -> None:
        rcfg = self.cfg["rods"]
        zcfg = self.cfg["zip_tie"]
        for i in range(int(rcfg.get("count", 5))):
            color = tuple(float(v) for v in ROD_COLORS[i % len(ROD_COLORS)])
            fe.add_lines(
                f"rod_{i:02d}",
                n_strips=1,
                points_per_strip=int(rcfg.get("points", 64)),
                color=color,
                radius=float(rcfg.get("radius", 0.006)),
            )
        fe.add_lines(
            "zip_tie_curve",
            n_strips=1,
            points_per_strip=int(zcfg.get("points", 96)),
            color=tuple(float(v) for v in zcfg.get("color", [0.98, 0.72, 0.06])),
            radius=float(zcfg.get("radius", 0.0028)),
        )
        for spec in self.storyboard.rigid_specs:
            verts, faces = box_mesh(spec.half_extents)
            fe.add_mesh(spec.name, verts, faces, color=spec.color, solid=True)

    def step(self, t: float) -> None:
        self._last_frame = self.storyboard.frame(t)

    def snapshot(self, fe) -> None:
        frame = self._last_frame
        for i in range(frame.rods.shape[0]):
            fe.update_lines(f"rod_{i:02d}", frame.rods[i:i + 1])
        fe.update_lines("zip_tie_curve", frame.zip_points[None, :, :])
        for name, pose in frame.rigid_poses.items():
            fe.update_pose(name, pose.pos, pose.quat_xyzw)
