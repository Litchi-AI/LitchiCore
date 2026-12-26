"""Newton viewer frontend: display physics state via Newton's built-in viewer family.

Newton ships ViewerGL (live OpenGL window), ViewerUSD (Pixar USD export, plays
back in Omniverse / Houdini / etc.), ViewerFile (Newton's own replay format),
ViewerNull (no-op for benchmarking), and ViewerViser (web). They all share the
same protocol — `begin_frame(t) → log_*(...) → end_frame()` — and shapes are
re-logged every frame (no persistence). We mirror that contract behind our
Frontend ABC by caching everything between updates and re-emitting on `frame()`.

Phase 1.5 covers meshes / particles / lines for the existing demos. Phase 2
(robot articulations via `add_robot` / `update_joint_q`) lands on top in a
follow-up — the seam in this file is `_log_robots()`, currently a stub.

Coordinate axes: our SPH/MPM backends are Y-up by default; Newton viewer is
Z-up. We apply the same one-shot Y↔Z swap pattern as `genesis.py` when
`view_up == "y"`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from .base import Frontend


_VIEWER_KINDS = {"null", "gl", "usd", "file"}


class NewtonFrontend(Frontend):
    """Per-frame snapshot → Newton viewer (GL / USD / File / Null)."""

    def __init__(
        self,
        mode: str = "null",
        out_path: str | Path | None = None,
        view_up: str = "y",
        fps: int = 60,
        num_frames: int | None = None,
        width: int = 1280,
        height: int = 720,
        headless: bool = False,
    ) -> None:
        if mode not in _VIEWER_KINDS:
            raise ValueError(f"newton mode must be one of {_VIEWER_KINDS}, got {mode!r}")
        if view_up not in {"y", "z"}:
            raise ValueError(f"view_up must be 'y' or 'z', got {view_up!r}")
        if mode in {"usd", "file"} and out_path is None:
            raise ValueError(f"newton mode={mode!r} requires out_path")

        import newton                            # lazy
        import newton.viewer
        import warp as wp

        self._wp = wp
        self._newton = newton
        self._needs_yz_swap = (view_up == "y")

        if mode == "null":
            self.viewer = newton.viewer.ViewerNull(num_frames=num_frames or 100_000)
        elif mode == "gl":
            self.viewer = newton.viewer.ViewerGL(width=width, height=height, headless=headless)
        elif mode == "usd":
            self.viewer = newton.viewer.ViewerUSD(
                str(out_path), fps=fps, up_axis="Z",
                num_frames=num_frames,                    # None → unlimited
            )
        else:                                              # file
            self.viewer = newton.viewer.ViewerFile(str(out_path))

        self.mode = mode
        self.out_path = Path(out_path) if out_path else None
        self._fps = fps

        # Re-logged every frame — Newton viewer doesn't persist between frames.
        self._meshes: dict[str, dict[str, Any]] = {}
        self._particles: dict[str, dict[str, Any]] = {}
        self._lines: dict[str, dict[str, Any]] = {}

        # Robots are an articulation `newton.Model`, registered before the
        # first frame so we can finalize once. `update_joint_q` writes into
        # the per-robot slice of the combined model's joint_q each frame.
        self._robot_builder = None                       # lazy
        self._robot_model = None
        self._robot_state = None
        self._robots: dict[str, dict[str, Any]] = {}     # name → {q_offset, n_coords, ee_link}
        self._robots_finalized = False

    # ─── add_* (registration) ────────────────────────────────────────────────

    def add_mesh(self, name, vertices, indices, color=(0.8, 0.8, 0.85), solid=False,
                 normals=None, vertex_colors=None, texcoords=None,
                 albedo_texture=None):
        verts = self._maybe_swap(np.asarray(vertices, dtype=np.float32))
        faces = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
        nm = self._newton.Mesh(verts, faces.flatten())
        nm.finalize()
        self._meshes[name] = {
            "mesh": nm,
            "color": tuple(float(c) for c in color),
            "pos": np.zeros(3, dtype=np.float32),
            "quat": np.array([0, 0, 0, 1], dtype=np.float32),
            "solid": bool(solid),
        }

    def add_particles(self, name, count, radius, color=(0.2, 0.5, 1.0)):
        self._particles[name] = {
            "count": int(count),
            "radius": float(radius),
            "color": tuple(float(c) for c in color),
            "positions": None,
        }

    def add_lines(self, name, n_strips, points_per_strip, color=(0.85, 0.55, 0.20),
                  radius=0.0008):
        self._lines[name] = {
            "n_strips": int(n_strips),
            "points_per_strip": int(points_per_strip),
            "color": tuple(float(c) for c in color),
            "radius": float(radius),
            "positions": None,
        }

    def add_robot(self, name, mjcf, ee_link=None, base_pose=(0.0, 0.0, 0.0)):
        if self._robots_finalized:
            raise RuntimeError(
                f"newton: cannot add_robot({name!r}) after first frame — "
                "register all robots in setup.register(fe).")
        if name in self._robots:
            raise ValueError(f"newton: robot {name!r} already registered")
        if self._robot_builder is None:
            self._robot_builder = self._newton.ModelBuilder()

        # Track joint_q range so update_joint_q can slice into the combined
        # model's coords array. Builder accumulates state in joint_coord_count.
        q_offset = int(getattr(self._robot_builder, "joint_coord_count", 0))

        bp = np.asarray(base_pose, dtype=np.float32)
        if bp.shape != (3,) or not np.isfinite(bp).all():
            raise ValueError(f"invalid base pose for robot {name!r}: {base_pose!r}")
        kwargs = {
            "floating": False,
            "xform": self._wp.transform(tuple(self._maybe_swap_vec(bp)), self._wp.quat_identity()),
        }
        from ..robot.base import resolve_mjcf_path
        path = resolve_mjcf_path(str(mjcf))
        if path.lower().endswith(".urdf"):
            self._robot_builder.add_urdf(path, joint_damping_mode="drive", **kwargs)
        else:
            self._robot_builder.add_mjcf(path, **kwargs)

        n_coords = int(self._robot_builder.joint_coord_count) - q_offset
        self._robots[name] = {
            "q_offset": q_offset,
            "n_coords": n_coords,
            "ee_link": ee_link,
            "joint_q": None,
        }
        logger.info("newton: registered robot {!r} (q_offset={}, n_coords={})",
                    name, q_offset, n_coords)

    # ─── update_* (per-frame staging) ────────────────────────────────────────

    def update_pose(self, name, pos, quat):
        rec = self._meshes.get(name)
        if rec is None:
            return
        rec["pos"] = self._maybe_swap_vec(np.asarray(pos, dtype=np.float32))
        rec["quat"] = np.asarray(quat, dtype=np.float32)

    def update_dynamic_mesh(
        self, name, vertices, indices, normals=None, vertex_colors=None
    ):
        del normals, vertex_colors
        rec = self._meshes.get(name)
        if rec is None:
            return
        verts = self._maybe_swap(np.asarray(vertices, dtype=np.float32))
        faces = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
        mesh = self._newton.Mesh(verts, faces.flatten())
        mesh.finalize()
        rec["mesh"] = mesh

    def update_particles(self, name, positions, colors=None):
        # ``colors`` accepted for API parity; Newton frontend renders all
        # particles with the cloud's add_particles color.
        del colors
        rec = self._particles.get(name)
        if rec is None:
            return
        rec["positions"] = self._maybe_swap(np.asarray(positions, dtype=np.float32))

    def update_lines(self, name, positions):
        rec = self._lines.get(name)
        if rec is None:
            return
        rec["positions"] = self._maybe_swap(
            np.asarray(positions, dtype=np.float32).reshape(-1, 3))

    def update_joint_q(self, name, q):
        rec = self._robots.get(name)
        if rec is None:
            return
        rec["joint_q"] = np.asarray(q, dtype=np.float32).reshape(-1)

    # ─── frame: re-emit everything ───────────────────────────────────────────

    def frame(self, t):
        wp = self._wp
        newton = self._newton

        self.viewer.begin_frame(float(t))
        self._log_meshes(wp, newton)
        self._log_particles(wp)
        self._log_lines(wp)
        self._log_robots(wp, newton)
        self.viewer.end_frame()

    def _log_meshes(self, wp, newton) -> None:
        for name, rec in self._meshes.items():
            xform = wp.transform(
                tuple(float(x) for x in rec["pos"]),
                tuple(float(x) for x in rec["quat"]),
            )
            xforms = wp.array([xform], dtype=wp.transform)
            colors = wp.array([wp.vec3(*rec["color"])], dtype=wp.vec3)
            self.viewer.log_shapes(
                f"/litchisim/mesh/{name}",
                newton.GeoType.MESH,
                (1.0, 1.0, 1.0),
                xforms, colors,
                geo_src=rec["mesh"],
                geo_is_solid=True,
            )

    def _log_particles(self, wp) -> None:
        for name, rec in self._particles.items():
            pts = rec["positions"]
            if pts is None or pts.size == 0:
                continue
            self.viewer.log_points(
                f"/litchisim/particles/{name}",
                wp.array(pts, dtype=wp.vec3),
                radii=rec["radius"],
                colors=rec["color"],
            )

    def _log_lines(self, wp) -> None:
        for name, rec in self._lines.items():
            pts = rec["positions"]
            if pts is None or pts.size == 0:
                continue
            P = rec["points_per_strip"]
            S = rec["n_strips"]
            # Reshape and convert each strip's P points into P-1 segments.
            pts3 = pts.reshape(S, P, 3)
            starts = pts3[:, :-1, :].reshape(-1, 3)
            ends = pts3[:, 1:, :].reshape(-1, 3)
            self.viewer.log_lines(
                f"/litchisim/lines/{name}",
                wp.array(starts, dtype=wp.vec3),
                wp.array(ends, dtype=wp.vec3),
                colors=rec["color"],
            )

    def _log_robots(self, wp, newton) -> None:
        if self._robot_builder is None:
            return
        if not self._robots_finalized:
            self._robot_model = self._robot_builder.finalize()
            self._robot_state = self._robot_model.state()
            self.viewer.set_model(self._robot_model)
            self._robots_finalized = True

        model = self._robot_model
        # Combine per-robot joint_q into the model's flat array.
        q_full = model.joint_q.numpy().copy()
        for rec in self._robots.values():
            q = rec["joint_q"]
            if q is None:
                continue
            n = rec["n_coords"]
            q_full[rec["q_offset"]: rec["q_offset"] + n] = q[:n]
        model.joint_q.assign(q_full)

        newton.eval_fk(model, model.joint_q, model.joint_qd, self._robot_state)
        self.viewer.log_state(self._robot_state)

    # ─── lifecycle ───────────────────────────────────────────────────────────

    def close(self):
        try:
            if hasattr(self.viewer, "close"):
                self.viewer.close()
        except Exception as exc:                          # pragma: no cover
            logger.debug("newton viewer close: {}", exc)
        if self.out_path is not None:
            logger.info("newton viewer ({}): wrote {}", self.mode, self.out_path)

    # ─── helpers ─────────────────────────────────────────────────────────────

    def _maybe_swap(self, arr: np.ndarray) -> np.ndarray:
        if not self._needs_yz_swap:
            return arr
        out = arr.copy()
        out[..., 1], out[..., 2] = arr[..., 2], arr[..., 1].copy()
        return out

    def _maybe_swap_vec(self, v: np.ndarray) -> np.ndarray:
        if not self._needs_yz_swap:
            return v
        return np.array([v[0], v[2], v[1]], dtype=v.dtype)
