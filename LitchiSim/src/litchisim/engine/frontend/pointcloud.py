"""PointCloudFrontend: export world-space point clouds from every rendered frame.

At each ``frame(t)`` call all registered mesh vertices (robot bodies, cups, …)
and particle positions (MPM fluid, …) are concatenated into a single (N, 3)
float32 array and written to disk.

Two output modes, selected by *fmt*:

``"ply"`` (default)
    One binary PLY file per frame, named ``<out_dir>/frame_{i:06d}.ply``.
    Each point carries an RGB colour tag so particles and different mesh parts
    are distinguishable in tools like CloudCompare or Open3D.

``"npz"``
    A single compressed NumPy archive written on ``close()``. With
    ``scene_flow=True`` it follows ``litchisim.scene-flow/v1``:
    ``<out_path>``.npz  with arrays::

        schema       : scalar string          – ``litchisim.scene-flow/v1``
        times        : (F,)         float64   – simulation time of each frame
        points       : (F, N, 3)    float32   – world-space XYZ
        valid        : (F, N)       bool      – valid point mask
        flow         : (F-1, N, 3)  float32   – forward displacement in metres
        flow_valid   : (F-1, N)     bool      – valid point correspondences
        point_ids    : (N,)         int64     – stable point identity
        source_index : (N,)         int32     – source of each point
        actions      : (F-1, A)     optional  – action aligned with each flow

    Legacy ``labels``, ``label_idx``, and backward-difference ``velocities``
    arrays are also written for existing consumers.

Scene flow video
    When ``scene_flow=True`` and ``scene_flow_video_out`` is set a MP4 is
    rendered in ``close()``.  Each frame shows a 2-view projection (top XY +
    front XZ) with arrows coloured by velocity magnitude overlaid on the
    point cloud.

Usage (CLI):  add ``--frontend pointcloud`` and ``--pc-out <dir_or_file>``

Usage (config / runner):  the runner creates the frontend automatically when
``render.pointcloud.enabled: true`` is present in the YAML.
"""
from __future__ import annotations

import hashlib
import io
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ...training.scene_flow import SceneFlowSequence
from .base import Frontend


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sample_mesh_surface(
    vertices: np.ndarray,
    faces: np.ndarray,
    n_samples: int,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample *n_samples* points uniformly on mesh surface area.

    Returns
    -------
    pts        : (n_samples, 3) float32 — sampled world positions
    face_idx   : (n_samples,)   int32   — which triangle each sample lives on
    bary_r1    : (n_samples,)   float32 — barycentric weight for vertex 1
    bary_r2    : (n_samples,)   float32 — barycentric weight for vertex 2
    bary_r3    : (n_samples,)   float32 — barycentric weight for vertex 0  (= 1-r1-r2)

    The barycentric weights are returned so callers can re-evaluate the same
    sample positions when vertex positions change (articulated bodies).
    """
    verts = np.asarray(vertices, dtype=np.float32)
    tris  = np.asarray(faces,    dtype=np.int32).reshape(-1, 3)
    rng = rng or np.random.default_rng()

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross  = np.cross(v1 - v0, v2 - v0)
    areas  = 0.5 * np.linalg.norm(cross, axis=1).astype(np.float64)
    total  = areas.sum()

    if total == 0.0 or len(tris) == 0:
        # Degenerate mesh — fall back to vertex positions.
        idx = rng.choice(
            len(verts), size=min(n_samples, len(verts)), replace=False
        )
        pts = verts[idx]
        dummy = np.zeros(len(pts), dtype=np.float32)
        return pts, idx.astype(np.int32), dummy, dummy, np.ones_like(dummy)

    probs     = (areas / total).astype(np.float64)
    face_idx  = rng.choice(len(tris), size=n_samples, p=probs).astype(np.int32)

    # Uniform point in triangle via square-root trick.
    r1 = rng.random(n_samples).astype(np.float32)
    r2 = rng.random(n_samples).astype(np.float32)
    sq = np.sqrt(r1)
    bary_r1 = (1.0 - sq).astype(np.float32)           # weight for v0
    bary_r2 = (sq * (1.0 - r2)).astype(np.float32)    # weight for v1
    bary_r3 = (sq * r2).astype(np.float32)             # weight for v2

    t0  = verts[tris[face_idx, 0]]
    t1  = verts[tris[face_idx, 1]]
    t2  = verts[tris[face_idx, 2]]
    pts = (bary_r1[:, None] * t0
           + bary_r2[:, None] * t1
           + bary_r3[:, None] * t2).astype(np.float32)
    return pts, face_idx, bary_r1, bary_r2, bary_r3


def _eval_bary(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_idx: np.ndarray,
    bary_r1: np.ndarray,
    bary_r2: np.ndarray,
    bary_r3: np.ndarray,
) -> np.ndarray:
    """Re-evaluate previously sampled barycentric points with new vertex positions."""
    tris = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    verts = np.asarray(vertices, dtype=np.float32)
    t0 = verts[tris[face_idx, 0]]
    t1 = verts[tris[face_idx, 1]]
    t2 = verts[tris[face_idx, 2]]
    return (bary_r1[:, None] * t0
            + bary_r2[:, None] * t1
            + bary_r3[:, None] * t2).astype(np.float32)


def _y_up_points_to_z_up(value: np.ndarray) -> np.ndarray:
    points = np.asarray(value, dtype=np.float32)
    result = np.empty_like(points)
    result[..., 0] = points[..., 0]
    result[..., 1] = -points[..., 2]
    result[..., 2] = points[..., 1]
    return result


def _y_up_quat_to_z_up(value: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(value, dtype=np.float32)
    return np.asarray([w, x, -z, y], dtype=np.float32)


def _colors_to_uint8(value: np.ndarray) -> np.ndarray:
    colors = np.asarray(value)
    if colors.ndim != 2 or colors.shape[1] < 3:
        raise ValueError(
            f"point colors must have shape (N, 3+), got {colors.shape}"
        )
    colors = colors[:, :3]
    if colors.dtype.kind == "f":
        colors = np.nan_to_num(colors, nan=0.0)
        if colors.size and float(colors.max()) <= 1.0:
            colors = colors * 255.0
    return np.clip(colors, 0, 255).astype(np.uint8)


def _write_ply_binary(path: Path,
                      points: np.ndarray,
                      colors: np.ndarray) -> None:
    """Write a minimal binary little-endian PLY with XYZ + RGB."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(points)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode()
    pts = points.astype(np.float32)
    col = colors.astype(np.uint8)
    data = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                               ("r", "u1"),  ("g", "u1"),  ("b", "u1")])
    data["x"] = pts[:, 0]
    data["y"] = pts[:, 1]
    data["z"] = pts[:, 2]
    data["r"] = col[:, 0]
    data["g"] = col[:, 1]
    data["b"] = col[:, 2]
    with open(path, "wb") as f:
        f.write(header)
        f.write(data.tobytes())


def _compute_scene_flow(
    pts_list: list[np.ndarray],
    times_list: list[float],
) -> list[np.ndarray]:
    """Backward-difference per-point velocities (m/s).

    vel[0] = 0 (no previous frame).
    vel[i] = (pts[i] - pts[i-1]) / (t[i] - t[i-1]) for i >= 1.
    If N changes between consecutive frames, vel[i] = 0 (no correspondence).
    Invalid/padded points also receive zero velocity.
    """
    vels: list[np.ndarray] = [np.zeros_like(pts_list[0])]
    for i in range(1, len(pts_list)):
        dt = float(times_list[i]) - float(times_list[i - 1])
        p_cur = pts_list[i]
        p_prv = pts_list[i - 1]
        if dt > 0.0 and p_cur.shape == p_prv.shape:
            velocity = np.zeros_like(p_cur)
            valid = (
                np.isfinite(p_cur).all(axis=1)
                & np.isfinite(p_prv).all(axis=1)
            )
            velocity[valid] = (
                (p_cur[valid] - p_prv[valid]) / dt
            ).astype(np.float32)
            vels.append(velocity)
        else:
            vels.append(np.zeros_like(p_cur))
    return vels


def _render_flow_video(
    pts_list: list[np.ndarray],
    vel_list: list[np.ndarray],
    col_list: list[np.ndarray],
    times_list: list[float],
    out_path: Path,
    fps: float,
    arrow_scale: float,
    subsample: int,
    bg_color: str = "white",
    point_color: tuple[int, int, int] | None = None,
    arrow_color: tuple[int, int, int] | None = None,
) -> None:
    """Render a scene-flow video: 2-view (XY top / XZ front) with velocity arrows.

    bg_color    : matplotlib colour string for figure/axes background.
    point_color : fixed RGB (0-255) for all points; None → use per-label colours.
    arrow_color : fixed RGB (0-255) for all arrows; None → hot colourmap by magnitude.

    A fixed subsample of points is used every frame for consistent visual tracking.
    Arrow length encodes velocity magnitude (scaled by arrow_scale).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import imageio.v2 as imageio

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Auto-detect foreground colour from background luminance.
    try:
        bg_rgb = np.array(matplotlib.colors.to_rgb(bg_color))
    except ValueError:
        bg_rgb = np.array([1.0, 1.0, 1.0])
    luminance = float(bg_rgb @ [0.299, 0.587, 0.114])
    fg_color  = "black" if luminance > 0.5 else "white"
    spine_col = "#888"

    # Sub-sample simulation frames so video duration == simulation duration.
    # times_list carries real simulation timestamps, so we use the span to
    # derive how many video frames are needed: n = round(sim_duration * fps).
    sim_duration  = float(times_list[-1] - times_list[0]) if len(times_list) > 1 else 0.0
    n_sim_frames  = len(pts_list)
    n_video_frames = max(2, round(sim_duration * fps))
    frame_indices = np.round(
        np.linspace(0, n_sim_frames - 1, n_video_frames)
    ).astype(int)

    pts_list   = [pts_list[i]   for i in frame_indices]
    vel_list   = [vel_list[i]   for i in frame_indices]
    col_list   = [col_list[i]   for i in frame_indices]
    times_list = [times_list[i] for i in frame_indices]

    n_total = len(pts_list[0])
    k = min(subsample, n_total)
    rng = np.random.default_rng(42)
    idx = rng.choice(n_total, k, replace=False)

    # Global velocity scale: 95th percentile magnitude across all frames.
    all_mags = np.concatenate([np.linalg.norm(v[idx], axis=1) for v in vel_list])
    vmax = float(np.percentile(all_mags[all_mags > 1e-6], 95)) if (all_mags > 1e-6).any() else 1.0
    norm = mcolors.Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.cm.hot  # type: ignore[attr-defined]

    # Fixed point/arrow colours (normalised to [0,1]).
    pt_c_fixed: np.ndarray | None = (
        np.array(point_color, dtype=np.float32)[:3] / 255.0
        if point_color is not None else None
    )
    ar_c_fixed: tuple | None = (
        tuple(c / 255.0 for c in arrow_color[:3]) + (0.85,)
        if arrow_color is not None else None
    )

    # Axis bounds: pad 10 % around full point cloud extent.
    all_pts = np.concatenate(pts_list, axis=0)
    def _bounds(a):
        lo, hi = float(a.min()), float(a.max())
        pad = max((hi - lo) * 0.1, 0.05)
        return lo - pad, hi + pad

    xlo, xhi = _bounds(all_pts[:, 0])
    ylo, yhi = _bounds(all_pts[:, 1])
    zlo, zhi = _bounds(all_pts[:, 2])

    logger.info(
        "scene flow video: {} sim frames → {} video frames ({:.1f}s @ {} fps), "
        "{} pts/frame (sub-sampled from {}), vmax={:.4f} m/s → {}",
        n_sim_frames, n_video_frames, sim_duration, fps,
        k, n_total, vmax, out_path,
    )

    frames_written = 0
    with imageio.get_writer(str(out_path), fps=fps, format="ffmpeg",
                            output_params=["-vcodec", "libx264", "-crf", "18"]) as writer:
        for pts, vel, col, t in zip(pts_list, vel_list, col_list, times_list):
            pts_s = pts[idx]
            vel_s = vel[idx]
            mag_s = np.linalg.norm(vel_s, axis=1)

            # Point colours.
            if pt_c_fixed is not None:
                c_pts = np.tile(pt_c_fixed[None], (k, 1))
            else:
                c_pts = col[idx].astype(np.float32) / 255.0

            # Arrow colours.
            if ar_c_fixed is not None:
                c_arr = ar_c_fixed
            else:
                c_arr = cmap(norm(mag_s))   # (k, 4) per-arrow RGBA

            # Only show arrows for points with meaningful motion (> 1 % of vmax).
            moving = mag_s > vmax * 0.01
            # Scale: arrow_scale world-units per (vmax m/s) → arrows proportional to speed.
            dv = vel_s * (arrow_scale / max(vmax, 1e-6))

            fig, (ax_xy, ax_xz) = plt.subplots(1, 2, figsize=(12, 5), dpi=90,
                                                facecolor=bg_color)
            fig.suptitle(f"Scene Flow   t = {t:.3f} s", color=fg_color, fontsize=11)

            for ax, xi, yi, xl, yl, alo, ahi in (
                (ax_xy, 0, 1, "X (m)", "Y (m)", xlo, xhi),
                (ax_xz, 0, 2, "X (m)", "Z (m)", xlo, xhi),
            ):
                ax.set_facecolor(bg_color)
                ax.tick_params(colors=fg_color, labelsize=7)
                for spine in ax.spines.values():
                    spine.set_edgecolor(spine_col)
                ax.set_xlabel(xl, color=fg_color, fontsize=8)
                ax.set_ylabel(yl, color=fg_color, fontsize=8)
                ax.set_title("Top (XY)" if yi == 1 else "Front (XZ)",
                             color=fg_color, fontsize=9)
                ax.set_xlim(xlo, xhi)
                ax.set_ylim(alo, ahi)

                ax.scatter(pts_s[:, xi], pts_s[:, yi],
                           c=c_pts, s=2, zorder=2, alpha=0.8, linewidths=0)

                if moving.any():
                    # When arrow colour is per-point, index it; otherwise pass scalar.
                    q_col = (c_arr[moving] if ar_c_fixed is None else c_arr)
                    ax.quiver(
                        pts_s[moving, xi], pts_s[moving, yi],
                        dv[moving, xi],    dv[moving, yi],
                        color=q_col,
                        angles="xy", scale_units="xy", scale=1.0,
                        width=0.003, headwidth=4, headlength=5,
                        zorder=3,
                    )

            # Colourbar only when using magnitude-based arrow colours.
            if ar_c_fixed is None:
                sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
                sm.set_array([])
                cb = fig.colorbar(sm, ax=[ax_xy, ax_xz], orientation="vertical",
                                  fraction=0.02, pad=0.01)
                cb.set_label("|v| m/s", color=fg_color, fontsize=8)
                cb.ax.yaxis.set_tick_params(color=fg_color)
                plt.setp(cb.ax.yaxis.get_ticklabels(), color=fg_color, fontsize=7)

            plt.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=90, facecolor=fig.get_facecolor())
            plt.close(fig)
            buf.seek(0)
            writer.append_data(imageio.imread(buf))
            frames_written += 1

    logger.info("scene flow video: {} frames written to {}", frames_written, out_path)


# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------

class PointCloudFrontend(Frontend):
    """Collects world-space geometry each frame and writes point clouds to disk.

    Parameters
    ----------
    out_path:
        For ``fmt="ply"``: path to an *output directory* (created if absent).
        For ``fmt="npz"``: path to the output ``.npz`` file.
    fmt:
        ``"ply"`` (one file per frame, default) or ``"npz"`` (single archive).
    include_meshes:
        Whether to include robot/cup mesh vertices in the cloud.
    include_particles:
        Whether to include MPM particle positions in the cloud.
    include_lines:
        Whether to include line/rod control points in the cloud.
    mesh_surface_samples:
        Number of points to sample uniformly from the surface of each mesh.
        Points are drawn area-weighted across triangles, so all faces (sides,
        top, bottom) get proportional coverage regardless of vertex density.
        Default: 4000.  Set lower (e.g. 500) for fast previews.
    particle_color:
        RGB tuple (0-255) used for all particle sources.
    seed:
        Base seed for deterministic, name-stable mesh surface sampling.
    view_up:
        Up axis of incoming simulator geometry. Y-up input is rotated into the
        platform's public right-handed Z-up frame.
    scene_flow:
        When True, per-point velocities are computed each frame (backward
        finite difference) and stored.  For ``fmt="npz"`` a ``velocities``
        array is added to the archive.  The video is only written when
        ``scene_flow_video_out`` is also set.
    scene_flow_video_out:
        Output path for the scene-flow MP4 video.  Set to None to skip.
    scene_flow_fps:
        Frame rate of the output video (default 10 fps).
    scene_flow_arrow_scale:
        Arrow length (in world units) that corresponds to a velocity equal
        to the 95th-percentile magnitude.  Larger → longer arrows.
    scene_flow_subsample:
        Number of points randomly sub-sampled from each frame for the video.
        Does not affect what is stored in the NPZ.
    scene_flow_bg_color:
        Background colour of the video (CSS colour string, default "white").
    scene_flow_point_color:
        Fixed RGB (0-255) for all points in the video.  None → use per-label colours.
    scene_flow_arrow_color:
        Fixed RGB (0-255) for all arrows.  None → hot colourmap by magnitude.
    """

    def __init__(
        self,
        out_path: str | Path,
        fmt: str = "ply",
        include_meshes: bool = True,
        include_particles: bool = True,
        include_lines: bool = True,
        mesh_surface_samples: int = 4000,
        particle_color: tuple[int, int, int] = (30, 120, 255),
        seed: int = 0,
        view_up: str = "z",
        # Scene flow
        scene_flow: bool = False,
        scene_flow_video_out: str | Path | None = None,
        scene_flow_fps: float = 30.0,
        scene_flow_arrow_scale: float = 0.1,
        scene_flow_subsample: int = 500,
        scene_flow_bg_color: str = "white",
        scene_flow_point_color: tuple[int, int, int] | None = None,
        scene_flow_arrow_color: tuple[int, int, int] | None = None,
    ) -> None:
        if fmt not in ("ply", "npz"):
            raise ValueError(f"PointCloudFrontend: fmt must be 'ply' or 'npz', got {fmt!r}")
        if view_up not in {"y", "z"}:
            raise ValueError(
                f"PointCloudFrontend: view_up must be 'y' or 'z', got {view_up!r}"
            )
        if mesh_surface_samples < 0:
            raise ValueError("mesh_surface_samples must be non-negative")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        self.out_path = Path(out_path)
        self.fmt = fmt
        self.include_meshes = include_meshes
        self.include_particles = include_particles
        self.include_lines = include_lines
        self.mesh_surface_samples = int(mesh_surface_samples)
        self.particle_color = tuple(int(c) for c in particle_color)
        self.seed = int(seed)
        self.view_up = str(view_up)

        # Scene flow
        self.scene_flow = bool(scene_flow)
        self.scene_flow_video_out = (
            Path(scene_flow_video_out) if scene_flow_video_out else None
        )
        self.scene_flow_fps          = float(scene_flow_fps)
        self.scene_flow_arrow_scale  = float(scene_flow_arrow_scale)
        self.scene_flow_subsample    = int(scene_flow_subsample)
        self.scene_flow_bg_color     = str(scene_flow_bg_color)
        self.scene_flow_point_color  = (
            tuple(int(c) for c in scene_flow_point_color)  # type: ignore[assignment]
            if scene_flow_point_color is not None else None
        )
        self.scene_flow_arrow_color  = (
            tuple(int(c) for c in scene_flow_arrow_color)  # type: ignore[assignment]
            if scene_flow_arrow_color is not None else None
        )

        # Per-frame staging: name → (N, 3) float32
        self._stage_meshes: dict[str, np.ndarray] = {}    # world-space surface pts
        self._stage_particles: dict[str, np.ndarray] = {} # world-space pts
        self._stage_particle_colors: dict[
            str, np.ndarray | None
        ] = {}
        self._stage_lines: dict[str, np.ndarray] = {}     # world-space control pts
        # Color assigned at registration time
        self._mesh_colors: dict[str, tuple[int, int, int]] = {}
        self._mesh_point_colors: dict[str, np.ndarray] = {}
        self._line_colors: dict[str, tuple[int, int, int]] = {}
        # Barycentric sample data for re-evaluation when vertices change (articulated bodies)
        # name → (faces_array, face_idx, bary_r1, bary_r2, bary_r3)
        self._mesh_bary: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._deformable_meshes: set[str] = set()
        self._mesh_updated_since_frame: set[str] = set()

        # NPZ accumulation buffers
        self._npz_times: list[float] = []
        self._npz_chunks: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        # labels in registration order
        self._labels: list[str] = []
        self._source_kinds: dict[str, str] = {}
        self._source_counts: dict[str, int] = {}
        self._source_metadata: dict[str, dict[str, Any]] = {}
        self._sequence_metadata: dict[str, Any] = {}

        # Action active at a frame describes the transition to the next frame.
        self._action_stage: dict[str, np.ndarray] = {}
        self._action_slices: dict[str, tuple[int, int]] = {}
        self._action_width: int = 0
        self._action_frames: list[np.ndarray] = []

        # Scene-flow buffers (populated when scene_flow=True)
        self._sf_pts:   list[np.ndarray] = []
        self._sf_times: list[float]      = []
        self._sf_cols:  list[np.ndarray] = []

        self.frame_idx: int = 0
        logger.info(
            "PointCloudFrontend: fmt={}, out={}, meshes={}, particles={}, "
            "lines={}, scene_flow={}",
            fmt, self.out_path, include_meshes, include_particles,
            include_lines, scene_flow,
        )
        if self.scene_flow and self.scene_flow_video_out:
            logger.info(
                "PointCloudFrontend: scene flow video → {} ({} fps, {} pts/frame)",
                self.scene_flow_video_out, self.scene_flow_fps, self.scene_flow_subsample,
            )

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def _register_source(self, name: str, kind: str, count: int) -> None:
        if name in self._source_kinds:
            raise ValueError(
                f"PointCloudFrontend: source {name!r} was registered twice"
            )
        if count < 0:
            raise ValueError(f"source {name!r} has negative point count")
        self._labels.append(name)
        self._source_kinds[name] = kind
        self._source_counts[name] = int(count)
        self._source_metadata[name] = {}

    def _rng_for_source(self, name: str) -> np.random.Generator:
        digest = hashlib.blake2b(
            name.encode("utf-8"), digest_size=8
        ).digest()
        name_seed = int.from_bytes(digest, "little", signed=False)
        return np.random.default_rng(
            np.random.SeedSequence([self.seed, name_seed])
        )

    def _points_to_public_frame(self, value: np.ndarray) -> np.ndarray:
        points = np.asarray(value, dtype=np.float32)
        if self.view_up == "y":
            return _y_up_points_to_z_up(points)
        return points

    def add_mesh(self, name: str, vertices: np.ndarray, indices: np.ndarray,
                 color: tuple[float, float, float] = (0.8, 0.8, 0.85),
                 solid: bool = False, normals: np.ndarray | None = None,
                 vertex_colors: np.ndarray | None = None,
                 texcoords: np.ndarray | None = None,
                 albedo_texture: np.ndarray | None = None) -> None:
        if not self.include_meshes:
            return
        rgb = tuple(int(c * 255) for c in color[:3])
        self._mesh_colors[name] = rgb  # type: ignore[assignment]
        public_vertices = self._points_to_public_frame(vertices)
        # Sample uniformly on the mesh surface (area-weighted per triangle).
        pts, face_idx, r1, r2, r3 = _sample_mesh_surface(
            public_vertices,
            indices,
            self.mesh_surface_samples,
            rng=self._rng_for_source(name),
        )
        faces = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
        self._mesh_bary[name] = (faces, face_idx, r1, r2, r3)
        self._stage_meshes[name] = pts
        if vertex_colors is not None:
            source_colors = _colors_to_uint8(vertex_colors)
            if len(source_colors) != len(public_vertices):
                raise ValueError(
                    f"mesh {name!r} has {len(public_vertices)} vertices but "
                    f"{len(source_colors)} vertex colors"
                )
            has_surface_area = False
            if len(faces):
                triangle_vertices = public_vertices[faces]
                has_surface_area = bool(
                    np.linalg.norm(
                        np.cross(
                            triangle_vertices[:, 1]
                            - triangle_vertices[:, 0],
                            triangle_vertices[:, 2]
                            - triangle_vertices[:, 0],
                        ),
                        axis=1,
                    ).sum()
                    > 0.0
                )
            if has_surface_area:
                tris = faces[face_idx]
                sampled = (
                    r1[:, None] * source_colors[tris[:, 0]]
                    + r2[:, None] * source_colors[tris[:, 1]]
                    + r3[:, None] * source_colors[tris[:, 2]]
                )
            else:
                sampled = source_colors[face_idx]
            self._mesh_point_colors[name] = np.clip(
                sampled, 0, 255
            ).astype(np.uint8)
        self._register_source(name, "mesh", len(pts))

    def add_deformable_mesh(
        self,
        name: str,
        vertices: np.ndarray,
        indices: np.ndarray,
        color: tuple[float, float, float] = (0.8, 0.8, 0.85),
        solid: bool = True,
        normals: np.ndarray | None = None,
        vertex_colors: np.ndarray | None = None,
        texcoords: np.ndarray | None = None,
        albedo_texture: np.ndarray | None = None,
    ) -> None:
        self.add_mesh(
            name,
            vertices,
            indices,
            color=color,
            solid=solid,
            normals=normals,
            vertex_colors=vertex_colors,
            texcoords=texcoords,
            albedo_texture=albedo_texture,
        )
        if name in self._source_metadata:
            self._deformable_meshes.add(name)
            self._source_metadata[name].update(
                {"dynamic": True, "motion": "deformable"}
            )

    def add_particles(self, name: str, count: int, radius: float,
                      color: tuple[float, float, float] = (0.2, 0.5, 1.0)) -> None:
        if not self.include_particles:
            return
        self._stage_particles[name] = np.zeros((count, 3), dtype=np.float32)
        self._stage_particle_colors[name] = None
        self._register_source(name, "particles", int(count))

    def add_lines(
        self,
        name: str,
        n_strips: int,
        points_per_strip: int,
        color: tuple[float, float, float] = (0.85, 0.55, 0.20),
        radius: float = 0.0008,
    ) -> None:
        del radius
        if not self.include_lines:
            return
        count = int(n_strips) * int(points_per_strip)
        self._stage_lines[name] = np.zeros((count, 3), dtype=np.float32)
        self._line_colors[name] = tuple(
            int(component * 255) for component in color[:3]
        )
        self._register_source(name, "lines", count)

    def add_plane(
        self,
        name: str,
        normal: np.ndarray,
        offset: float,
        extent: float,
        color: tuple[float, float, float] = (0.45, 0.45, 0.48),
    ) -> None:
        if not self.include_meshes:
            return
        n = np.asarray(normal, dtype=np.float32).reshape(3)
        length = float(np.linalg.norm(n))
        if length <= 0.0:
            raise ValueError(f"plane {name!r} has a zero normal")
        if extent <= 0.0:
            raise ValueError(f"plane {name!r} extent must be positive")
        n /= length
        reference = (
            np.array([1.0, 0.0, 0.0], dtype=np.float32)
            if abs(float(n[0])) < 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        )
        tangent_u = np.cross(n, reference)
        tangent_u /= np.linalg.norm(tangent_u)
        tangent_v = np.cross(n, tangent_u)
        half = float(extent) * 0.5
        center = n * (float(offset) / length)
        vertices = np.stack(
            [
                center - half * tangent_u - half * tangent_v,
                center + half * tangent_u - half * tangent_v,
                center + half * tangent_u + half * tangent_v,
                center - half * tangent_u + half * tangent_v,
            ],
            axis=0,
        )
        self.add_mesh(
            name,
            vertices,
            np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
            color=color,
            solid=False,
        )

    def set_source_metadata(
        self, name: str, metadata: dict[str, Any]
    ) -> None:
        if name not in self._source_metadata:
            # A filtered-out source (for example include_meshes=False) is not
            # an error for composed frontends.
            return
        self._source_metadata[name].update(dict(metadata))

    def set_sequence_metadata(self, metadata: dict[str, Any]) -> None:
        self._sequence_metadata.update(dict(metadata))

    def set_next_action(self, name: str, action: np.ndarray) -> None:
        value = np.asarray(action)
        if value.dtype.kind not in "biuf":
            raise TypeError(
                f"action {name!r} must be numeric, got dtype {value.dtype}"
            )
        value = value.astype(np.float32, copy=False).reshape(-1)
        if name not in self._action_slices:
            if self.frame_idx:
                raise RuntimeError(
                    "new action components must be registered before the "
                    "first point-cloud frame"
                )
            start = self._action_width
            stop = start + len(value)
            self._action_slices[name] = (start, stop)
            self._action_width = stop
        start, stop = self._action_slices[name]
        if len(value) != stop - start:
            raise ValueError(
                f"action {name!r} changed width from {stop - start} "
                f"to {len(value)}"
            )
        self._action_stage[name] = value.copy()

    # ------------------------------------------------------------------
    # Per-frame updates
    # ------------------------------------------------------------------

    def update_pose(self, name: str, pos: np.ndarray, quat: np.ndarray) -> None:
        """Mesh moved as a rigid body: re-transform stored vertices."""
        if name not in self._stage_meshes:
            return
        if (
            name in self._mesh_updated_since_frame
            and name not in self._deformable_meshes
        ):
            # Regular meshes use either world-space update_mesh() or a rigid
            # update_pose(). Some legacy demos broadcast both for the benefit
            # of different frontends; applying both here would transform the
            # world-space vertices twice.
            self._source_metadata[name].setdefault("dynamic", True)
            self._source_metadata[name]["motion"] = "rigid"
            return
        from ..transforms import quat_to_mat3
        q = np.asarray(quat, dtype=np.float32)
        p = np.asarray(pos,  dtype=np.float32)
        if self.view_up == "y":
            q = _y_up_quat_to_z_up(q)
            p = _y_up_points_to_z_up(p)
        # _stage_meshes[name] holds subsampled body-frame verts — but after the
        # first update_pose they hold *world* verts.  We stash the rest copy so
        # we always transform from rest frame, matching rerun.py.
        rest_key = f"__rest_{name}"
        if rest_key not in self._stage_meshes:
            self._stage_meshes[rest_key] = self._stage_meshes[name].copy()
        rest = self._stage_meshes[rest_key]
        R = quat_to_mat3(q)
        self._stage_meshes[name] = (rest @ R.T + p).astype(np.float32)
        self._source_metadata[name].setdefault("dynamic", True)
        self._source_metadata[name].setdefault("motion", "rigid")

    def update_mesh(self, name: str, vertices: np.ndarray,
                    normals: np.ndarray | None = None) -> None:
        if name not in self._stage_meshes:
            return
        bary = self._mesh_bary.get(name)
        if bary is None:
            return
        faces, face_idx, r1, r2, r3 = bary
        # Re-evaluate the stored barycentric samples with the new vertex positions
        # so articulated-body deformation is captured per-frame.
        self._stage_meshes[name] = _eval_bary(
            self._points_to_public_frame(vertices),
            faces,
            face_idx,
            r1,
            r2,
            r3,
        )
        self._mesh_updated_since_frame.add(name)
        self._source_metadata[name].setdefault("dynamic", True)
        self._source_metadata[name].setdefault(
            "motion",
            (
                "deformable"
                if name in self._deformable_meshes
                else "vertex_update"
            ),
        )

    def update_particles(self, name: str, positions: np.ndarray,
                         colors: np.ndarray | None = None) -> None:
        if not self.include_particles:
            return
        if name in self._stage_particles:
            value = self._points_to_public_frame(
                np.asarray(positions, dtype=np.float32).reshape(-1, 3)
            )
            capacity = self._source_counts[name]
            if len(value) > capacity:
                raise ValueError(
                    f"particle source {name!r} grew from registered capacity "
                    f"{capacity} to {len(value)}; stable scene-flow point IDs "
                    "require a fixed maximum count"
                )
            self._stage_particles[name] = value
            if colors is not None:
                point_colors = _colors_to_uint8(colors)
                if len(point_colors) != len(value):
                    raise ValueError(
                        f"particle source {name!r} has {len(value)} points "
                        f"but {len(point_colors)} colors"
                    )
                self._stage_particle_colors[name] = point_colors

    def update_lines(self, name: str, positions: np.ndarray) -> None:
        if not self.include_lines or name not in self._stage_lines:
            return
        value = self._points_to_public_frame(
            np.asarray(positions, dtype=np.float32).reshape(-1, 3)
        )
        capacity = self._source_counts[name]
        if len(value) > capacity:
            raise ValueError(
                f"line source {name!r} grew from registered capacity "
                f"{capacity} to {len(value)}"
            )
        self._stage_lines[name] = value
        self._source_metadata[name].setdefault("dynamic", True)
        self._source_metadata[name].setdefault("motion", "line")

    # ------------------------------------------------------------------
    # Frame flush
    # ------------------------------------------------------------------

    def frame(self, t: float) -> None:
        parts_pts: list[np.ndarray] = []
        parts_col: list[np.ndarray] = []
        parts_lbl: list[np.ndarray] = []
        parts_valid: list[np.ndarray] = []

        label_to_idx = {l: i for i, l in enumerate(self._labels)}

        # Iterate in registration order and reserve every source's full
        # capacity. This keeps point IDs and all downstream source offsets
        # stable even if a particle/line source temporarily has fewer points.
        for name in self._labels:
            kind = self._source_kinds[name]
            capacity = self._source_counts[name]
            if kind == "mesh":
                current = self._stage_meshes[name]
                rgb = self._mesh_colors.get(name, (200, 200, 215))
                point_colors = self._mesh_point_colors.get(name)
            elif kind == "particles":
                current = self._stage_particles[name]
                rgb = self.particle_color
                point_colors = self._stage_particle_colors.get(name)
            elif kind == "lines":
                current = self._stage_lines[name]
                rgb = self._line_colors.get(name, (217, 140, 51))
                point_colors = None
            else:  # pragma: no cover - guarded by registration helpers
                raise RuntimeError(f"unknown point-cloud source kind: {kind}")

            if len(current) > capacity:
                raise RuntimeError(
                    f"source {name!r} exceeded registered capacity {capacity}"
                )
            padded = np.full((capacity, 3), np.nan, dtype=np.float32)
            padded[:len(current)] = current
            valid = np.zeros(capacity, dtype=bool)
            valid[:len(current)] = np.isfinite(current).all(axis=1)

            parts_pts.append(padded)
            padded_colors = np.full(
                (capacity, 3), rgb, dtype=np.uint8
            )
            if point_colors is not None:
                padded_colors[:len(point_colors)] = point_colors
            parts_col.append(padded_colors)
            parts_lbl.append(
                np.full(capacity, label_to_idx[name], dtype=np.uint16)
            )
            parts_valid.append(valid)

        if not parts_pts:
            self.frame_idx += 1
            return

        all_pts = np.concatenate(parts_pts, axis=0)
        all_col = np.concatenate(parts_col, axis=0)
        all_lbl = np.concatenate(parts_lbl, axis=0)
        all_valid = np.concatenate(parts_valid, axis=0)

        action_frame = np.full(
            self._action_width, np.nan, dtype=np.float32
        )
        for name, (start, stop) in self._action_slices.items():
            value = self._action_stage.get(name)
            if value is not None:
                action_frame[start:stop] = value
        self._action_frames.append(action_frame)

        # Scene flow: accumulate pts/cols per frame (backward-difference in close()).
        if self.scene_flow:
            self._sf_pts.append(all_pts.copy())
            self._sf_times.append(float(t))
            self._sf_cols.append(all_col.copy())

        if self.fmt == "ply":
            out = self.out_path / f"frame_{self.frame_idx:06d}.ply"
            _write_ply_binary(out, all_pts[all_valid], all_col[all_valid])
        else:
            # NPZ: accumulate for close()
            self._npz_times.append(float(t))
            self._npz_chunks.append(
                (all_pts, all_col, all_lbl, all_valid)
            )

        self._mesh_updated_since_frame.clear()
        self.frame_idx += 1

    # ------------------------------------------------------------------
    # Finalise
    # ------------------------------------------------------------------

    def close(self) -> None:
        # --- PLY mode ---
        if self.fmt == "ply":
            logger.info(
                "PointCloudFrontend: {} PLY files written to {}",
                self.frame_idx, self.out_path,
            )
            self._maybe_write_flow_video()
            return

        # --- NPZ mode ---
        if not self._npz_chunks:
            logger.warning("PointCloudFrontend: no frames captured, skipping NPZ write")
            self._maybe_write_flow_video()
            return

        F = len(self._npz_chunks)
        pts_arr = np.stack(
            [item[0] for item in self._npz_chunks], axis=0
        )
        col_arr = np.stack(
            [item[1] for item in self._npz_chunks], axis=0
        )
        lbl_arr = np.stack(
            [item[2] for item in self._npz_chunks], axis=0
        )
        valid_arr = np.stack(
            [item[3] for item in self._npz_chunks], axis=0
        )
        max_n = pts_arr.shape[1]

        source_index = np.concatenate(
            [
                np.full(
                    self._source_counts[name],
                    index,
                    dtype=np.int32,
                )
                for index, name in enumerate(self._labels)
            ]
        )
        actions = None
        if self._action_width:
            frame_actions = np.stack(self._action_frames, axis=0)
            actions = frame_actions[:-1]

        sequence = SceneFlowSequence.from_dense(
            times=np.asarray(self._npz_times, dtype=np.float64),
            points=pts_arr,
            valid=valid_arr,
            colors=col_arr,
            point_ids=np.arange(max_n, dtype=np.int64),
            source_index=source_index,
            source_names=self._labels,
            source_kinds=[
                self._source_kinds[name] for name in self._labels
            ],
            source_metadata=[
                self._source_metadata[name] for name in self._labels
            ],
            actions=actions,
            action_names=tuple(self._action_slices),
            action_slices=self._action_slices,
            metadata={
                **self._sequence_metadata,
                "coordinate_frame": "world",
                "coordinate_convention": "right-handed-z-up",
                "source_view_up": self.view_up,
                "distance_unit": "metre",
                "flow_semantics": "forward_displacement",
                "action_alignment": "frame_t_to_frame_t_plus_1",
                "mesh_surface_sampling_seed": self.seed,
            },
        )
        save_kwargs: dict[str, np.ndarray] = sequence.to_npz_dict()
        if not self.scene_flow:
            # Preserve the historical "plain point sequence" storage cost.
            # SceneFlowSequence.load can derive flow later when requested.
            save_kwargs.pop("schema")
            save_kwargs.pop("flow")
            save_kwargs.pop("flow_valid")

        # Compatibility fields for existing pointcloud consumers.
        save_kwargs.update(
            label_idx=lbl_arr,
            labels=np.asarray(json.dumps(self._labels)),
        )

        # Legacy scene flow was a backward-difference velocity at every frame.
        if self.scene_flow and len(self._sf_pts) > 1:
            vels = _compute_scene_flow(self._sf_pts, self._sf_times)
            vel_arr = np.stack(vels, axis=0)
            vel_arr[~valid_arr] = 0.0
            save_kwargs["velocities"] = vel_arr

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.out_path.with_name(f".{self.out_path.name}.tmp")
        try:
            with open(tmp_path, "wb") as f:
                np.savez_compressed(f, **save_kwargs)
            tmp_path.replace(self.out_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        logger.info(
            "PointCloudFrontend: NPZ written {} frames × {} pts → {}",
            F, max_n, self.out_path,
        )

        self._maybe_write_flow_video()

    def _maybe_write_flow_video(self) -> None:
        if not self.scene_flow or not self.scene_flow_video_out:
            return
        if len(self._sf_pts) < 2:
            logger.warning("PointCloudFrontend: not enough frames for scene flow video")
            return
        # Video projection needs a fixed finite subset. Dataset output retains
        # the full valid masks; the diagnostic video uses only points that
        # exist in every frame.
        common_valid = np.logical_and.reduce(
            [np.isfinite(points).all(axis=1) for points in self._sf_pts]
        )
        if not common_valid.any():
            logger.warning(
                "PointCloudFrontend: no persistent finite points for "
                "scene flow video"
            )
            return
        points = [item[common_valid] for item in self._sf_pts]
        colors = [item[common_valid] for item in self._sf_cols]
        vels = _compute_scene_flow(points, self._sf_times)
        _render_flow_video(
            pts_list=points,
            vel_list=vels,
            col_list=colors,
            times_list=self._sf_times,
            out_path=self.scene_flow_video_out,
            fps=self.scene_flow_fps,
            arrow_scale=self.scene_flow_arrow_scale,
            subsample=self.scene_flow_subsample,
            bg_color=self.scene_flow_bg_color,
            point_color=self.scene_flow_point_color,
            arrow_color=self.scene_flow_arrow_color,
        )
