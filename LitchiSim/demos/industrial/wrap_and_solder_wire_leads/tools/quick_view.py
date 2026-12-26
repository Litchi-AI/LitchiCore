"""Low-resolution previews for physics iteration with Newton's own viewer (``newton.viewer.ViewerGL``, headless);
the film is rendered with OVRTX."""
from __future__ import annotations

import imageio.v2 as imageio
import numpy as np
import pyglet
import warp as wp

pyglet.options["headless"] = True       # EGL, no display (set before pyglet.gl is imported)

import newton  # noqa: E402
import newton.viewer  # noqa: E402


POINTS = 1 << 16        # sphere buffer size of a view


class QuickView:
    """One headless GL viewer of a Newton model; ``look`` then ``frame`` renders the state from that camera."""

    def __init__(self, model: newton.Model, width=960, height=540):
        self.viewer = newton.viewer.ViewerGL(width=width, height=height, headless=True)
        self.viewer.set_model(model)
        self.viewer.show_collision = True       # the hands' collision meshes are their only geometry here
        cam = self.viewer.camera
        for attr, value in (("near", 0.0005), ("z_near", 0.0005)):
            if hasattr(cam, attr):
                setattr(cam, attr, value)
        self.t = 0.0

    def look(self, position, target):
        p, d = np.asarray(position, float), np.asarray(target, float) - np.asarray(position, float)
        yaw = float(np.degrees(np.arctan2(d[1], d[0])))
        pitch = float(np.degrees(np.arctan2(d[2], np.linalg.norm(d[:2]))))
        self.viewer.set_camera(wp.vec3(*p.tolist()), pitch, yaw)
        return self

    def frame(self, state, spheres=None) -> np.ndarray:
        """``spheres``: (points (n, 3), radius, rgb) drawn with the state (e.g. a liquid surface's vertices)."""
        v = self.viewer
        v.begin_frame(self.t)
        v.log_state(state)
        if spheres is not None and len(spheres[0]):
            pts, radius, rgb = spheres
            # the viewer's point buffer keeps its first size: pad to a fixed count (repeats of the first point)
            pts = np.asarray(pts, np.float32)[:: max(1, int(np.ceil(len(pts) / POINTS)))]
            pts = np.concatenate([pts, np.repeat(pts[:1], POINTS - len(pts), 0)])
            colour = wp.full(POINTS, wp.vec3(*map(float, rgb[:3])), dtype=wp.vec3, device=v.device)
            # arrays on the viewer's device (its kernels run there)
            v.log_points("/spheres", wp.array(pts, dtype=wp.vec3, device=v.device), float(radius), colour)
        v.end_frame()
        self.t += 1.0 / 30.0
        img = v.get_frame().numpy()
        return np.ascontiguousarray(img[..., :3]).astype(np.uint8)


def write(path, frames, fps=30):
    imageio.mimwrite(str(path), frames, fps=fps, codec="libx264", quality=8, macro_block_size=8)


def sheet(path, frames, cols=3, width=1280):
    rows = [np.concatenate(frames[i:i + cols] + [np.zeros_like(frames[0])] * (cols - len(frames[i:i + cols])), 1)
            for i in range(0, len(frames), cols)]
    img = np.concatenate(rows, 0)
    step = max(1, int(np.ceil(img.shape[1] / width)))
    imageio.imwrite(str(path), img[::step, ::step])
