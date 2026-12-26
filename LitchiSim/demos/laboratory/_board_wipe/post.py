"""The wipe's picture from OVRTX's RGB frames, on the GPU: white balance and exposure, the lens (lateral colour,
vignetting, shot-noise-like grain, a softening blur) and Blender's AgX view as a 65^3 LUT over log2 RGB
(agx_lut.py), as the source demos' live renderer did with an RTX HdrColor. ``render.picture`` in the config holds the
values; the OVRTX frames are display sRGB, so they are linearized first. Writes OUT/graded/*.png and OUT/board.mp4.

    python -m demos.laboratory._board_wipe.post --frames RENDER/rgb --lut agx_lut.npz --out OUT \\
        [--config configs/board_wipe_whiteboard.yaml] [--fps 24]
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp
import yaml
from PIL import Image

from litchisim.render.video import encode_png_sequence

from .textures import linear


@wp.func
def sample(hdr: wp.array3d(dtype=Any), k: int, cx: float, cy: float, dx: float, dy: float, s: float):
    """Channel k of the image at the centre + s (dx, dy), bilinear."""
    w = hdr.shape[1]
    h = hdr.shape[0]
    px = wp.clamp(cx + dx * s - 0.5, 0.0, float(w - 1))
    py = wp.clamp(cy + dy * s - 0.5, 0.0, float(h - 1))
    x0 = wp.min(int(px), w - 2)
    y0 = wp.min(int(py), h - 2)
    fx = px - float(x0)
    fy = py - float(y0)
    a = float(hdr[y0, x0, k]) * (1.0 - fx) + float(hdr[y0, x0 + 1, k]) * fx
    b = float(hdr[y0 + 1, x0, k]) * (1.0 - fx) + float(hdr[y0 + 1, x0 + 1, k]) * fx
    return a * (1.0 - fy) + b * fy


@wp.func
def grainy(e: float, grain: float, n: float):
    return wp.max(e + grain * wp.sqrt(e * 0.18 + 0.0004) * n, 0.0)


@wp.kernel
def lens(hdr: wp.array3d(dtype=Any), gain: wp.vec3, ca: float, vignette: float, grain: float, chroma: float, seed: int,
         dst: wp.array2d(dtype=wp.vec3)):
    """Exposure and white balance; lateral colour (red scaled out from the centre, blue in, ``ca`` px at the
    corners); vignetting (``vignette`` stops at the corners, from half the half-diagonal); grain: shot-noise-like
    (sigma ~ sqrt(x)), ``grain`` relative at mid grey, chroma ``chroma`` of it."""
    y, x = wp.tid()
    cx = float(hdr.shape[1]) * 0.5
    cy = float(hdr.shape[0]) * 0.5
    half = wp.sqrt(cx * cx + cy * cy)
    dx = float(x) + 0.5 - cx
    dy = float(y) + 0.5 - cy
    fall = wp.max(wp.sqrt(dx * dx + dy * dy) / half - 0.5, 0.0) / 0.5
    v = wp.pow(2.0, -vignette * fall * fall)
    state = wp.rand_init(seed, y * hdr.shape[1] + x)
    luma = wp.randn(state)
    r = sample(hdr, 0, cx, cy, dx, dy, 1.0 + ca / half) * gain[0] * v
    g = sample(hdr, 1, cx, cy, dx, dy, 1.0) * gain[1] * v
    b = sample(hdr, 2, cx, cy, dx, dy, 1.0 - ca / half) * gain[2] * v
    dst[y, x] = wp.vec3(grainy(r, grain, luma + chroma * wp.randn(state)), grainy(g, grain, luma + chroma * wp.randn(state)),
                        grainy(b, grain, luma + chroma * wp.randn(state)))


@wp.kernel
def blur(src: wp.array2d(dtype=wp.vec3), wts: wp.array(dtype=float), r: int, horizontal: int, dst: wp.array2d(dtype=wp.vec3)):
    y, x = wp.tid()
    acc = wp.vec3(0.0)
    for k in range(-r, r + 1):
        if horizontal == 1:
            acc += wts[k + r] * src[y, wp.clamp(x + k, 0, src.shape[1] - 1)]
        else:
            acc += wts[k + r] * src[wp.clamp(y + k, 0, src.shape[0] - 1), x]
    dst[y, x] = acc


@wp.func
def lut_at(lut: wp.array(dtype=wp.vec3), n: int, i: int, j: int, k: int):
    return lut[(i * n + j) * n + k]


@wp.func
def lut_pos(v: float, lo: float, hi: float, n: int):
    return wp.clamp((wp.log2(wp.max(v, 1.0e-12)) - lo) / (hi - lo), 0.0, 1.0) * float(n - 1)


@wp.kernel
def tonemap(src: wp.array2d(dtype=wp.vec3), lut: wp.array(dtype=wp.vec3), n: int, lo: float, hi: float,
            ldr: wp.array3d(dtype=wp.uint8)):
    """Linear RGB to display sRGB: trilinear in the AgX LUT over log2 RGB."""
    y, x = wp.tid()
    c = src[y, x]
    tr = lut_pos(c[0], lo, hi, n)
    tg = lut_pos(c[1], lo, hi, n)
    tb = lut_pos(c[2], lo, hi, n)
    i0 = wp.min(int(tr), n - 2)
    j0 = wp.min(int(tg), n - 2)
    k0 = wp.min(int(tb), n - 2)
    fr = tr - float(i0)
    fg = tg - float(j0)
    fb = tb - float(k0)
    c00 = lut_at(lut, n, i0, j0, k0) * (1.0 - fb) + lut_at(lut, n, i0, j0, k0 + 1) * fb
    c01 = lut_at(lut, n, i0, j0 + 1, k0) * (1.0 - fb) + lut_at(lut, n, i0, j0 + 1, k0 + 1) * fb
    c10 = lut_at(lut, n, i0 + 1, j0, k0) * (1.0 - fb) + lut_at(lut, n, i0 + 1, j0, k0 + 1) * fb
    c11 = lut_at(lut, n, i0 + 1, j0 + 1, k0) * (1.0 - fb) + lut_at(lut, n, i0 + 1, j0 + 1, k0 + 1) * fb
    rgb = (c00 * (1.0 - fg) + c01 * fg) * (1.0 - fr) + (c10 * (1.0 - fg) + c11 * fg) * fr
    for k in range(3):
        ldr[y, x, k] = wp.uint8(int(wp.clamp(rgb[k], 0.0, 1.0) * 255.0 + 0.5))


class Picture:
    """Linear RGB frames -> display RGB (uint8) with ``picture`` = dict(wb, exposure, ca_px, vignette, grain,
    chroma, soften); a missing lens term is off."""

    def __init__(self, lut_path, picture, shape, device="cuda:0"):
        lz = np.load(lut_path)
        self.device, self.picture = device, dict(picture)
        self.lut = wp.array(np.ascontiguousarray(lz["lut"].reshape(-1, 3), np.float32), dtype=wp.vec3, device=device)
        self.n, self.lo, self.hi = int(lz["n"]), float(lz["lo"]), float(lz["hi"])
        p = self.picture
        self.gain = wp.vec3(*(np.asarray(p.get("wb", (1.0, 1.0, 1.0))) * 2.0 ** float(p.get("exposure", 0.0))).tolist())
        s = float(p.get("soften", 0.0))
        x = np.arange(-2, 3)
        k = np.exp(-x * x / (2 * s * s)) if s > 0 else (x == 0).astype(float)
        self.wts = wp.array((k / k.sum()).astype(np.float32), dtype=float, device=device)
        # grain is set once softened: the blur leaves sum(k^2) of the noise's variance on each axis
        self.grain = float(p.get("grain", 0.0)) / float(np.sum((k / k.sum()) ** 2))
        self.a, self.b = (wp.zeros(shape, dtype=wp.vec3, device=device) for _ in range(2))
        self.ldr = wp.zeros((*shape, 3), dtype=wp.uint8, device=device)

    def __call__(self, image, seed):
        d, p, shape = self.device, self.picture, self.a.shape
        src = wp.array(np.ascontiguousarray(image, np.float32), dtype=float, device=d)
        wp.launch(lens, dim=shape, device=d, inputs=[src, self.gain, float(p.get("ca_px", 0.0)), float(p.get("vignette", 0.0)),
                                                     self.grain, float(p.get("chroma", 0.0)), int(seed), self.a])
        wp.launch(blur, dim=shape, device=d, inputs=[self.a, self.wts, 2, 1, self.b])
        wp.launch(blur, dim=shape, device=d, inputs=[self.b, self.wts, 2, 0, self.a])
        wp.launch(tonemap, dim=shape, device=d, inputs=[self.a, self.lut, self.n, self.lo, self.hi, self.ldr])
        return self.ldr.numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path, required=True, help="directory of OVRTX RGB frames (PNG)")
    ap.add_argument("--lut", type=Path, required=True, help="agx_lut.py's npz")
    ap.add_argument("--out", type=Path, required=True, help="a new directory for the graded frames and the film")
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[3] / "configs" / "board_wipe.yaml")
    ap.add_argument("--fps", type=float, default=None, help="defaults to the config's render.fps")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    frames = sorted(args.frames.glob("*.png"))
    if not frames:
        ap.error(f"no PNG frames in {args.frames}")
    graded = args.out / "graded"
    graded.mkdir(parents=True, exist_ok=False)
    wp.init()
    first = np.asarray(Image.open(frames[0]))
    picture = Picture(args.lut, cfg["render"].get("picture", {}), first.shape[:2], device=args.device)
    for k, path in enumerate(frames):
        rgb = linear(np.asarray(Image.open(path), np.float32)[..., :3] / 255.0)
        Image.fromarray(picture(rgb, seed=k)).save(graded / path.name, compress_level=1)  # 1 s a frame at 6
    encode_png_sequence(graded, args.out / "board.mp4", fps=float(args.fps or cfg["render"]["fps"]))


if __name__ == "__main__":
    main()
