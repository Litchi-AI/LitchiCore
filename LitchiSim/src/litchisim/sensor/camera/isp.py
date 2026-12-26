"""Optional post-lens blur, vignette, tone mapping and sensor noise for RGB captures.

The C391 profile uses cam0 for the head, cam1 for the right wrist and cam2
for the left wrist. OpenCV is needed only when processing an image.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from functools import lru_cache
from pathlib import Path
from threading import local
from typing import Any

import numpy as np

DEFAULT_PROFILE_PATH = (
    Path(__file__).resolve().parents[4] / "configs/camera_isp/realsense_c391.json"
)
CAMS = ("cam0", "cam1", "cam2")

# OpenCV releases the GIL. Never share mutable work buffers between camera threads.
_work = local()


@lru_cache(maxsize=4)
def _profile(path: Path, _mtime_ns: int) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("isp_params", data)


def load_isp_profile(
    profile: dict[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Return the per-camera settings from a dictionary or JSON file."""
    if isinstance(profile, dict):
        return profile.get("isp_params", profile)
    path = Path(profile).resolve() if profile is not None else DEFAULT_PROFILE_PATH
    return {
        cam: dict(params)
        for cam, params in _profile(path, path.stat().st_mtime_ns).items()
    }


@lru_cache(maxsize=6)
def _get_vignette_map(h: int, w: int, v2: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / max(cx * cx + cy * cy, 1.0)
    # Linear irradiance falloff (1 - v2 * r^2) approximated in sRGB via ^(1/2.2)
    lin_gain = np.clip(1.0 - float(v2) * r2, 0.5, 1.0)
    srgb_gain = np.power(lin_gain, 1.0 / 2.2).astype(np.float32)
    arr = np.repeat(srgb_gain[:, :, None], 3, axis=2)
    return arr


@lru_cache(maxsize=16)
def _get_noise_sigma_lut(
    read_lin: float, shot_lin: float, srgb_cap: float
) -> np.ndarray:
    """Precompute exact 256-entry sRGB noise std LUT from linear Poisson-Gaussian CMOS model."""
    u = np.arange(256, dtype=np.float32) / 255.0
    lin = np.where(
        u <= 0.04045, u / 12.92, np.power(np.maximum((u + 0.055) / 1.055, 0.0), 2.4)
    )
    dsrgb_dlin = np.where(
        lin <= 0.0031308,
        12.92,
        (1.055 / 2.4) * np.power(np.maximum(lin, 1e-6), 1.0 / 2.4 - 1.0),
    )
    sigma_lin = np.sqrt(float(read_lin) ** 2 + float(shot_lin) * lin)
    # Exact Jacobian-transformed sRGB std (in 0..255 gray levels), naturally higher in shadows
    lut = np.clip(dsrgb_dlin * sigma_lin * 255.0, 0.0, float(srgb_cap)).astype(
        np.float32
    )
    return lut


@lru_cache(maxsize=16)
def _get_tone_lut(
    black_floor: float, shoulder_start: float, shoulder_max: float
) -> np.ndarray:
    """Precompute smooth 256-entry uint8 LUT for subtle black floor lift + CMOS highlight shoulder."""
    x = np.arange(256, dtype=np.float64)
    # 1. Smooth dark-current / stray-light toe lift (decays exponentially, zero midtone shift)
    y = x + float(black_floor) * np.exp(-x / 28.0)
    # 2. Smooth C1 highlight shoulder rolloff above shoulder_start
    s0 = float(shoulder_start)
    smax = float(shoulder_max)
    if smax < 255.0 and s0 < smax:
        span = max(smax - s0, 1.0)
        hi = y > s0
        y[hi] = s0 + span * np.tanh((y[hi] - s0) / span)
    # Ensure strictly non-decreasing uint8 LUT
    y = np.maximum.accumulate(np.clip(np.round(y), 0, 255)).astype(np.uint8)
    return y


_CHROMA_PROJ = np.array(
    [
        [1.0, 0.0],
        [-0.5, -0.5],
        [0.0, 1.0],
    ],
    dtype=np.float32,
)


def _get_scratch(h: int, w: int) -> dict[str, np.ndarray]:
    key = (h, w)
    if getattr(_work, "size", None) != key:
        hh, hw = max(1, h // 2), max(1, w // 2)
        buf = {
            "ny": np.empty((h, w), dtype=np.float32),
            "ny3": np.empty((h, w, 3), dtype=np.float32),
            "nc_half_2ch": np.empty((hh, hw, 2), dtype=np.float32),
            "nc_half_3ch": np.empty((hh, hw, 3), dtype=np.float32),
            "nc_full": np.empty((h, w, 3), dtype=np.float32),
            "xf": np.empty((h, w, 3), dtype=np.float32),
        }
        _work.buf = buf
        _work.size = key
    return _work.buf


def apply_real_c391_isp(
    rgb_uint8: np.ndarray,
    cam_name: str,
    *,
    profile: dict[str, Any] | str | Path | None = None,
    seed: int | None = None,
    enable_psf: bool = True,
    enable_noise: bool = True,
    enable_vignette: bool = True,
    enable_tone: bool = False,
) -> np.ndarray:
    """Apply measured physical C391/Orbbec camera optical & sensor ISP to an RGB uint8 image.

    Args:
        rgb_uint8: Input RGB image of shape `(H, W, 3)` and dtype `uint8`.
        cam_name: Camera identifier (`'cam0'`, `'cam1'`, or `'cam2'`).
        profile: Profile dict, JSON path, or `None` to load `realsense_c391.json`.
        seed: Optional integer seed for deterministic CMOS sensor noise.
        enable_psf: Apply measured per-camera optical MTF/PSF softness.
        enable_noise: Apply linear-calibrated Poisson-Gaussian luma + correlated chroma noise.
        enable_vignette: Apply subtle per-camera radial lens corner falloff.
        enable_tone: Apply subtle black-floor lift + CMOS highlight shoulder rolloff (opt-in).

    Returns:
        Processed RGB `uint8` image of the same shape `(H, W, 3)`.
    """
    if (
        rgb_uint8.ndim != 3
        or rgb_uint8.shape[2] != 3
        or rgb_uint8.dtype != np.uint8
        or not rgb_uint8.size
    ):
        raise ValueError(
            f"Expected (H, W, 3) uint8 RGB image, got shape={rgb_uint8.shape}, dtype={rgb_uint8.dtype}"
        )

    try:
        import cv2
    except ImportError as exc:
        raise ImportError("Camera ISP needs OpenCV. Install the vision extra.") from exc

    params_all = load_isp_profile(profile)
    if cam_name not in params_all:
        raise KeyError(
            f"Unknown cam_name '{cam_name}'. Available: {sorted(params_all)}"
        )
    p = params_all[cam_name]

    x = rgb_uint8
    h, w = x.shape[:2]

    # Stage 1: Optical Lens PSF / MTF softness (separable SIMD GaussianBlur)
    psf_sigma = float(p.get("psf_sigma_px", 0.0)) if enable_psf else 0.0
    unsharp = float(p.get("unsharp_amount", 0.0)) if enable_psf else 0.0
    if psf_sigma > 0.05:
        ksize = 2 * max(1, math.ceil(3.0 * psf_sigma)) + 1
        x = cv2.GaussianBlur(
            x,
            (ksize, ksize),
            sigmaX=psf_sigma,
            sigmaY=psf_sigma,
            borderType=cv2.BORDER_REPLICATE,
        )
    elif unsharp > 0.01:
        blur = cv2.GaussianBlur(x, (5, 5), sigmaX=0.9, borderType=cv2.BORDER_REPLICATE)
        x = cv2.addWeighted(x, 1.0 + unsharp, blur, -unsharp, 0.0)

    # Check if float32 pass is needed (vignette or sensor noise)
    vig_v2 = float(p.get("vignette_v2", 0.0)) if enable_vignette else 0.0
    read_lin = float(p.get("noise_read_lin", 0.0)) if enable_noise else 0.0
    shot_lin = float(p.get("noise_shot_lin", 0.0)) if enable_noise else 0.0
    do_vig = vig_v2 > 1e-4
    do_noise = enable_noise and (read_lin > 0.0 or shot_lin > 0.0)

    if do_vig or do_noise:
        buf = _get_scratch(h, w)
        xf = buf["xf"]
        if do_vig:
            vig_map = _get_vignette_map(h, w, vig_v2)
            cv2.multiply(x, vig_map, dst=xf, dtype=cv2.CV_32F)
        else:
            np.copyto(xf, x, casting="unsafe")

        if do_noise:
            rng = np.random.default_rng(seed)
            sigma_lut = _get_noise_sigma_lut(
                read_lin, shot_lin, float(p.get("noise_srgb_cap", 3.5))
            )
            # Green channel closely tracks luminance for fast per-pixel noise amplitude lookup
            amp = cv2.LUT(x[:, :, 1], sigma_lut)
            ny = buf["ny"]
            rng.standard_normal(ny.shape, dtype=np.float32, out=ny)
            cv2.multiply(ny, amp, dst=ny)

            chroma_scale = float(p.get("noise_chroma_scale", 0.55))
            if chroma_scale > 1e-3:
                # Half-resolution 2-ch (Cr, Cb) noise projected to RGB in C++ SIMD,
                # then bilinearly upsampled (models Bayer demosaicing / 4:2:0 chroma correlation)
                mid_sigma = float(sigma_lut[120]) * chroma_scale
                nc_2 = buf["nc_half_2ch"]
                rng.standard_normal(nc_2.shape, dtype=np.float32, out=nc_2)
                nc_2 *= mid_sigma
                nc_3 = cv2.transform(nc_2, _CHROMA_PROJ, dst=buf["nc_half_3ch"])
                nc_full = cv2.resize(
                    nc_3, (w, h), dst=buf["nc_full"], interpolation=cv2.INTER_LINEAR
                )
                ny3 = cv2.cvtColor(ny, cv2.COLOR_GRAY2RGB, dst=buf["ny3"])
                cv2.add(nc_full, ny3, dst=nc_full)
                cv2.add(xf, nc_full, dst=xf)
            else:
                ny3 = cv2.cvtColor(ny, cv2.COLOR_GRAY2RGB, dst=buf["ny3"])
                cv2.add(xf, ny3, dst=xf)

        # Clamp negative values to 0; convertScaleAbs rounds and saturates >255 to 255 in SIMD
        cv2.threshold(xf, 0.0, 0.0, cv2.THRESH_TOZERO, dst=xf)
        x = cv2.convertScaleAbs(xf)
    elif x is rgb_uint8:
        x = x.copy()

    # Stage 4: Optional subtle black-floor & highlight shoulder rolloff (default OFF)
    if enable_tone:
        tone_lut = _get_tone_lut(
            float(p.get("tone_black_floor", 9.0)),
            float(p.get("tone_shoulder_start", 228.0)),
            float(p.get("tone_shoulder_max", 246.0)),
        )
        x = cv2.LUT(x, tone_lut)

    return x


def apply_real_c391_isp_3cam(
    rgb_by_cam: dict[str, np.ndarray],
    *,
    profile: dict[str, Any] | str | Path | None = None,
    seed: int | None = None,
    enable_psf: bool = True,
    enable_noise: bool = True,
    enable_vignette: bool = True,
    enable_tone: bool = False,
) -> dict[str, np.ndarray]:
    """Apply `apply_real_c391_isp` to a 3-camera dict (`cam0`, `cam1`, `cam2`)."""
    out: dict[str, np.ndarray] = {}
    for ci, cname in enumerate(CAMS):
        if cname not in rgb_by_cam:
            continue
        c_seed = None if seed is None else int(seed) * 3 + ci
        out[cname] = apply_real_c391_isp(
            rgb_by_cam[cname],
            cname,
            profile=profile,
            seed=c_seed,
            enable_psf=enable_psf,
            enable_noise=enable_noise,
            enable_vignette=enable_vignette,
            enable_tone=enable_tone,
        )
    return out


def _detect_prefix(files: set[str], prefix: str | None) -> str:
    def _has(pfx: str) -> bool:
        return all((c if pfx == "" else f"{pfx}_{c}") in files for c in CAMS)

    if prefix is not None:
        if not _has(prefix):
            raise KeyError(f"Prefix '{prefix}' not found in NPZ keys: {sorted(files)}")
        return prefix
    if _has(""):
        return ""
    c0_keys = [k[:-5] for k in files if k.endswith("_cam0") and _has(k[:-5])]
    if len(c0_keys) == 1:
        return c0_keys[0]
    raise ValueError(
        f"Ambiguous prefixes in NPZ: {sorted(c0_keys)}. Pass --prefix explicitly."
    )


def process_keyframes_npz(
    in_npz: str | Path,
    out_npz: str | Path,
    *,
    profile: dict[str, Any] | str | Path | None = None,
    prefix: str | None = None,
    out_prefix: str | None = None,
    seed: int = 1234,
    enable_psf: bool = True,
    enable_noise: bool = True,
    enable_vignette: bool = True,
    enable_tone: bool = False,
) -> dict[str, Any]:
    """Apply C391 ISP to all `(cam0, cam1, cam2)` frames in a keyframes NPZ and save to `out_npz`."""
    t0 = time.perf_counter()
    prof = load_isp_profile(profile)
    frames_per_camera = 0
    with np.load(in_npz, allow_pickle=False) as z:
        files = set(z.files)
        in_pfx = _detect_prefix(files, prefix)
        out_pfx = "" if out_prefix is None else out_prefix

        payload: dict[str, Any] = {}
        for meta_k in ("eval_times", "eval_times_s", "times"):
            if meta_k in files:
                payload[meta_k] = z[meta_k]

        n_frames = 0
        for ci, cname in enumerate(CAMS):
            in_key = cname if in_pfx == "" else f"{in_pfx}_{cname}"
            out_key = cname if out_pfx == "" else f"{out_pfx}_{cname}"
            seq = z[in_key]
            if seq.ndim != 4 or seq.shape[-1] != 3 or seq.dtype != np.uint8:
                raise ValueError(
                    f"{in_key} must contain a sequence of uint8 RGB frames"
                )
            if ci and len(seq) != frames_per_camera:
                raise ValueError(
                    "The three camera streams must have the same frame count"
                )
            frames_per_camera = len(seq)
            out_seq = np.empty_like(seq)
            for fi in range(seq.shape[0]):
                f_seed = None if seed is None else (int(seed) + ci * 10007 + fi * 97)
                out_seq[fi] = apply_real_c391_isp(
                    seq[fi],
                    cname,
                    profile=prof,
                    seed=f_seed,
                    enable_psf=enable_psf,
                    enable_noise=enable_noise,
                    enable_vignette=enable_vignette,
                    enable_tone=enable_tone,
                )
                n_frames += 1
            payload[out_key] = out_seq

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "in_npz": str(in_npz),
        "out_npz": str(out_path),
        "in_prefix": in_pfx,
        "out_prefix": out_pfx,
        "n_frames": n_frames,
        "total_elapsed_ms": round(elapsed_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply Real C391 / Orbbec optical ISP filter to a keyframes NPZ."
    )
    parser.add_argument(
        "--in-npz", type=str, default=None, help="Input keyframes NPZ path."
    )
    parser.add_argument(
        "--out-npz", type=str, default=None, help="Output filtered keyframes NPZ path."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=str(DEFAULT_PROFILE_PATH),
        help="ISP profile JSON path.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="Input NPZ key prefix (e.g. 'ovrtx_v2' or '' for bare cam0/cam1/cam2).",
    )
    parser.add_argument(
        "--out-prefix",
        type=str,
        default="",
        help="Output NPZ key prefix (default: '' -> bare cam0/cam1/cam2).",
    )
    parser.add_argument(
        "--seed", type=int, default=1234, help="Base deterministic RNG seed."
    )
    parser.add_argument(
        "--no-psf", action="store_true", help="Disable optical PSF softness."
    )
    parser.add_argument(
        "--no-noise", action="store_true", help="Disable CMOS shot+read sensor noise."
    )
    parser.add_argument(
        "--no-vignette", action="store_true", help="Disable radial lens vignetting."
    )
    parser.add_argument(
        "--enable-tone",
        action="store_true",
        help="Enable subtle black-floor + highlight shoulder LUT.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run per-frame latency benchmark and exit.",
    )
    args = parser.parse_args()

    if args.benchmark:
        prof = load_isp_profile(args.profile)
        for cname, (h, w) in (
            ("cam0", (400, 640)),
            ("cam1", (480, 640)),
            ("cam2", (480, 640)),
        ):
            dummy = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
            for _ in range(10):
                apply_real_c391_isp(
                    dummy, cname, profile=prof, seed=42, enable_tone=args.enable_tone
                )
            n_iter = 200
            t0 = time.perf_counter()
            for i in range(n_iter):
                apply_real_c391_isp(
                    dummy,
                    cname,
                    profile=prof,
                    seed=42 + i,
                    enable_psf=not args.no_psf,
                    enable_noise=not args.no_noise,
                    enable_vignette=not args.no_vignette,
                    enable_tone=args.enable_tone,
                )
            ms = (time.perf_counter() - t0) * 1000.0 / n_iter
            print(f"[bench] {cname} ({w}x{h}): {ms:.3f} ms/frame")
        return

    if not args.in_npz or not args.out_npz:
        parser.error("--in-npz and --out-npz are required unless --benchmark is set.")

    info = process_keyframes_npz(
        args.in_npz,
        args.out_npz,
        profile=args.profile,
        prefix=args.prefix,
        out_prefix=args.out_prefix,
        seed=args.seed,
        enable_psf=not args.no_psf,
        enable_noise=not args.no_noise,
        enable_vignette=not args.no_vignette,
        enable_tone=args.enable_tone,
    )
    print(
        f"[isp] Processed {info['n_frames']} frames ({info['in_prefix'] or 'bare'} -> {info['out_prefix'] or 'bare'}) "
        f"in {info['total_elapsed_ms']:.1f} ms -> {info['out_npz']}"
    )


if __name__ == "__main__":
    main()
