"""Blender's AgX view (look "AgX - High Contrast", OpenColorIO) as a 65^3 LUT over log2 RGB for post.py; run with
Blender's Python, which has PyOpenColorIO:

    PYTHONPATH= $BLENDER_PY demos/laboratory/_board_wipe/agx_lut.py --output agx_lut.npz

lut[i, j, k] is the display RGB of linear (2^x_i, 2^x_j, 2^x_k), x evenly over [lo, hi]. Prints its error against
OpenColorIO itself on random colours (8-bit levels).
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    import PyOpenColorIO as OCIO

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--n", type=int, default=65)
    ap.add_argument("--lo", type=float, default=-16.0)
    ap.add_argument("--hi", type=float, default=6.0)
    # Blender's own config: its Python is <version>/python/bin/pythonX.Y, the config <version>/datafiles/colormanagement.
    ap.add_argument("--ocio", default=str(Path(sys.executable).parents[2] / "datafiles" / "colormanagement" / "config.ocio"))
    ap.add_argument("--look", default="AgX - High Contrast")
    args = ap.parse_args()
    n, lo, hi = args.n, args.lo, args.hi
    cfg = OCIO.Config.CreateFromFile(args.ocio)
    dvt = OCIO.DisplayViewTransform()
    dvt.setSrc(cfg.getColorSpace(OCIO.ROLE_SCENE_LINEAR).getName())
    dvt.setDisplay("sRGB")
    dvt.setView("AgX")
    pipe = OCIO.LegacyViewingPipeline()
    pipe.setDisplayViewTransform(dvt)
    pipe.setLooksOverrideEnabled(True)
    pipe.setLooksOverride(args.look)
    proc = pipe.getProcessor(cfg).getDefaultCPUProcessor()
    v = (2.0 ** np.linspace(lo, hi, n)).astype(np.float32)
    img = np.ascontiguousarray(np.stack(np.meshgrid(v, v, v, indexing="ij"), -1).reshape(n * n, n, 3))
    proc.applyRGB(img)
    lut = np.clip(img.reshape(n, n, n, 3), 0, 1)

    x = np.random.default_rng(0).uniform(-12, 4, (20000, 3)).astype(np.float32)
    ref = np.ascontiguousarray((2.0 ** x).reshape(200, 100, 3).astype(np.float32))
    proc.applyRGB(ref)
    t = np.clip((x - lo) / (hi - lo), 0, 1) * (n - 1)
    i0 = np.minimum(t.astype(int), n - 2)
    fr = t - i0
    acc = np.zeros((len(x), 3))
    for corner in np.ndindex(2, 2, 2):
        w = np.prod([fr[:, a] if c else 1 - fr[:, a] for a, c in enumerate(corner)], axis=0)
        acc += w[:, None] * lut[i0[:, 0] + corner[0], i0[:, 1] + corner[1], i0[:, 2] + corner[2]]
    err = np.abs(acc - np.clip(ref.reshape(-1, 3), 0, 1)) * 255
    print(f"LUT {n}^3 over 2^[{lo}, {hi}]: error vs OCIO mean {err.mean():.3f}, p99 {np.percentile(err, 99):.3f} levels")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, lut=lut.astype(np.float32), n=n, lo=lo, hi=hi)


if __name__ == "__main__":
    main()
