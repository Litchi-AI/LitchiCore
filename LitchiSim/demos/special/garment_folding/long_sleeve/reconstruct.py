"""Estimate surface maps for the E222 packing station from a local 960 x 720 take."""

import argparse
from pathlib import Path

import numpy as np

# Each boundary is in the undistorted reference at frame 24. The silhouettes
# define different meshes. Coordinates outside the frame extend the cut edges.
OUTLINES = {
    "sample": [
        (686, 251),
        (755, 231),
        (820, 216),
        (857, 293),
        (890, 371),
        (817, 394),
        (731, 415),
        (706, 332),
    ],
    "shirts": [
        (133, 565),
        (205, 290),
        (320, 279),
        (443, 261),
        (482, 248),
        (540, 248),
        (570, 240),
        (592, 253),
        (611, 283),
        (618, 319),
        (616, 370),
        (625, 403),
        (602, 486),
        (493, 530),
        (381, 558),
        (338, 563),
        (232, 576),
    ],
    "arms": [
        (393, 553),
        (454, 537),
        (483, 509),
        (544, 509),
        (601, 475),
        (611, 483),
        (649, 477),
        (669, 478),
        (676, 501),
        (690, 507),
        (694, 529),
        (675, 556),
        (707, 572),
        (715, 593),
        (752, 614),
        (771, 656),
        (756, 675),
        (768, 702),
        (751, 754),
        (715, 744),
        (659, 701),
        (618, 665),
        (650, 759),
        (400, 753),
        (427, 657),
        (453, 589),
        (447, 564),
    ],
    "stock": [
        (-65, -70),
        (200, -70),
        (245, 16),
        (257, 81),
        (282, 132),
        (282, 180),
        (248, 202),
        (231, 225),
        (151, 250),
        (141, 280),
        (28, 280),
        (-67, 292),
    ],
    "sacks": [
        (-97, 414),
        (12, 312),
        (137, 325),
        (151, 332),
        (164, 344),
        (158, 356),
        (88, 454),
        (17, 559),
        (6, 565),
        (-105, 542),
    ],
    "carton": [(92, 566), (347, 558), (301, 758), (16, 760)],
    "reel": [(-77, 611), (0, 646), (51, 662), (17, 753), (-75, 754)],
    "flap": [(347, 558), (362, 578), (354, 613), (392, 648), (379, 760), (301, 758)],
}


PLANES = {"stone": (-580, -300, 1540, 830), "mint": (-380, 214, 1270, 930)}


def framing(indices):
    table = np.loadtxt(
        Path(__file__).with_name("framing.csv"), skiprows=1, delimiter=","
    )
    return np.stack(
        [np.interp(indices, table[:, 0], col) for col in table.T[1:]], axis=-1
    )


def capture(source, folder):
    """Sample fixed items after the handled layer leaves and before the receiving area fills."""
    import cv2
    from scipy.ndimage import distance_transform_edt

    video = cv2.VideoCapture(str(source))
    try:
        if not video.isOpened():
            raise OSError(f"Cannot open {source}")
        if (
            video.get(cv2.CAP_PROP_FRAME_WIDTH),
            video.get(cv2.CAP_PROP_FRAME_HEIGHT),
            video.get(cv2.CAP_PROP_FRAME_COUNT),
            video.get(cv2.CAP_PROP_FPS),
        ) != (960, 720, 739, 25):
            raise ValueError("Expected the full 739-frame E222 clip at 960 x 720")
        take = {}
        for k in (24, 480, 501):
            video.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, take[k] = video.read()
            if not ok:
                raise ValueError(f"Cannot decode E222 frame {k}")
    finally:
        video.release()
    folder.mkdir(exist_ok=False, parents=True)
    for label, poly in OUTLINES.items():
        lo = np.min(poly, axis=0)
        hi = np.max(poly, axis=0)
        u, v = np.meshgrid(
            *(np.linspace(l, h, 2 * (h - l), dtype="f") for l, h in zip(lo, hi))
        )
        # Only the lower inventory remains exposed throughout the transfer.
        # Use the earlier view at the hem where the later camera crops the edge.
        if label == "shirts":
            z, x, y = framing([501])[0]
            a, b, c = framing([480])[0]
            bottom = v > 527
            mx = np.where(bottom, a * u + b, z * u + x)
            my = np.where(bottom, a * v + c, z * v + y)
            primary = take[501]
        else:
            mx, my, primary = u, v, take[24]

        def sample(image, mx=mx, my=my):
            return cv2.remap(
                image,
                mx.astype("f"),
                my.astype("f"),
                cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT_101,
            )

        texture = sample(primary)
        if label == "shirts":
            texture[bottom] = sample(take[480])[bottom]
        # Remove pixels outside the object before saving any surface. Pad
        # seams with a nearest interior texel for the texture mip levels.
        mask = cv2.fillPoly(
            np.zeros_like(u, dtype="uint8"), [np.int32((np.array(poly) - lo) * 2)], 1
        )
        mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
        near = distance_transform_edt(
            1 - mask, return_distances=False, return_indices=True
        )
        texture = texture[near[0], near[1]]
        if not cv2.imwrite(str(folder / (label + ".png")), texture):
            raise OSError(label)
    # A clean grain sample fills each plane. Reapply the two larger wear marks
    # once in surface coordinates to avoid repeating distinctive scuffs.
    for label, rect, mark in [
        ("stone", (683, 6, 948, 80), (728, 56, 956, 197)),
        ("mint", (805, 430, 949, 546), (774, 500, 943, 681)),
    ]:
        x0, y0, x1, y1 = rect
        # Work in signed levels so dark threads survive the change in illumination.
        patch = take[24][y0:y1, x0:x1].astype("f")
        grain = patch - cv2.GaussianBlur(patch, (0, 0), 9)
        grain = np.concatenate([grain, grain[:, ::-1]], axis=1)
        grain = np.concatenate([grain, grain[::-1]], axis=0)
        left, top, right, bottom = PLANES[label]
        h, w = bottom - top, right - left
        tile = np.tile(grain, (1 + h // grain.shape[0], 1 + w // grain.shape[1], 1))[
            :h, :w
        ]
        tile += patch.mean(axis=(0, 1))
        if label == "mint":
            # Fit the measured soft falloff on the laminate beside the stationary
            # envelopes. Keep the white plastic and its folded lip on the mesh.
            boundary = np.int32(OUTLINES["sacks"]) - [left, top]
            cover = np.ones((h, w), "uint8")
            cv2.fillPoly(cover, [boundary.astype("int32")], 0)
            gap = cv2.distanceTransform(cover, cv2.DIST_L2, 5)
            side = np.clip((np.arange(top, bottom)[:, None] - 326) / 31, 0, 1)
            tile *= (1 - 0.34 * side * np.exp(-gap / 29))[..., None]
        a, b, c, d = mark
        yy, xx = np.mgrid[-1 : 1 : complex(d - b), -1 : 1 : complex(c - a)]
        weight = np.clip(3.5 * (1 - np.maximum(abs(xx), abs(yy))), 0, 1)[..., None]
        section = tile[b - top : d - top, a - left : c - left]
        section += weight * (take[24][b:d, a:c] - section)
        if not cv2.imwrite(
            str(folder / (label + ".png")), np.clip(tile, 0, 255).astype("uint8")
        ):
            raise OSError(label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    capture(args.clip, args.output)
