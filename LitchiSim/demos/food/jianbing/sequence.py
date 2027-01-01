"""Edit only the playback cadence. Each shot reads the same plate history."""

from pathlib import Path

import numpy as np
from pxr import UsdGeom
from scipy.interpolate import PchipInterpolator

from litchisim.render.ovrtx.stage import render_usd
from demos.household.watercolor.lighting import render_study as render_study
from demos.industrial.insole_trimming.replay import Replay

from .herbs import ingredients
from .kitchen import BRUSHED, COUNTER, counter, kitchen, spreader
from .ladle_view import liquids, tools
from .station import M, setup
from .visual import layer, light as light
from .stall import lighting
from .surfaces import hardware


def camera(sc, t, stage):
    if stage == "detail":
        keys = [
            [2.6, -43, 112, 141, -77, 0, 92],
            [3.12, -45, 95, 127, -62, 1, 86],
            [3.79, -26, 87, 121, -4, 6, 79],
            [4.28, 6, 87, 129, 34, 9, 76],
            [4.74, 25, 108, 155, 38, 10, 72],
        ]
    elif stage == "green":
        keys = [
            [0, 34, 508, 579, -137, 0, 134],
            [1.5, 118, 312, 395, -127, 0, 143],
            [2.6, 139, 151, 238, -78, 0, 119],
            [3.3, 130, 135, 216, -41, 0, 110],
            [4.5, 125, 153, 225, 25, 9, 106],
            [5.3, 88, 138, 206, 27, 8, 91],
            [6.2, 43, 117, 232, 3, 5, 72],
            [7.4, 40, 214, 467, 0, 0, 70],
        ]
    else:
        keys = [
            [0, 122, -504, 553, -65, 0, 125],
            [1.36, 94, -454, 480, -120, -4, 115],
            [2.28, 100, -445, 456, -127, -5, 138],
            [3.90, 254, -278, 281, -31, 4, 123],
            [5.17, 294, -183, 230, -18, 8, 119],
            [5.66, 255, -228, 269, -14, 6, 116],
            [6.55, 163, -417, 412, -5, 0, 113],
            [8.0, 113, -374, 319, 0, 0, 99],
            [10.55, 60, -368, 366, -8, 0, 83],
            [13.42, -5, -264, 465, 0, 3, 76],
            [15.25, -40, -196, 523, 0, 0, 74],
            [19, -50, -172, 526, 0, 0, 74],
        ]
    keys = np.array(keys)
    a = PchipInterpolator(keys[:, 0], keys[:, 1:])(t) * M
    sc.camera(a[:, :3], a[:, 3:], 35, aspect=16 / 9)
    if stage != "detail":
        # USD lens dimensions are tenths of a scene unit. Use a 24 mm sensor.
        lens = UsdGeom.Camera.Get(sc.s, "/World/ReleaseCamera")
        for attr in (lens.GetVerticalApertureAttr(), lens.GetHorizontalApertureAttr(),
                     lens.GetFocalLengthAttr()):
            attr.Set(attr.Get() * 0.01)
        lens.CreateFStopAttr(9.0 if stage == "green" else 8.0)
        focus = lens.CreateFocusDistanceAttr()
        for i, distance in enumerate(np.linalg.norm(a[:, :3] - a[:, 3:], axis=1)):
            focus.Set(float(distance), i)
    sc.camera([0.32, -1.56, 1.16], [0, 0, 0.25], 34, aspect=16 / 9, name="Wide")


def program(shot, d):
    if shot == "green":
        return np.arange(0, len(d["poses"]), int(d["sample_rate"]) // 25)
    # Full cadence for liquid flight. Use alternate frames on long strokes.
    actual = np.r_[
        np.arange(0, 157, 1 if shot == "base" else 2), np.arange(157, 380, 2)
    ]
    if shot == "egg":
        actual = np.r_[np.arange(40, 85, 2), np.arange(85, 140), np.arange(140, 380, 2)]
    return np.r_[actual, 380 + np.arange(0, len(d["hold"]), 2)]


def build(root, shot, folder=None, times=None, file=None, detail=False):
    root = Path(root)
    folder = Path(folder) if folder is not None else root / shot
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (shot + ".usdc")
    d = np.load(root / ((file or shot) + ".npz"))
    if shot == "green" and "sample_rate" not in d:
        raise ValueError("This take needs a 100 Hz sprinkle recording")
    rate = int(d["sample_rate"]) if shot == "green" else 25
    if detail:
        if shot != "green":
            raise ValueError("The detail camera covers the sprinkle only")
        if times is None:
            times = np.arange(276, 470) / rate
    ids = (
        program(shot, d)
        if times is None
        else np.round(np.array(times) * rate).astype(int)
    )
    u = np.minimum(len(d["poses"]) - 1, ids)
    poses = d["poses"][u]
    if shot != "base":
        base = dict(np.load(root / "base_end.npz"))
    m, r = setup(shot, int(d["hz"]))
    sc = Replay(path, m, poses, 25, worktop=COUNTER)
    sc.robots()
    counter(sc)
    kitchen(sc, True)
    spreader(sc)
    tools(sc, r, shot)
    if shot != "base":
        layer(sc, base["h"][None], base["T"][None], setting=base["g"][None], scale=1.45)
    if shot == "green":
        ingredients(sc, d["xyz"][u])
        fields = d["film"][u]
        layer(
            sc,
            fields[:, 0],
            fields[:, 1],
            bed=base["h"],
            setting=fields[:, 2],
            is_egg=True,
            scale=1.45,
        )
    else:
        idx = u * int(d["rate"]) // 25
        liquids(
            sc, r, poses, d["history"][idx], d["jet"][u], int(d["rate"]), shot == "egg"
        )
        fields = [d[k][u] for k in ("h", "T", "g")]
        hot = ids >= 380
        for i, data in enumerate(fields):
            data[hot] = d["hold"][ids[hot] - 380, i]
        layer(
            sc,
            *fields[:2],
            setting=fields[2],
            bed=base["h"] if shot == "egg" else None,
            is_egg=shot == "egg",
            scale=1.45,
        )
    camera(sc, ids / rate, "detail" if detail else shot)
    sc.flush()
    hardware(sc, BRUSHED)
    sc.save()
    lighting(folder)
    return path, len(ids)


def shoot(
    root,
    shot,
    python,
    folder=None,
    times=None,
    file=None,
    size=(1152, 648),
    samples=13,
    view="ReleaseCamera",
    detail=False,
):
    path, n = build(root, shot, folder, times, file, detail)
    # OVRTX 0.4 can reset multi-pass accumulation on the first small spoon
    # movements. Warm up on those two source frames with the same USD clock.
    split = shot == "green" and times is None and not detail and samples > 32
    return _render(path, n, python, size, samples, view, split)


def _render(path, n, python, size, samples, view, split, write_png=False):
    screen = path.parent / "screen"
    bounds = [0, 11, 17, n] if split and n > 17 else [0, n]
    clips = []
    for start, stop in zip(bounds, bounds[1:]):
        output = screen if len(bounds) == 2 else screen / f"part{start:03d}"
        clips.append(render_usd(
            path, output, start=start, end=stop - 1, fps=25,
            camera_name=view, resolution=size, samples=samples, python=python,
            environment=path.with_name("desk.usda"), studio_lights=False,
            denoise=True, path_tracing_caches=False, texture_streaming=False,
            write_png=write_png,
        ))
    return clips[0] if len(clips) == 1 else concatenate(clips, screen / "demo.mp4")


def concatenate(clips, out):
    import subprocess

    import imageio_ffmpeg

    listing = out.with_suffix(".txt")
    listing.write_text(
        "".join(
            "file '" + Path(p).resolve().as_posix().replace("'", "'\\''") + "'\n"
            for p in clips
        ),
        encoding="utf8",
    )
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-n",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(out),
        ],
        check=True,
    )
    return out


def movie(folder, view, python):
    clips = [
        shoot(
            folder, shot, python, size=(1920, 1080), samples=48,
            view="Wide" if view == "wide" else "ReleaseCamera",
        )
        for shot in ("base", "egg", "green")
        if (folder / (shot + ".npz")).exists()
    ]
    return concatenate(clips, folder / "demo.mp4")
