"""Edit only the playback cadence. Each shot reads the same plate history."""

from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from demos.household.watercolor.lighting import render_study
from demos.industrial.insole_trimming.replay import Replay

from .herbs import ingredients
from .kitchen import COUNTER, counter, kitchen, spreader
from .ladle_view import liquids, tools
from .station import M, setup
from .visual import layer, light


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
            [0, 182, 438, 646, -126, 0, 122],
            [1.91, 69, 265, 359, -83, 0, 130],
            [2.87, 17, 182, 213, -64, 0, 109],
            [3.62, -14, 161, 190, -17, 4, 105],
            [4.39, -17, 169, 202, 35, 9, 107],
            [5.15, 14, 135, 188, 32, 10, 79],
            [5.94, -34, 99, 149, 0, 8, 71],
            [6.52, -57, 94, 166, -10, 6, 72],
            [7.4, -64, 135, 365, -6, 6, 71],
        ]
    else:
        keys = [
            [0, 153, -629, 681, -119, 0, 123],
            [1.14, 46, -390, 543, -258, -8, 122],
            [2.34, 97, -475, 532, -223, -2, 142],
            [3.81, 239, -345, 346, -15, 0, 139],
            [5.0, 319, -232, 258, 0, 0, 129],
            [6.53, 158, -446, 413, 1, 0, 101],
            [8.0, 79, -298, 223, 5, -2, 83],
            [9.9, 46, -344, 307, -7, -8, 78],
            [11.8, 42, -295, 382, 6, 10, 83],
            [13.18, 10, -252, 463, 0, 6, 85],
            [15.2, -61, -150, 571, 4, 0, 82],
            [34.0, -61, -150, 571, 4, 0, 82],
        ]
    keys = np.array(keys)
    a = PchipInterpolator(keys[:, 0], keys[:, 1:])(t) * M
    sc.camera(a[:, :3], a[:, 3:], 35, aspect=16 / 9)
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
    sc.save()
    light(folder)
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
    return render_study(
        path, path.parent / "screen", n, python, view, size=size, samples=samples
    )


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
        shoot(folder, shot, python, view="Wide" if view == "wide" else "ReleaseCamera")
        for shot in ("base", "egg", "green")
        if (folder / (shot + ".npz")).exists()
    ]
    return concatenate(clips, folder / "demo.mp4")
