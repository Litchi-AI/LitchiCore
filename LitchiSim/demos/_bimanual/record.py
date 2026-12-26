"""Blender entry point. The working directory is a fresh simulation recording."""

import sys
from importlib import import_module
from pathlib import Path

import bpy
import numpy as np


def main():
    package, trial, frame, width, samples, view = sys.argv[sys.argv.index("--") + 1 :]
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from demos._bimanual import visual

    visual.wide_view = view == "wide"
    visual.detail_view = view == "detail"
    visual.init(int(width), int(width) * 4 // 5, int(samples))
    # Load materials only after the Cycles scene has been initialized.
    art = import_module(package + ".art")
    with np.load(trial + ".npz") as recorded:
        data = dict(recorded)
    art.setup(data)
    static = set(bpy.data.objects)
    path = Path.cwd() / "frames"
    path.mkdir()
    for i in range(len(data["t"])) if frame == "all" else [int(frame)]:
        art.draw(data, i, float(data["t"][i]))
        visual.sc.render.filepath = str(path / f"{i:04d}.png")
        bpy.ops.render.render(write_still=True)
        visual.clean(static)


if __name__ == "__main__":
    main()
