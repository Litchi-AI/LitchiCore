"""Run the twelve Ego demonstrations and apply external USD appearance layers."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path


@dataclass(frozen=True)
class Scene:
    module: str
    view: str
    options: tuple[str, ...] = ()

    @property
    def name(self):
        return "demos." + self.module

    def record(self, folder: Path, *, ego=False):
        if folder.exists():
            raise FileExistsError(folder)
        options = self.options
        if ego and self.module == "food.dough_shaping":
            options += ("--roll-only",)
        subprocess.run(
            [
                sys.executable,
                "-m",
                self.name + ".run",
                "--record",
                str(folder),
                *options,
            ],
            check=True,
        )


SCENES = {
    "E222": Scene("special.garment_folding.long_sleeve", "hands"),
    "E617": Scene("industrial.tv_service.direct", "television"),
    "R002": Scene("household.bulb_installation", "detail"),
    "R005": Scene("food.ice_scooping", "detail"),
    "N0771": Scene("food.cake_piping", "detail"),
    "E482": Scene("food.lime_peeling", "hands"),
    "N0644": Scene("food.ingredient_rinsing", "detail"),
    "N0179": Scene("household.stamp_transfer", "hands"),
    "E486": Scene("food.dough_shaping", "detail", ("--hands",)),
    "E144": Scene("industrial.carton_knot", "service"),
    "N0546": Scene("food.meat_transfer", "hands"),
    "G006": Scene("household.sand_raking", "hands"),
}


def render(task: str, folder: Path, output: Path, *, python, device, width, samples):
    """Replay a complete recording with the demo's own optics and lighting."""
    import numpy as np

    visual = import_module(SCENES[task].name + ".visual")
    view = "hands" if task == "G006" else "ego"
    if task in ("E222", "E617", "R002", "R005", "N0771", "N0644"):
        recording = folder
    else:
        with np.load(folder / "states.npz") as archive:
            recording = dict(archive)
        if task == "E486" and not recording.get("roll_only", False):
            raise ValueError("Record E486 with --ego to select the rolling sequence")
    output.mkdir(parents=True, exist_ok=False)
    return visual.shoot(
        recording,
        output,
        python=python,
        view=view,
        width=width,
        height=width * 3 // 4,
        spp=samples,
        device=device,
    )


def export(task: str, folder: Path) -> Path:
    """Use the owning demo's exporter, preserving the full native timeline."""
    import numpy as np

    scene = SCENES[task]
    source = folder / (scene.view + ".usdc")
    if source.exists():
        raise FileExistsError(source)
    visual = import_module(scene.name + ".visual")
    if task in ("E222", "E617"):
        visual.export(folder)
        return source
    with np.load(folder / "states.npz") as archive:
        data = dict(archive)
    count = len(data["x" if task == "E486" else "q"])
    args = (list(range(count)), scene.view, 4 / 3)
    if task == "E144":
        visual.Workcell(source, count).export(data, *args)
    elif task in ("R002", "R005", "N0771", "N0644"):
        params = json.loads((folder / "episode.json").read_text(encoding="utf8"))[
            "parameters"
        ]
        if task == "R005":
            visual.export(
                source, data["q"], params, *args, data.get("thermal"), data.get("water")
            )
        else:
            visual.export(source, data, params, *args)
    else:
        visual.export(source, data, *args)
    return source


def compose(source: Path, layer: Path, output: Path):
    """Keep solver output and presentation separate, with the camera in the stronger layer."""
    from pxr import Usd, UsdGeom

    if output.exists():
        raise FileExistsError(output)
    for path in (source, layer):
        if not path.is_file():
            raise FileNotFoundError(path)
    native = Usd.Stage.Open(str(source))
    if not native.HasAuthoredTimeCodeRange():
        raise ValueError(f"Missing frame range in {source}")
    first, last = int(native.GetStartTimeCode()), int(native.GetEndTimeCode())
    if native.GetTimeCodesPerSecond() != 25 or first > last:
        raise ValueError("The comparison cameras require a 25 Hz source timeline")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateInMemory()
    root = stage.GetRootLayer()
    root.subLayerPaths = [path.as_posix() for path in (layer, source)]
    cam = UsdGeom.Camera.Get(stage, "/World/ReleaseCamera")
    if not cam or not stage.GetPrimAtPath("/World"):
        raise ValueError("Expected /World and /World/ReleaseCamera")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.SetStartTimeCode(first)
    stage.SetEndTimeCode(last)
    stage.SetTimeCodesPerSecond(25)
    stage.SetFramesPerSecond(25)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(native))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(native))
    # Relative links are portable when the source and looks travel with this layer.
    disk = Usd.Stage.CreateNew(str(output))
    disk.GetRootLayer().TransferContent(root)

    def asset_path(path):
        try:
            return Path(os.path.relpath(path, output.parent)).as_posix()
        except ValueError:  # Different Windows volumes
            return path.as_posix()

    disk.GetRootLayer().subLayerPaths = [asset_path(path) for path in (layer, source)]
    disk.GetRootLayer().Save()
    return first, last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List task IDs and the demos that own them")
    for action in ("record", "export", "compose", "render"):
        cmd = sub.add_parser(action)
        cmd.add_argument("task", choices=SCENES)
        if action == "compose":
            cmd.add_argument(
                "--source", type=Path, required=True, help="Native simulation USD"
            )
            cmd.add_argument(
                "--looks",
                type=Path,
                required=True,
                help="Root containing TASK/look.usda",
            )
            cmd.add_argument(
                "--output", type=Path, required=True, help="New USD entry layer"
            )
            cmd.add_argument(
                "--render", type=Path, help="Optional new OVRTX output directory"
            )
            cmd.add_argument("--ovrtx-python", type=Path)
        else:
            cmd.add_argument("folder", type=Path, help="Recording directory")
        if action == "record":
            cmd.add_argument(
                "--ego",
                action="store_true",
                help="Use the filmed variant (rolling only for E486)",
            )
        elif action == "render":
            cmd.add_argument(
                "--output",
                type=Path,
                required=True,
                help="New directory for the USD and film",
            )
            cmd.add_argument("--device", default="cuda:0")
            cmd.add_argument(
                "--ovrtx-python", type=Path, default=os.environ.get("OVRTX_PYTHON")
            )
            cmd.add_argument("--width", type=int, default=960)
            cmd.add_argument("--samples", type=int, default=24)
    opt = parser.parse_args()
    if opt.command == "list":
        for key, scene in SCENES.items():
            print(key, scene.name, scene.view, *scene.options)
    elif opt.command == "record":
        SCENES[opt.task].record(opt.folder.resolve(), ego=opt.ego)
    elif opt.command == "render":
        if opt.width < 8 or opt.width % 8 or opt.samples < 1:
            parser.error(
                "Use a positive multiple of 8 for --width and a positive --samples"
            )
        print(
            render(
                opt.task,
                opt.folder.resolve(),
                opt.output.resolve(),
                python=opt.ovrtx_python,
                device=opt.device,
                width=opt.width,
                samples=opt.samples,
            )
        )
    elif opt.command == "export":
        print(export(opt.task, opt.folder.resolve()))
    else:
        if opt.output.suffix not in (".usda", ".usdc", ".usd"):
            parser.error("Choose a USD file for --output")
        layer = (opt.looks / opt.task / "look.usda").resolve()
        source = opt.source.resolve()
        first, last = compose(source, layer, opt.output.resolve())
        print(opt.output, first, last)
        if opt.render:
            from litchisim.render.ovrtx.stage import render_usd

            print(
                render_usd(
                    source,
                    opt.render,
                    start=first,
                    end=last,
                    fps=25,
                    resolution=(1088, 816),
                    samples=28,
                    max_bounces=8,
                    denoise=True,
                    environment=layer,
                    studio_lights=False,
                    python=opt.ovrtx_python,
                )
            )


if __name__ == "__main__":
    main()
