"""Solve the shovel-snow task and render it with OVRTX.

    litchisim demo render shovel-snow --out outputs/shovel_snow/run_001 --width 1920 --height 1080
    python -m demos.household.shovel_snow.render_ovrtx --render-only outputs/shovel_snow/run_001 --out <dir>

``record.py`` records the solved states; this file draws them, without interpolating. ``--capture-only`` stops after the
record and ``--render-only`` draws an existing one. ``--start``/``--end`` select an inclusive frame range; ranges
rendered into the same ``--out`` are joined once every frame is there.
"""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
import warp as wp
import yaml

from litchisim.render.finish import encode_frames, encoded, exposure, save_map
from litchisim.render.ovrtx.film import film_camera, new_stage, set_points, vec3, write_mesh
from litchisim.render.ovrtx.native_capture import main as capture_main
from litchisim.render.ovrtx.stage import environment_options, render_usd
from litchisim.render.ovrtx.usd import set_mdl_surface

from .blade_snow import blade_snow
from .contact import ToolSurface
from .record import Particles, Shutter, SnowCapture, site_to_world
from .scene import build
from .shovel import ShovelSpec
from .snow_surface import SnowSurface, crumb_shapes
from .snowpack import rest_depth

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/shovel_snow.yaml"
LOOKS = ROOT / "data/runtime/shovel_snow/set/looks.mdl"
CHUNK = 8                 # frames per renderer process, so the meshes of a long range never sit on disk together


def solve(cfg: dict, argv) -> None:
    """Run the task and record every moment of every exposure."""
    shutter = Shutter(cfg)

    def build_recorded(solved_cfg):
        setup = build(solved_cfg, observers=(shutter,), require_success=False)
        shutter.snapshot = setup.snapshot
        return setup
    capture_main(build_recorded, DEFAULT_CONFIG, argv=argv, capture_type=partial(SnowCapture, cfg=cfg, shutter=shutter))


def set_material_point(mesh, points, frame=None) -> None:
    """Where the snow of each vertex lay at frame 0: its material's grain is evaluated there and travels with it."""
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("rest", Sdf.ValueTypeNames.Float3Array, UsdGeom.Tokens.vertex).Set(
        vec3(points), Usd.TimeCode.Default() if frame is None else frame)


def write_snow(path: Path, cfg: dict, snow: Particles, records, fps: float) -> None:
    """The snow of ``records``, one time code each: the surface of the coherent snow, and every loose particle as crumbs."""
    spec = ShovelSpec(**cfg["shovel"])
    tool, rest = ToolSurface(spec), snow[0]
    lo, hi = snow.lo - 0.03, snow.hi + 0.03
    lo[2] = -0.004
    surface = SnowSurface(rest, lo, hi, spacing=snow.spacing, depth=partial(rest_depth, cfg),
                          **cfg["render"]["look"]["snow_surface"])
    stage = new_stage(path, fps=fps)
    mesh, looseness = None, []
    for k, r in enumerate(records):
        v, f, n, material_point, rough = surface(snow[r], tool, snow.shovel(r))
        depth = -tool.distances(wp.array(np.concatenate((v, v[f].mean(1))), dtype=wp.vec3), snow.shovel(r)).min()
        if depth > spec.thickness:      # the plastic hides less than that
            raise ValueError(f"record {r}: reconstructed surface penetrates shovel by {depth:.6f} m")
        mesh = mesh or write_mesh(stage, "/World/Snow", v, f, n)
        set_points(mesh, v, n, k)
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)), k)
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(f.ravel()), k)
        set_material_point(mesh, material_point, k)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("rough", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex).Set(
            Vt.FloatArray.FromNumpy(rough), k)
        looseness.append(surface.looseness(snow[r]))

    # Loose snow is thinner than the density that makes a surface. Each particle keeps its own shape throughout.
    ids = np.flatnonzero(np.max(looseness, axis=0) > 0.0)
    if len(ids):
        shape, faces, normals = crumb_shapes(rest, ids, snow.spacing)
        grain = (rest[ids][:, None] + shape).reshape(-1, 3)
        crumbs = write_mesh(stage, "/World/LooseSnow", grain, faces, normals)
        set_material_point(crumbs, grain)
        for k, (r, loose) in enumerate(zip(records, looseness)):
            set_points(crumbs, (snow[r][ids][:, None] + loose[ids][:, None, None] * shape).reshape(-1, 3), frame=k)
    stage.GetRootLayer().Save()


def define_materials(stage, look: dict) -> dict:
    """The snow, shovel and robot materials of ``render.look.materials``, from ``looks.mdl``."""
    materials = {}
    for name, item in look.items():
        materials[name] = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
        set_mdl_surface(materials[name], f"/World/Looks/{name}/Surface", str(LOOKS), item["mdl"], item["params"])
    return materials


def part_material(part: str) -> str:
    """The material that a recorded part of the shovel or the robot wears."""
    if part.startswith("shovel_"):
        return part.removeprefix("shovel_")
    if "elastomer" in part:
        return "fingertip"
    return "hand" if "sharpa" in part else "arm"


def write_shot(path: Path, cfg: dict, capture: Path, snow_layer: Path, records, frames, fps: float) -> None:
    """The recorded objects and the snow of ``records``, one time code each, with materials and one camera that
    follows ``render.shots`` (``frames``: the frame of each record)."""
    episode = capture / "bundle/episode.usdc"
    stage = new_stage(path, frames=len(records), fps=fps)
    stage.GetRootLayer().subLayerPaths = [str(snow_layer), str(episode)]
    materials = define_materials(stage, cfg["render"]["look"]["materials"])

    def bind(prim, name):
        UsdShade.MaterialBindingAPI.Apply(stage.OverridePrim(prim)).Bind(materials[name], UsdShade.Tokens.strongerThanDescendants)

    recorded = Usd.Stage.Open(str(episode))
    for item in json.loads((capture / "bundle/manifest.json").read_text())["objects"]:
        prim = f"/World/envs/env_0/{item['prim_name']}"
        bind(f"{prim}/Geometry", part_material(item["name"]))
        source = UsdGeom.Xformable(recorded.GetPrimAtPath(prim))
        op = UsdGeom.Xformable(stage.OverridePrim(prim)).MakeMatrixXform()
        for k, r in enumerate(records):
            op.Set(source.GetLocalTransformation(Usd.TimeCode(r)), k)
        if item["name"] == "shovel_blade":
            v, f, n = blade_snow(ShovelSpec(**cfg["shovel"]))
            set_material_point(write_mesh(stage, f"{prim}/FrozenSnow", v, f, n, material=materials["snow"]), v + 1.0)
    bind("/World/Snow", "snow")
    bind("/World/LooseSnow", "snow")

    shots = [next(s for s in cfg["render"]["shots"] if s["frames"][0] <= k <= s["frames"][1]) for k in frames]
    eyes, targets, focus = ([site_to_world(cfg, shot[name]) for shot in shots] for name in ("position", "target", "focus"))
    camera = film_camera(stage, "/World/shot_camera", eyes, targets, focus,
                         [shot["focal_mm"] for shot in shots], [shot["f_stop"] for shot in shots])
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 300.0))           # trees and houses stand behind the yard
    stage.GetRootLayer().Save()


def grade(light: np.ndarray, look: dict, frame: int) -> np.ndarray:
    """Display values, 0..1, of one exposure (linear light): gain, contrast, vignette and sensor grain."""
    x = encoded(light) * look["gain"]
    x += 2.0 * look["contrast"] * (x - 0.5) * x * (1.0 - x)
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x *= (1.0 - look["vignette"] * ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) * 4.0 / (w * w + h * h))[..., None]
    noise = np.random.default_rng(1000 + frame).normal(size=(h, w, 1)).astype(np.float32)
    noise = (noise + np.roll(noise, 1, 0) + np.roll(noise, 1, 1)) / 1.73
    luma = x.mean(-1, keepdims=True)
    return x + look["grain"] * noise * np.sqrt(np.clip(luma, 0.02, 1.0)) * (1.15 - luma)


def render(capture: Path, out: Path, cfg: dict, *, width: int, height: int, samples: int, start: int, end: int | None) -> None:
    """Render frames of a solved capture into ``out/frames`` and join them when the episode is complete."""
    snow = Particles(capture)
    fps, moments, last = float(cfg["render"]["fps"]), snow.moments, snow.frames - 1
    end = last if end is None else end
    if not 0 <= start <= end <= last:
        raise ValueError("frame range must lie within the recorded episode")
    files = [out / f"frames/{k:06d}.png" for k in range(last + 1)]
    files[0].parent.mkdir(parents=True, exist_ok=True)
    for first in range(start, end + 1, CHUNK):
        frames = range(first, min(first + CHUNK, end + 1))
        records = [snow.index(k, moment) for k in frames for moment in range(moments)]
        with tempfile.TemporaryDirectory(dir=out, prefix="work_") as work:
            work = Path(work)
            write_snow(work / "snow.usdc", cfg, snow, records, fps * moments)
            write_shot(work / "shot.usda", cfg, capture, work / "snow.usdc", records, np.repeat(frames, moments), fps * moments)
            render_usd(work / "shot.usda", work / "render", start=0, end=len(records) - 1, fps=fps * moments,
                       resolution=(width, height), samples=max(1, samples // moments), denoise=True, write_png=True,
                       max_bounces=8, path_tracing_caches=False, camera_name="shot_camera", **environment_options(cfg))
            images = sorted((work / "render/rgb").glob("*.png"))
            for i, k in enumerate(frames):
                light = exposure(images[i * moments:(i + 1) * moments])
                save_map(files[k], grade(light, cfg["render"]["grade"], k))
        print(f"frames {frames[0]}-{frames[-1]} done", flush=True)
    if all(file.exists() for file in files):
        print(encode_frames((np.asarray(Image.open(file)) for file in files), out / "shovel-snow.mp4", fps), flush=True)


def run(argv) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--render-only", type=Path, help="existing capture directory")
    ap.add_argument("--capture-only", action="store_true", help="solve and record, without rendering")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--duration", type=float, help="simulated seconds, for a shorter run")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--samples", type=int, default=32, help="paths per pixel, shared by the moments of a frame")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    out = args.out.expanduser().resolve()
    capture = args.render_only.expanduser().resolve() if args.render_only else out
    if not args.render_only:
        duration = [] if args.duration is None else ["--duration", str(args.duration)]
        solve(cfg, ["--config", str(args.config), "--out", str(out), "--capture-only", *duration])
    if not args.capture_only:
        render(capture, out, cfg, width=args.width, height=args.height, samples=args.samples, start=args.start, end=args.end)


if __name__ == "__main__":
    run(sys.argv[1:])
