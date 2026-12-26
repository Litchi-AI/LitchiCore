"""Render the courier-bag shot with OVRTX: the film of the README (default), or a clay check of a simulation.

    uv run --locked --group ovrtx --python 3.12 litchisim demo render courier-bag --out DIR [--record RUN_DIR]
    uv run --locked --group ovrtx --python 3.12 python -m demos.household.courier_bag.render_ovrtx --out DIR \
        [--record RUN_DIR] [--look real|clay] [--render-frames A:B]

``--look real`` (render_look.py, film_finish.py) cuts the camera takes of ``render.look`` into ``courier-bag.mp4`` and
``courier-bag-loop.mp4``, the same pictures from ``loop_start`` on; the pictures stay in ``frames/``.
``--look clay`` writes ``stage.usdc``, renders its two cameras and joins them in ``physics.mp4`` with the storyboard
beats underneath. ``record.npz`` holds the simulated film and T-shirt per shot frame and the tie breaks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
TASK_MEDIA = "physics.mp4"
REAL_MEDIA = "courier-bag.mp4"
LOOP_MEDIA = "courier-bag-loop.mp4"
TAKE = 60                       # pictures per OVRTX run
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


def beats(record: dict) -> tuple:
    """(start, end, caption) under the video, from the simulated tear: it says so when the tear did not finish."""
    n = len(record["film"]) / float(record["fps"])
    broke = record["broke_t"][record["broke_t"] >= 0.0] if "broke_t" in record else np.zeros(0)
    first = float(broke.min()) if len(broke) else n
    opening = (0.0, min(first, n), "1  the bag lies on the table, the left hand presses it / the right hand takes the tab")
    if len(broke) < len(record["ties"]):
        return (opening, (min(first, n), n, f"2  the right hand pulls the tab: {len(broke)}/{len(record['ties'])} ties "
                                              "broken, the tear stops (work in progress)"))
    end = float(broke.max())
    return (opening, (first, end, "2  the right hand peels the strip off along the perforation, following the tear"),
            (end, n, "3  the strip comes free; the hand carries it aside and drops it"))


def simulate(cfg: dict, output: Path) -> dict:
    """Run the scene as the runner does (preroll as warmup, steps, verify) and write record.npz."""
    import warp as wp

    from .scene import build

    wp.init()
    setup = build(cfg)
    shot = setup.runtime_backend
    sim = shot.sim
    started = time.perf_counter()
    for _ in range(int(setup.warmup_seconds / setup.dt)):
        setup.warmup_step()
    film, shirt, damage, held = [shot.positions()], [shot.shirt()], [sim.damage.numpy().copy()], [sim.held()]
    for k in range(int(setup.duration / setup.dt)):
        setup.step(k * setup.dt, {})
        film.append(shot.positions())
        shirt.append(shot.shirt())
        damage.append(sim.damage.numpy().copy())
        held.append(sim.held())
    setup.verify()
    n = len(film)
    g = sim.pattern
    np.savez_compressed(output / "record.npz", film=np.stack(film).astype(np.float32),
                        shirt=np.stack(shirt).astype(np.float32), damage=np.stack(damage).astype(np.float32),
                        held=np.array(held), tris=shot.triangles, shirt_tris=shot.shirt_triangles, uv=g["uv"],
                        piece=g["piece"], ties=g["ties"], tie_cols=g["tie_cols"], tie_layer=g["tie_layer"],
                        broke_t=sim.broke_t.numpy(), broke_step=sim.broke_step.numpy(),
                        visual=shot.chor.visual[shot.chor.preroll:shot.chor.preroll + n],
                        solid_q=shot.chor.solid_q[shot.chor.preroll:shot.chor.preroll + n], fps=shot.spec.fps)
    steady = np.asarray(sim.ms_per_frame)
    report = dict(model=sim.info, frames=n, build_s=round(shot.build_s, 1),
                  wall_s=round(time.perf_counter() - started, 1), preroll_broken=sim.preroll_broken,
                  out_of_order=sim.tie_order(),
                  ms_per_frame=dict(mean=float(steady.mean()), p95=float(np.percentile(steady, 95)))
                  if len(steady) else None,
                  joint_speed_rad_s=np.round(shot.chor.joint_speed, 2).tolist(), over_limit=shot.chor.over_limit,
                  tcp_error_m=shot.chor.tcp_error, looked=sim.looked, unreached=shot.chor.unreached)
    (output / "simulation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"simulated {n} frames: {report}", flush=True)
    return dict(parts=shot.chor.parts)


def write_stage(cfg: dict, record: dict, parts, path: Path) -> int:
    """The clay stage: floor, table, film (two-sided), T-shirt and the workcell, sampled per shot frame."""
    import trimesh
    from pxr import Gf, Usd, UsdGeom

    from .export_replay import _material, _mesh, _points, _vertex_normals, _xform_samples

    film, shirt, visual = record["film"], record["shirt"], record["visual"]
    n, fps = len(film), float(record["fps"])
    render = cfg["render"]
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n - 1)
    for name, cam in render["cameras"].items():
        camera = UsdGeom.Camera.Define(stage, f"/World/{name.capitalize()}Camera")
        camera.CreateHorizontalApertureAttr(36.0)
        camera.CreateVerticalApertureAttr(20.25)
        camera.CreateFocalLengthAttr(float(cam["focal_length_mm"]))
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50.0))
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*cam["position"]), Gf.Vec3d(*cam["target"]), Gf.Vec3d(0, 0, 1))
        camera.AddTransformOp().Set(view.GetInverse())
    col = render["colors"]
    clay = {k: _material(stage, f"Clay_{k}", color=v, roughness=0.62) for k, v in col.items()}
    table = render["table"]
    floor_z = -float(table["height"])
    floor = np.array([[-3.0, -3.0, floor_z], [4.0, -3.0, floor_z], [4.0, 3.0, floor_z], [-3.0, 3.0, floor_z]])
    _mesh(stage, "/World/Floor", np.array([[0, 1, 2], [0, 2, 3]]), clay["floor"], floor)
    centre, size = np.asarray(table["center"], float), np.asarray(table["size"], float)
    top = trimesh.creation.box(extents=size)
    _mesh(stage, "/World/Table/top", top.faces, clay["table"], top.vertices + centre)
    leg_h = centre[2] - size[2] / 2 - floor_z
    for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        leg = trimesh.creation.box(extents=(0.05, 0.05, leg_h))
        at = centre + np.array([sx * (size[0] / 2 - 0.06), sy * (size[1] / 2 - 0.06), 0.0])
        at[2] = floor_z + leg_h / 2
        _mesh(stage, f"/World/Table/leg{i}", leg.faces, clay["table"], leg.vertices + at)
    stand = (cfg.get("contact") or {}).get("stand_box") or []
    stands = stand if stand and np.ndim(stand[0]) else [stand][:bool(stand)]
    for k, (x0, x1, y0, y1, top_z, thick) in enumerate(stands):  # supports (solid boxes; a high thin slab gets legs)
        slab = trimesh.creation.box(extents=(x1 - x0, y1 - y0, thick))
        centre = [0.5 * (x0 + x1), 0.5 * (y0 + y1), top_z - 0.5 * thick]
        _mesh(stage, f"/World/Stand/box{k}", slab.faces, clay["table"], slab.vertices + centre)
        if len(stands) == 1:
            for i, y in enumerate((y0 + 0.03, y1 - 0.03) if top_z - thick > 0.01 else ()):
                leg = trimesh.creation.box(extents=(0.03, 0.03, top_z - thick))
                _mesh(stage, f"/World/Stand/leg{i}", leg.faces, clay["robot"],
                      leg.vertices + [x1 - 0.04, y, 0.5 * (top_z - thick)])
    holder = (cfg.get("contact") or {}).get("holder") or []
    if holder:  # the holder's boxes, in the bag frame
        from .tools.previz import bag_frame

        held = cfg["held"]
        R = bag_frame(held["u_axis"], held["v_axis"])
        for k, (u0, u1, v0, v1, n0, n1) in enumerate(holder):
            box = trimesh.creation.box(extents=(u1 - u0, v1 - v0, n1 - n0))
            c = np.array([0.5 * (u0 + u1), 0.5 * (v0 + v1), 0.5 * (n0 + n1)])
            _mesh(stage, f"/World/Holder/box{k}", box.faces, clay["table"], R.apply(box.vertices + c) + held["origin"])
    tris, shirt_tris = record["tris"], record["shirt_tris"]
    meshes = dict(film=(_mesh(stage, "/World/Bag/film", tris, clay["bag"]), tris, film),
                  shirt=(_mesh(stage, "/World/Bag/shirt", shirt_tris, clay["shirt"]), shirt_tris, shirt))
    for f in range(n):
        for mesh, tri, points in meshes.values():
            p = points[f].astype(np.float64)
            _points(mesh, p, _vertex_normals(p, tri), f)
    for k, part in enumerate(parts):
        material = clay["hand"] if "_sharpa/" in part.name else clay["robot"]
        name = part.name.replace("robot/", "").replace("/", "_")
        xf = _xform_samples(stage, f"/World/Robot/{name}", visual[:, k], range(n))
        _mesh(stage, f"{xf.GetPath()}/mesh", part.faces, material, part.vertices)
    stage.GetRootLayer().Save()
    return n


def compose(videos: dict[str, Path], output: Path, ffmpeg: str, captions_dir: Path, beat_list,
            main_label: str = "MAIN CAMERA: simulated bag (clay)") -> None:
    """Wide and main side by side, each labelled, with the storyboard beat underneath (as P4's previz)."""
    captions_dir.mkdir(parents=True, exist_ok=True)
    label = f"fontfile={FONT}:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.45:boxborderw=6"
    texts = []
    for name, x in (("wide", 14), ("main", 974)):
        file = captions_dir / f"label_{name}.txt"
        file.write_text({"wide": "WIDE: dual FR3 workcell + Sharpa Wave hands",
                         "main": main_label}[name])
        texts.append(f"drawtext=textfile={file}:x={x}:y=12:{label}")
    for i, (a, b, caption) in enumerate(beat_list):
        file = captions_dir / f"beat_{i}.txt"
        file.write_text(f"{a:.1f}-{b:.1f} s   {caption}")
        texts.append(f"drawtext=textfile={file}:x=(w-text_w)/2:y=h-38:{label}:enable='gte(t\\,{a})*lt(t\\,{b})'")
    graph = "[0:v][1:v]hstack=inputs=2[s];[s]" + ",".join(texts) + "[v]"
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(videos["wide"]), "-i", str(videos["main"]),
                    "-filter_complex", graph, "-map", "[v]", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(output)], check=True)


def picture_range(text, count) -> range:
    """START:END (inclusive), or every one of ``count`` pictures."""
    first, last = map(int, text.split(":")) if text else (0, count - 1)
    return range(max(first, 0), min(last, count - 1) + 1)


def render_real(cfg: dict, record: dict, parts, output: Path, args) -> None:
    """The edit of ``render.look``: every picture is the mean of the shutter's moments, finished by film_finish.py."""
    from PIL import Image

    from litchisim.render.finish import encode_frames
    from litchisim.render.ovrtx.stage import environment_options, render_usd

    from .film_finish import grade
    from .render_look import Look
    from .tools.physics_anim import BOX

    look = cfg["render"]["look"]
    fps, moments = float(look["fps"]), int(look["shutter_samples"])
    count = int((len(record["film"]) - 1) / float(record["fps"]) * fps) + 1
    pictures = picture_range(args.render_frames, count)
    shutter = look["shutter"] / fps * ((np.arange(moments) + 0.5) / moments - 0.5)
    ends = [start for _, start in look["cut"][1:]] + [count / fps]
    stage, frames = Look(cfg, record, parts, cfg["contact"].get("stand_box", BOX), output / "look"), []
    (output / "frames").mkdir()
    for (camera, start), end in zip(look["cut"], ends):
        shot = dict(look["cameras"][camera], span=(start, end))
        mine = [k for k in pictures if start <= k / fps + 1e-6 < end]
        for take in (mine[i:i + TAKE] for i in range(0, len(mine), TAKE)):
            times = [k / fps + moment for k in take for moment in shutter]
            usd, raw = output / f"take_{take[0]:05d}.usdc", output / f"take_{take[0]:05d}"
            stage.write_shot(usd, shot, times, fps)
            if args.no_render:
                continue
            render_usd(usd, raw, start=0, end=len(times) - 1, fps=fps, resolution=(args.width, 2 * round(args.width * 9 / 32)),
                       samples=args.samples, denoise=True, camera_name="ShotCamera", device=args.device, python=args.python,
                       ffmpeg=args.ffmpeg, write_png=True, **environment_options(cfg))
            samples = iter(sorted((raw / "rgb").glob("*.png")))
            for k in take:
                opened = [next(samples) for _ in shutter]
                frames.append(output / "frames" / f"{k:05d}.png")
                picture = grade(opened, look, look["exposure"] + shot.get("exposure", 0.0), k)
                Image.fromarray(picture).save(frames[-1], compress_level=1)
                for path in opened:
                    path.unlink()
            usd.unlink()
    if not frames:
        return
    loop = round(look["loop_start"] * fps)
    for name, order in ((REAL_MEDIA, frames), (LOOP_MEDIA, frames[loop:] + frames[:loop] if len(frames) == count else [])):
        if order:
            print(encode_frames((np.asarray(Image.open(p)) for p in order), output / name, fps, ffmpeg=args.ffmpeg), flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "courier_bag.yaml")
    parser.add_argument("--frames", type=int, help="simulate and render shot frames 0..N-1")
    parser.add_argument("--record", type=Path, help="a run directory's record.npz (or the npz) to render; default for "
                                                    "--look real: render.look.record, the bundled approved shot")
    parser.add_argument("--no-render", action="store_true", help="simulate and write the USD stage only")
    parser.add_argument("--python", type=Path, help="OVRTX worker interpreter, defaults to this Python")
    parser.add_argument("--device", default="cuda:0", help="OVRTX CUDA device")
    parser.add_argument("--look", choices=("real", "clay"), default="real")
    parser.add_argument("--width", type=int, help="width of one view (16:9); default 1920 real, 960 clay")
    parser.add_argument("--samples", type=int, help="path-tracing samples per pixel (default: render.look.samples "
                                                    "real, 24 clay)")
    parser.add_argument("--views", default="wide,main", help="clay look: its cameras")
    parser.add_argument("--render-frames", help="START:END (inclusive): render only these pictures, for checks")
    parser.add_argument("--ffmpeg", type=Path)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    real = args.look == "real"
    args.width = args.width or (1920 if real else 960)
    args.samples = args.samples or (cfg["render"]["look"]["samples"] if real else 24)
    if args.width <= 0 or args.width % 2 or args.samples <= 0:
        parser.error("width must be positive and even; samples must be positive")
    output = args.out.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output: {output}")
    if args.frames is not None:
        cfg.setdefault("sim", {})["duration"] = args.frames / float(cfg["solver"]["fps"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    if args.record is None and real:
        args.record = ROOT / cfg["render"]["look"]["record"]
    if args.record is None:
        parts = simulate(cfg, output)["parts"]
    else:
        from .tools.previz import Workcell

        source = args.record.expanduser().resolve()
        shutil.copy2(source if source.is_file() else source / "record.npz", output / "record.npz")
        meshes = {key: str(ROOT / cfg["robot"][key]) for key in ("carrier_mjcf", "sharpa_mjcf", "fr3_visual_mesh_dir")}
        parts = Workcell(cfg["robot"] | meshes).kin.all_visual_parts
    record = dict(np.load(output / "record.npz"))
    if real:
        render_real(cfg, record, parts, output, args)
    else:
        render_clay(cfg, record, parts, output, args)
    return 0


def render_clay(cfg: dict, record: dict, parts, output: Path, args) -> None:
    """The simulation as it is, wide and main side by side."""
    from litchisim.render.ovrtx.stage import render_usd
    from litchisim.render.video import _ffmpeg_executable

    frames = write_stage(cfg, record, parts, output / "stage.usdc")
    if args.no_render:
        return
    pictures = picture_range(args.render_frames, frames)
    videos = {}
    for view in args.views.split(","):
        videos[view] = render_usd(output / "stage.usdc", output / f"render_{view}", start=pictures[0], end=pictures[-1],
                                  fps=float(record["fps"]), resolution=(args.width, 2 * round(args.width * 9 / 32)),
                                  samples=args.samples, denoise=True, camera_name=f"{view.capitalize()}Camera",
                                  device=args.device, python=args.python, ffmpeg=args.ffmpeg)
        print(view, videos[view], flush=True)
    if set(videos) == {"wide", "main"}:
        compose(videos, output / TASK_MEDIA, _ffmpeg_executable(args.ffmpeg), output / "captions", beats(record))
        print(output / TASK_MEDIA, flush=True)


if __name__ == "__main__":
    sys.exit(main())
