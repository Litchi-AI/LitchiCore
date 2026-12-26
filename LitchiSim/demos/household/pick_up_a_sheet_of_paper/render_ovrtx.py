"""Render the paper pick-up with OVRTX in the study-corner environment layer.

    litchisim demo render pick-up-a-sheet-of-paper --out DIR [--record RUN_DIR] [--still FRAME] [--views main,wide]
        [--width 1920] [--samples N] [--render-frames A:B] [--no-render]

Without ``--record`` it first runs the scene's simulation (``scene.build``, stepped as the runner does) and writes
``record.npz``. The stage (``stage.usdc``): the recorded sheet (two Loop subdivisions of the 10.5 mm physics mesh,
drawn as a sheet of the paper's caliper: two faces half a caliper either side of the mid-surface, lowered by the
contact radius so it lies on the desk), off-white copy paper with a faint printed page, an oak desk with a notebook,
a pen and a mug, and the workcell posed every frame; ``render.ovrtx.environment`` adds the room and its daylight.
Output ``pick-up-a-sheet-of-paper.mp4`` (1920 x 1080, 24 fps, per-frame denoise, light grain) or ``still.png``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[3]
MEDIA = "pick-up-a-sheet-of-paper.mp4"


def paper_texture(work: Path, font: Path, length_m: float, width_m: float) -> Path:
    """A portrait A4 page (210 wide along v, 297 tall along u): off-white with fibre mottle and a faint printed memo."""
    px = 8.0  # pixels per mm
    w, h = int(width_m * 1e3 * px), int(length_m * 1e3 * px)
    rng = np.random.default_rng(7)
    mottle = rng.standard_normal((h // 16, w // 16)).astype(np.float32)
    mottle = np.asarray(Image.fromarray(mottle).resize((w, h), Image.BICUBIC), np.float32)
    grain = rng.standard_normal((h, w)).astype(np.float32)
    base = np.array([241.0, 240.0, 234.0])
    arr = base[None, None] * (1.0 + 0.008 * mottle[..., None] + 0.006 * grain[..., None])
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    g = ImageDraw.Draw(img)
    ink = (92, 92, 96)
    big = ImageFont.truetype(str(font), int(5.2 * px))
    body = ImageFont.truetype(str(font), int(3.1 * px))
    x0 = int(25 * px)
    y = int(28 * px)
    g.text((x0, y), "Meeting notes", font=big, fill=ink)
    y += int(14 * px)
    words = ("the", "sample", "results", "for", "week", "were", "reviewed", "and", "the", "next", "steps", "agreed",
             "measurements", "of", "bending", "stiffness", "follow", "in", "section", "two", "with", "notes")
    for line in range(34):
        if line % 9 == 8:
            y += int(5 * px)
            continue
        text, n = [], int(rng.integers(9, 14))
        for _ in range(n):
            text.append(words[int(rng.integers(len(words)))])
        s = " ".join(text)
        g.text((x0, y), s[: int(rng.integers(60, 78))], font=body, fill=ink)
        y += int(6.0 * px)
    img = img.filter(ImageFilter.GaussianBlur(0.7))
    # the page's top (v = -W/2 .. +W/2 across, u along its height): image x along v, image y along -u
    path = work / "paper_print.png"
    img.save(path)
    return path


def notebook_texture(work: Path) -> Path:
    rng = np.random.default_rng(3)
    w, h = 512, 720
    arr = np.array([46.0, 66.0, 84.0])[None, None] * (1 + 0.05 * rng.standard_normal((h, w, 1)))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0))
    path = work / "notebook.png"
    img.save(path)
    return path


def write_stage(cfg: dict, rec: dict, parts, path: Path, work: Path) -> int:
    import trimesh
    from pxr import Gf, Usd, UsdGeom

    from demos.household.courier_bag.export_replay import _material, _mesh, _points, _vertex_normals, _xform_samples
    from demos.household.courier_bag.render_look import _box
    from demos.laboratory.trash_bag.mesh import subdivided

    look = cfg["render"]["look"]
    sheet, n, fps = rec["sheet"], len(rec["sheet"]), float(rec["fps"])
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n - 1)
    for name, cam in look["cameras"].items():
        camera = UsdGeom.Camera.Define(stage, f"/World/{name.capitalize()}Camera")
        camera.CreateHorizontalApertureAttr(36.0)
        camera.CreateVerticalApertureAttr(20.25)
        camera.CreateFocalLengthAttr(float(cam["focal_length_mm"]))
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50.0))
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*cam["position"]), Gf.Vec3d(*cam["target"]), Gf.Vec3d(0, 0, 1))
        camera.AddTransformOp().Set(view.GetInverse())

    # the desk: oak veneer top (the simulated desk box), legs to the floor
    desk = cfg["shot"]["desk"]
    oak = ROOT / "data/runtime/sets/home_rooms/textures/oak_veneer_01"
    oak_mat = _material(stage, "DeskOak", textures=dict(
        albedo=(oak / "oak_veneer_01_diff_2k.jpg", None, None),
        roughness=(oak / "oak_veneer_01_rough_2k.jpg", (0.5, 0.5, 0.5, 1.0), (0.32, 0.32, 0.32, 0.0)),
        normal=(oak / "oak_veneer_01_nor_gl_2k.jpg", (1.0, 1.0, 2.0, 1.0), (-0.5, -0.5, -1.0, 0.0))))
    lo = np.array([desk["x0"], desk["y0"], -0.03])
    hi = np.array([desk["x1"], desk["y1"], 0.0])
    _box(stage, "/World/Desk/top", lo, hi, oak_mat, tile=0.9)
    leg_mat = _material(stage, "DeskLeg", color=(0.16, 0.15, 0.14), roughness=0.5, metallic=0.6)
    floor_z = -0.75
    for i, (x, y) in enumerate(((lo[0] + 0.05, lo[1] + 0.05), (hi[0] - 0.05, lo[1] + 0.05),
                                (lo[0] + 0.05, hi[1] - 0.05), (hi[0] - 0.05, hi[1] - 0.05))):
        _box(stage, f"/World/Desk/leg{i}", (x - 0.02, y - 0.02, floor_z), (x + 0.02, y + 0.02, -0.03), leg_mat)

    # props, away from the hand's path
    props = look["props"]
    cover = _material(stage, "NotebookCover", textures=dict(albedo=(notebook_texture(work), None, None)), roughness=0.75)
    pages = _material(stage, "NotebookPages", color=(0.9, 0.88, 0.82), roughness=0.9)
    x, y, yaw = props["notebook"]
    nb = trimesh.creation.box(extents=(0.21, 0.148, 0.012))
    nb.apply_transform(trimesh.transformations.rotation_matrix(np.radians(yaw), [0, 0, 1]))
    _mesh(stage, "/World/Props/notebook_pages", nb.faces, pages, nb.vertices + [x, y, 0.006])
    top = trimesh.creation.box(extents=(0.214, 0.152, 0.0015))
    top.apply_transform(trimesh.transformations.rotation_matrix(np.radians(yaw), [0, 0, 1]))
    uvs = (top.vertices[:, :2] - top.vertices[:, :2].min(0)) / np.ptp(top.vertices[:, :2], axis=0)
    _mesh(stage, "/World/Props/notebook_cover", top.faces, cover, top.vertices + [x, y, 0.0128], st=uvs)
    pen_body = _material(stage, "PenBody", color=(0.05, 0.07, 0.16), roughness=0.3, clearcoat=0.5)
    pen_cap = _material(stage, "PenClip", color=(0.75, 0.75, 0.76), roughness=0.25, metallic=1.0)
    x, y, yaw = props["pen"]
    R = trimesh.transformations.rotation_matrix(np.radians(90), [0, 1, 0])
    R = trimesh.transformations.rotation_matrix(np.radians(yaw), [0, 0, 1]) @ R
    pen = trimesh.creation.cylinder(radius=0.0048, height=0.14, sections=32)
    pen.apply_transform(R)
    _mesh(stage, "/World/Props/pen", pen.faces, pen_body, pen.vertices + [x, y, 0.0048])
    tip = trimesh.creation.cone(radius=0.0048, height=0.012, sections=32)
    tip.apply_transform(R @ trimesh.transformations.translation_matrix([0, 0, 0.07]))
    _mesh(stage, "/World/Props/pen_tip", tip.faces, pen_cap, tip.vertices + [x, y, 0.0048])
    mug_mat = _material(stage, "Mug", color=(0.86, 0.84, 0.8), roughness=0.18, clearcoat=0.6)
    coffee = _material(stage, "Coffee", color=(0.12, 0.07, 0.04), roughness=0.05)
    x, y = props["mug"]
    outer = np.array([[0.0, 0.0], [0.040, 0.0], [0.042, 0.004], [0.042, 0.095], [0.039, 0.095], [0.039, 0.008],
                      [0.0, 0.008]])
    mug = trimesh.creation.revolve(outer, sections=64)
    _mesh(stage, "/World/Props/mug", mug.faces, mug_mat, mug.vertices + [x, y, 0.0])
    handle = trimesh.creation.torus(major_radius=0.026, minor_radius=0.006, major_sections=48, minor_sections=16)
    handle.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0]))
    _mesh(stage, "/World/Props/mug_handle", handle.faces, mug_mat, handle.vertices + [x + 0.048, y, 0.05])
    disk = trimesh.creation.cylinder(radius=0.0385, height=0.001, sections=48)
    _mesh(stage, "/World/Props/coffee", disk.faces, coffee, disk.vertices + [x, y, 0.078])

    # the sheet
    uv, tris = rec["uv"], rec["tris"]
    S, ftri = subdivided(len(uv), tris, 2)
    suv = S @ uv
    L, W = float(np.ptp(uv[:, 0])), float(np.ptp(uv[:, 1]))
    st = np.c_[(suv[:, 1] + 0.5 * W) / W, (suv[:, 0] + 0.5 * L) / L]
    font = Path(look["font"]).expanduser()
    font = font if font.is_absolute() else ROOT / font
    print_tex = paper_texture(work, font, L, W)
    printed = _material(stage, "PaperPrinted", textures=dict(albedo=(print_tex, None, None)), roughness=0.82)
    # A bright warm-white back keeps the thin sheet readable against the oak and
    # lets the front print faintly influence the silhouette through the 0.1 mm shell.
    plain = _material(stage, "PaperBack", color=(0.985, 0.985, 0.97), roughness=0.78)
    P0 = S @ sheet[0].astype(np.float64)
    if _vertex_normals(P0, ftri).mean(axis=0)[2] < 0:   # the printed face up at the start
        ftri = ftri[:, ::-1].copy()
    top_mesh = _mesh(stage, "/World/Paper/top", ftri, printed, st=st)
    bottom = _mesh(stage, "/World/Paper/bottom", ftri[:, ::-1], plain)
    half = 0.5 * float(cfg["paper"]["caliper_m"])
    lower = float(cfg["contact"]["contact_radius_m"]) - half
    for f in range(n):
        P = S @ sheet[f].astype(np.float64)
        P[:, 2] -= lower
        nrm = _vertex_normals(P, ftri)
        _points(top_mesh, P + half * nrm, nrm, f)
        _points(bottom, P - half * nrm, -nrm, f)

    # the robot (the courier bag's materials)
    visual = rec["visual"]
    white = _material(stage, "FR3_white", color=(0.9, 0.9, 0.89), roughness=0.33, clearcoat=0.25)
    dark = _material(stage, "FR3_dark", color=(0.05, 0.05, 0.055), roughness=0.45)
    base = _material(stage, "Carrier", color=(0.2, 0.2, 0.21), roughness=0.4, metallic=0.5)
    shell = _material(stage, "Hand_shell", color=(0.8, 0.81, 0.82), roughness=0.42)
    rubber = _material(stage, "Hand_rubber", color=(0.035, 0.035, 0.04), roughness=0.7)
    for k, part in enumerate(parts):
        c = np.asarray(part.vertex_colors[0][:3], float) if len(part.vertex_colors) else np.ones(3)
        if "elastomer" in part.name or (c[1] > 0.9 and c[0] < 0.3):
            mat = rubber
        elif "_sharpa/" in part.name:
            mat = shell if c.mean() > 0.3 else dark
        elif "dual_arm_base" in part.name:
            mat = base
        else:
            mat = white if c.mean() > 0.5 else dark
        name = part.name.replace("robot/", "").replace("/", "_")
        xf = _xform_samples(stage, f"/World/Robot/{name}", visual[:, k], range(n))
        _mesh(stage, f"{xf.GetPath()}/mesh", part.faces, mat, part.vertices)
    stage.GetRootLayer().Save()
    return n


def simulate(cfg: dict, output: Path) -> None:
    import warp as wp

    from .scene import build

    wp.init()
    setup = build(dict(cfg, sim=dict(cfg.get("sim") or {}, out=str(output))))
    for k in range(int(setup.duration / setup.dt)):
        setup.step(k * setup.dt, {})
    setup.verify()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "pick_up_a_sheet_of_paper.yaml")
    parser.add_argument("--record", type=Path, help="a run directory's record.npz (or the npz); default: simulate")
    parser.add_argument("--still", type=int, help="render this one frame to still.png")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--samples", type=int, help="path-tracing samples per pixel (default: render.look.samples)")
    parser.add_argument("--views", default="main", help="comma-separated cameras from render.look.cameras")
    parser.add_argument("--render-frames", help="START:END (inclusive)")
    parser.add_argument("--no-render", action="store_true", help="write the USD stage only")
    parser.add_argument("--python", type=Path, help="OVRTX worker interpreter, defaults to this Python")
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--device", default="cuda:0", help="OVRTX CUDA device")
    args = parser.parse_args(argv)
    output = args.out.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.record is None:
        simulate(cfg, output)
    else:
        source = args.record.expanduser().resolve()
        shutil.copy2(source if source.is_file() else source / "record.npz", output / "record.npz")
    rec = dict(np.load(output / "record.npz"))
    from .motion import workcell

    parts = workcell(cfg["robot"]).kin.all_visual_parts
    n = write_stage(cfg, rec, parts, output / "stage.usdc", output)
    if args.no_render:
        return 0
    from litchisim.render.ovrtx.stage import environment_options, render_usd
    from litchisim.render.video import _ffmpeg_executable

    look = cfg["render"]["look"]
    samples = args.samples or int(look["samples"])
    ffmpeg = str(args.ffmpeg) if args.ffmpeg else _ffmpeg_executable(None)
    start, end = 0, n - 1
    if args.still is not None:
        start = end = int(np.clip(args.still, 0, n - 1))
    elif args.render_frames:
        a, b = (int(x) for x in args.render_frames.split(":"))
        start, end = max(start, a), min(end, b)
    height = 2 * round(args.width * 9 / 32)
    grain = float(look["grain"])
    for view in args.views.split(","):
        video = render_usd(output / "stage.usdc", output / f"render_{view}", start=start, end=end, fps=float(rec["fps"]),
                           resolution=(args.width, height), samples=samples, denoise=True,
                           camera_name=f"{view.capitalize()}Camera", device=args.device, python=args.python,
                           ffmpeg=args.ffmpeg, write_png=args.still is not None, **environment_options(cfg))
        if args.still is not None:
            pngs = sorted((output / f"render_{view}" / "rgb").glob("*.png"))
            shutil.copy2(pngs[-1], output / ("still.png" if view == "main" else f"still-{view}.png"))
            continue
        final = output / (MEDIA if view == "main" else MEDIA.replace(".mp4", f"-{view}.mp4"))
        noise = ["-vf", f"noise=alls={grain:g}:allf=t"] if grain > 0 else []
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(video), *noise,
                        "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(final)], check=True)
        print(final, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
