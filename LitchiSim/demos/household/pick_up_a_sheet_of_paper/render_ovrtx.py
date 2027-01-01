"""Render the paper pick-up with OVRTX in the study-corner environment layer.

    litchisim demo render pick-up-a-sheet-of-paper --out DIR [--record RUN_DIR] [--still FRAME] [--views film]
        [--width 1920] [--samples N] [--render-frames A:B] [--no-render]

Without ``--record`` it first runs the scene's simulation (``scene.build``, stepped as the runner does) and writes
``record.npz``. The stage (``stage.usdc``): the recorded sheet (two Loop subdivisions of the 10.5 mm physics mesh,
drawn as a sheet of the paper's caliper: two faces half a caliper either side of the mid-surface, lowered by the
contact radius so it lies on the desk), printed copy paper, an oak desk, the workcell posed every frame and the office of
``office.py``; ``render.ovrtx.environment`` adds the room, relit for white paper (``room.usda``).
Output ``pick-up-a-sheet-of-paper.mp4`` (1920 x 1080, 24 fps, per-frame denoise, light grain) or ``still.png``. The film
is the ``main`` camera with a close shot of the pinch cut in; ``--views main`` keeps the fixed camera throughout.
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
# The close camera (``render.look.cameras.close`` replaces it) and the default film's cuts: camera, first second.
# ``rise`` tilts a camera: from second, to second, metres its target climbs.
CLOSE = dict(position=(1.02, -0.86, 0.10), target=(0.60, -0.600, 0.015), focal_length_mm=56.0, f_stop=9.0,
             rise=(7.6, 8.9, 0.16))
FILM = (("main", 0.0), ("close", 5.8), ("main", 8.35))


def paper_texture(work: Path, font: Path, length_m: float, width_m: float) -> Path:
    """A portrait A4 page (210 wide along v, 297 tall along u): off-white with fibre mottle and a faint printed memo."""
    px = 12.0  # pixels per mm
    w, h = int(width_m * 1e3 * px), int(length_m * 1e3 * px)
    rng = np.random.default_rng(7)
    mottle = rng.standard_normal((h // int(2 * px), w // int(2 * px))).astype(np.float32)
    mottle = np.asarray(Image.fromarray(mottle).resize((w, h), Image.BICUBIC), np.float32)
    grain = rng.standard_normal((h, w)).astype(np.float32)
    base = np.array([241.0, 240.0, 234.0])
    arr = base[None, None] * (1.0 + 0.008 * mottle[..., None] + 0.006 * grain[..., None])
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    g = ImageDraw.Draw(img)
    ink = (62, 62, 66)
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
    # the page's top (v = -W/2 .. +W/2 across, u along its height): image x along v, image y along u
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


def _paper_subdivision(uv: np.ndarray, tris: np.ndarray, levels: int):
    """Loop subdivision that keeps the page's corners square: (sparse map to render points, render triangles)."""
    from scipy import sparse

    from demos.laboratory.trash_bag.mesh import loop_subdivision

    corners = [int(np.argmax(uv @ [a, b])) for a in (-1, 1) for b in (-1, 1)]
    S, tri = sparse.identity(len(uv), format="csr"), tris
    for _ in range(levels):
        step, tri = loop_subdivision(S.shape[0], tri)
        step = step.tolil()
        step[corners] = 0
        step[corners, corners] = 1
        S = step.tocsr() @ S
    return S, tri


def _paper_boundary_edges(tri: np.ndarray) -> np.ndarray:
    """Return the unique outer edges of a triangular paper surface."""
    tri = np.asarray(tri, dtype=np.int32)
    edges = np.concatenate((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]), axis=0)
    edges.sort(axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    return edges[counts == 1]


def _paper_edge_points(P: np.ndarray, normals: np.ndarray, boundary: np.ndarray, half: float) -> np.ndarray:
    """Build the four vertices per outer edge for the visible caliper wall."""
    top = P + half * normals
    bottom = P - half * normals
    return np.concatenate((top[boundary[:, 0]], top[boundary[:, 1]],
                           bottom[boundary[:, 1]], bottom[boundary[:, 0]]), axis=0)


def write_stage(cfg: dict, rec: dict, parts, path: Path, work: Path) -> int:
    import trimesh
    from pxr import Usd, UsdGeom

    from demos.household.courier_bag.export_replay import _material, _mesh, _points, _vertex_normals, _xform_samples
    from demos.household.courier_bag.render_look import _box
    from litchisim.render.ovrtx.film import film_camera
    from litchisim.render.ovrtx.solids import creased, smoothstep

    from .office import desk_top, furnish, paper_back, paper_material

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
    for name, cam in {"close": CLOSE, **look["cameras"]}.items():
        target = np.array(cam["target"], float)
        if "rise" in cam:
            begin, finish, climb = cam["rise"]
            target = target + climb * smoothstep((np.arange(n) / fps - begin) / (finish - begin))[:, None] * [0, 0, 1]
        film_camera(stage, f"/World/{name.capitalize()}Camera", cam["position"], target, cam.get("focus", cam["target"]),
                    float(cam["focal_length_mm"]), float(cam.get("f_stop", 8.0)))

    # the desk: oak veneer top (the simulated desk box), legs to the floor
    desk = cfg["shot"]["desk"]
    lo = np.array([desk["x0"], desk["y0"], -0.03])
    hi = np.array([desk["x1"], desk["y1"], 0.0])
    desk_top(stage, work, lo, hi)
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
    font = Path(look["font"]).expanduser()
    font = font if font.is_absolute() else ROOT / font
    furnish(stage, work, font, props)

    # the sheet
    uv, tris = rec["uv"], rec["tris"]
    S, ftri = _paper_subdivision(uv, tris, 2)
    suv = S @ uv
    L, W = float(np.ptp(uv[:, 0])), float(np.ptp(uv[:, 1]))
    # Seen from the chair (+x) the page is upright: its lines run along +y, its head is at the far end.
    st = np.c_[0.5 + suv[:, 1] / W, 0.5 - suv[:, 0] / L]
    print_tex = paper_texture(work, font, L, W)
    # The front holds most of the opacity: where contact presses the back up to 0.06 mm into the desk, oak would show through.
    printed = paper_material(stage, "PaperPrinted", print_tex, 0.25)
    plain = paper_material(stage, "PaperBack", paper_back(print_tex), 0.70)
    edge_mat = _material(stage, "PaperEdge", color=(0.74, 0.72, 0.67), roughness=0.85)
    P0 = S @ sheet[0].astype(np.float64)
    if _vertex_normals(P0, ftri).mean(axis=0)[2] < 0:   # the printed face up at the start
        ftri = ftri[:, ::-1].copy()
    top_mesh = _mesh(stage, "/World/Paper/top", ftri, printed, st=st)
    bottom = _mesh(stage, "/World/Paper/bottom", ftri[:, ::-1], plain, st=st)
    top_mesh.GetDoubleSidedAttr().Set(False)
    bottom.GetDoubleSidedAttr().Set(False)
    half = 0.5 * float(cfg["paper"]["caliper_m"])
    lower = float(cfg["contact"]["contact_radius_m"]) - half
    boundary = _paper_boundary_edges(ftri)
    edge_ids = np.arange(len(boundary), dtype=np.int32)
    edge_quads = np.column_stack((edge_ids, len(boundary) + edge_ids,
                                  2 * len(boundary) + edge_ids, 3 * len(boundary) + edge_ids))
    edge_faces = np.vstack((edge_quads[:, [0, 1, 2]], edge_quads[:, [0, 2, 3]]))
    edge_points = _paper_edge_points(P0 - lower * np.array([0.0, 0.0, 1.0]), _vertex_normals(P0, ftri),
                                     boundary, half)
    edge_mesh = _mesh(stage, "/World/Paper/edge", edge_faces, edge_mat, edge_points,
                      normals=_vertex_normals(edge_points, edge_faces))
    for f in range(n):
        P = S @ sheet[f].astype(np.float64)
        P[:, 2] -= lower
        nrm = _vertex_normals(P, ftri)
        _points(top_mesh, P + half * nrm, nrm, f)
        _points(bottom, P - half * nrm, -nrm, f)
        side_points = _paper_edge_points(P, nrm, boundary, half)
        _points(edge_mesh, side_points, _vertex_normals(side_points, edge_faces), f)

    # the robot (the courier bag's materials)
    visual = rec["visual"]
    white = _material(stage, "FR3_white", color=(0.9, 0.9, 0.89), roughness=0.33, clearcoat=0.25)
    dark = _material(stage, "FR3_dark", color=(0.07, 0.07, 0.075), roughness=0.45)
    base = _material(stage, "Carrier", color=(0.16, 0.16, 0.17), roughness=0.5)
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
        solid = creased(part.vertices, part.faces)
        _mesh(stage, f"{xf.GetPath()}/mesh", solid.f, mat, solid.v, normals=solid.n)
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
    parser.add_argument("--views", default="film",
                        help="comma-separated: film (main with a close shot of the pinch), close or render.look.cameras")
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

    from .office import room_layer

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
    fps = float(rec["fps"])
    environment = environment_options(cfg)
    if "environment" in environment:
        environment["environment"] = room_layer(output / "room.usda", environment["environment"], fps)
    views = args.views.split(",")
    for view in views:
        cuts = [(name, round(t * fps)) for name, t in FILM] if view == "film" else [(view, 0)]
        shots = [(name, max(first, start), min(last - 1, end))
                 for (name, first), last in zip(cuts, [first for _, first in cuts[1:]] + [n])]
        videos, clips, unnamed = [], "", view == "film" or (view == "main" and "film" not in views)
        for k, (camera, first, last) in enumerate(shots):
            if first > last:
                continue
            render = output / (f"render_{view}" + (f"_{k}_{camera}" if view == "film" else ""))
            # The renderer settles over its first two frames: a shot starts two early and drops them.
            lead = min(first, 2) if args.still is None else 0
            clips += f"[{len(videos)}:v]trim=start_frame={lead},setpts=PTS-STARTPTS[v{len(videos)}];"
            videos.append(render_usd(output / "stage.usdc", render, start=first - lead, end=last, fps=fps,
                                     resolution=(args.width, height), samples=samples, denoise=True,
                                     camera_name=f"{camera.capitalize()}Camera", device=args.device, python=args.python,
                                     ffmpeg=args.ffmpeg, write_png=args.still is not None, **environment))
        if args.still is not None:
            pngs = sorted((render / "rgb").glob("*.png"))
            shutil.copy2(pngs[-1], output / ("still.png" if unnamed else f"still-{view}.png"))
            continue
        final = output / (MEDIA if unnamed else MEDIA.replace(".mp4", f"-{view}.mp4"))
        inputs = [part for video in videos for part in ("-i", str(video))]
        joined = clips + "".join(f"[v{k}]" for k in range(len(videos))) + f"concat=n={len(videos)}:v=1"
        joined += f",noise=alls={grain:g}:allf=t" if grain > 0 else ""
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", *inputs, "-filter_complex", f"{joined}[v]", "-map", "[v]",
                        "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(final)], check=True)
        print(final, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
