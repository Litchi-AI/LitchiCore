"""The realistic stage of a recorded shot: the film, the T-shirt and the robot exactly as recorded, and the drawn props.

``render_ovrtx.py`` renders it inside the study layer (``data/runtime/sets/home_rooms/courier_desk.usda``). What the
drawing adds to the record, and nothing of it feeds back, is listed in the README.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom

from litchisim.render.finish import save_map
from litchisim.render.ovrtx.film import film_camera, new_stage, set_points, write_mesh
from litchisim.render.ovrtx.solids import crease_normals

from . import print_bag, props
from .export_replay import _material, _vertex_normals, _xform_samples
from .film_detail import Label, crease_field, film_maps, fringe_maps
from .film_surface import FRONT, LABEL, SIDE_M, STRIP_M, Film, Hands, Record, under_label
from .props import box as _box, image, relief  # noqa: F401  (glue_two_boards and pick_up_a_sheet_of_paper use _box)

ROOT = Path(__file__).resolve().parents[3]
FILM_GREY = (0.615, 0.635, 0.655)
FILM_DARK = (0.30, 0.30, 0.31)
PAPER_M = 5e-5                  # the waybill, each side of its mid-surface
SHIRT_INSET_M = 0.006           # the T-shirt drawn this far inside its collider (the creased film dips up to 4 mm)


def bag_maps(work, film: Film, font):
    """The film's maps over the whole pattern, the relief that displaces it, and the waybill's print."""
    shot, rng = film.record.arrays, np.random.default_rng(3)
    ties = np.sort(shot["uv"][shot["ties"][shot["tie_layer"] == "F", 0], 0]) * 1e3
    size = film.width * 1e3, film.height * 1e3
    bill = print_bag.waybill(font, rng)
    ink = print_bag.front(font, *size, 0.5 * (film.line + film.strip_line) * 1e3, ties, rng)
    wear = print_bag.wear_map(*size, rng)
    field, coarse = crease_field(film.width, film.height, film.line, under_label)
    return film_maps(work, ink, wear, field, coarse, FILM_GREY), coarse, bill


def jersey_maps(work):
    """Cotton jersey, (albedo, normal) each: rows of small V stitches on a 24 mm tile, and the folded stack's layers."""
    rng = np.random.default_rng(17)
    cotton = np.array([0.86, 0.87, 0.86])
    n = 768
    y, x = np.mgrid[0:n, 0:n] / n
    wale = (x * 16) % 1.0
    course = (y * 24 + 0.9 * np.abs(wale - 0.5)) % 1.0
    yarn = np.sin(np.pi * course) ** 0.7 * (1.0 - 0.75 * np.exp(-((wale - 0.5) / 0.10) ** 2)
                                            - 0.6 * np.exp(-(np.minimum(wale, 1 - wale) / 0.07) ** 2))
    fuzz = props.blotches((n, n), 3, rng)
    h, w = 256, 2048
    wave = np.interp(np.arange(w), np.linspace(0, w, 40), rng.normal(0, 0.018, 40))
    layer = ((np.arange(h)[:, None] / h + wave) * 6) % 1.0
    roll = np.sqrt(np.clip(1 - (2 * layer - 1) ** 2, 0, 1))
    side = 0.35 + 0.65 * roll ** 0.8 + 0.03 * props.blotches((h, w), 3, rng)
    return dict(top=(save_map(work / "jersey_top.png", cotton * (0.80 + 0.30 * yarn + 0.03 * fuzz)[..., None]),
                     props.save_normals(work / "jersey_top_normal.png", yarn * 5 + 0.3 * fuzz, 0.5)),
                side=(save_map(work / "jersey_side.png", cotton * side[..., None]),
                      props.save_normals(work / "jersey_side_normal.png", roll * 26, 1.0)))


class Look:
    """``set.usdc``, written once into ``work``, holds the props, the materials and every mesh; ``write_shot`` adds one
    camera take: the moving points, poses and lens, one time code per moment."""

    def __init__(self, cfg: dict, arrays: dict, parts, supports, work: Path):
        """``supports``: the simulated ones (x0, x1, y0, y1, top, thickness), the box and the riser in front of it."""
        work.mkdir(parents=True, exist_ok=True)
        self.work, self.set = work, work / "set.usdc"
        self.record = Record(arrays)
        self.film = Film(self.record, Hands(self.record, parts))
        font = ROOT / cfg["render"]["look"]["font"]
        maps, coarse, bill = bag_maps(work, self.film, font)
        self.film.set_crease(coarse)
        stage = new_stage(self.set)
        centre, size = (np.asarray(cfg["render"]["table"][key], float) for key in ("center", "size"))
        props.desk(stage, work, centre - size / 2, centre + size / 2)
        (x0, _, y0, y1, top, _), (f0, x1, b0, b1, rise, _) = supports
        props.carton(stage, work, "Carton", (x0, x1, y0, y1, top, top), bill, font, fold=(f0, x1, b0, b1, rise))
        props.sideboard_things(stage, work, bill, font)
        self._film(stage, maps, bill)
        self._shirt(stage)
        self._robot(stage, parts)
        stage.GetRootLayer().Save()

    def _film(self, stage, maps, bill):
        """Every sheet is drawn twice, the printed grey outside and the dark inside; the strip, a laminate, is grey both
        sides. ``sheets``: (outside path, inside path, half thickness), the pieces, then the fringes."""
        creased = dict(normal=relief(maps["normal"]))
        printed = _material(stage, "Film_front", textures=dict(
            albedo=image(maps["albedo"]), roughness=image(maps["roughness"]), **creased))
        plain = _material(stage, "Film_back", color=FILM_GREY, roughness=0.42, textures=creased)
        inside = _material(stage, "Film_inside", color=FILM_DARK, roughness=0.34, textures=creased)
        fringes = [_material(stage, f"Fringe_{side}", roughness=r, textures=dict(albedo=image(file))) for side, r, file in
                   zip(("outside", "inside"), (0.45, 0.40), fringe_maps(self.work, FILM_GREY, FILM_DARK))]
        points, normals, torn = self.film.frame(0.0)
        self.sheets, self.fringe_faces = [], self.film.fringe_faces

        def sheet(name, p, triangles, st, looks, half):
            paths = f"/World/Film/{name}_outside", f"/World/Film/{name}_inside"
            write_mesh(stage, paths[0], p, triangles, uv=st, material=looks[0])
            write_mesh(stage, paths[1], p, triangles[:, ::-1], uv=st, material=looks[1])
            self.sheets.append((*paths, half))

        for name, part, p, looks, half in zip(("front", "back", "strip"), self.film.pieces, points,
                                              ((printed, inside), (plain, inside), (printed, plain)), (SIDE_M, SIDE_M, STRIP_M)):
            sheet(name, p, part.triangles, part.uv / (self.film.width, self.film.height), looks, half)
        for k, ((p, st), triangles) in enumerate(zip(torn, self.fringe_faces)):
            sheet(f"torn_{k}", p, triangles, st, fringes, SIDE_M)
        front = self.film.pieces[FRONT]
        self.label = Label(front.uv, front.triangles, **LABEL)
        paper = np.asarray(bill.convert("RGB"), np.float32) / 255.0
        paper = paper * (1 + 0.012 * props.blotches(paper.shape[:2], 60, np.random.default_rng(9)))[..., None]
        paper = save_map(self.work / "waybill.png", paper)
        face = _material(stage, "Waybill", roughness=0.52, textures=dict(albedo=image(paper)))
        back = _material(stage, "WaybillBack", color=(0.80, 0.79, 0.74), roughness=0.6)
        sheet("waybill", self.label.frame(points[FRONT], normals[FRONT]), self.label.faces, self.label.st, (face, back), PAPER_M)

    def _shirt(self, stage):
        """Knit on the folded stack's faces, its layers on the sides."""
        p, triangles = self.record.points("shirt", 0.0), self.record.arrays["shirt_tris"]
        normal = np.cross(p[triangles[:, 1]] - p[triangles[:, 0]], p[triangles[:, 2]] - p[triangles[:, 0]])
        level = np.abs(normal[:, 2]) > 0.7 * np.linalg.norm(normal, axis=1)
        up = (p[:, 2] - p[:, 2].min()) / np.ptp(p[:, 2])
        st = dict(top=p[:, :2] / 0.024, side=np.c_[(p[:, 0] + p[:, 1]) / 0.2, up])
        self.shirt = []
        for (name, (albedo, normals)), mine in zip(jersey_maps(self.work).items(), (level, ~level)):
            ids, local = np.unique(triangles[mine], return_inverse=True)
            knit = _material(stage, f"Jersey_{name}", roughness=0.92, textures=dict(albedo=image(albedo), normal=relief(normals)))
            write_mesh(stage, f"/World/Shirt/{name}", p[ids], local.reshape(-1, 3), uv=st[name][ids], material=knit)
            self.shirt.append((f"/World/Shirt/{name}", ids))

    def _robot(self, stage, parts):
        """White FR3 links with their dark joint covers and grey rings, as the meshes are coloured (no lettering); the
        Sharpa hands' light shells over dark joint blocks, black elastomer pads: used, not new."""
        roughness, colour = props.shell_wear(self.work)

        def paint(name, tint, tile, **more):                     # projected in object space, the meshes carry no UVs
            return props.omni_pbr(stage, name, diffuse_texture=colour, reflectionroughness_texture=roughness, diffuse_tint=tint,
                                  reflection_roughness_texture_influence=1.0, project_uvw=True, world_or_object=False,
                                  texture_scale=(1.0 / tile, 1.0 / tile), **more)

        white = paint("FR3_white", (0.74, 0.735, 0.715), 0.42)
        grey = paint("FR3_grey", (0.46, 0.46, 0.455), 0.42)
        dark = paint("FR3_dark", (0.13, 0.13, 0.135), 0.42)
        carrier = paint("Carrier", (0.27, 0.265, 0.26), 0.5)
        shell = paint("Hand_shell", (0.66, 0.67, 0.675), 0.16)
        joint = paint("Hand_joint", (0.21, 0.212, 0.22), 0.16, metallic_constant=0.6)
        rubber = _material(stage, "Hand_rubber", color=(0.085, 0.085, 0.09), roughness=0.78)
        self.links = []
        for part in parts:
            name, v, f = part.name, np.asarray(part.vertices, float), np.asarray(part.faces)
            c = props.unprinted(v, f, np.asarray(part.vertex_colors, float)[:, :3][f].mean(axis=1))      # per face
            if "elastomer" in name or (c[0, 1] > 0.9 and c[0, 0] < 0.3):
                zones = ((rubber, np.ones(len(f), bool)),)
            elif "_sharpa/" in name:
                frame = "wrist" in name or "MCP_VL" in name or ("/geom_" in name and "/geom_000" not in name)
                under = np.ones(len(f), bool) if frame else props.covered(v, f)
                zones = (shell, ~under), (joint, under)
            elif "dual_arm_base" in name:
                zones = ((carrier, np.ones(len(f), bool)),)
            else:
                tone, lamp = c.mean(axis=1), np.ptp(c, axis=1) > 0.2
                black, bright = (tone < 0.3) | lamp, (tone >= 0.8) & ~lamp
                zones = (dark, black), (grey, ~black & ~bright), (white, bright)
            path = "/World/Robot/" + name.replace("robot/", "").replace("/", "_")
            UsdGeom.Xform.Define(stage, path)
            normals = crease_normals(v, f, 32.0)
            for k, (material, mine) in enumerate(zones):
                if mine.any():
                    ids, local = np.unique(f[mine], return_inverse=True)
                    write_mesh(stage, f"{path}/mesh{k}", v[ids], local.reshape(-1, 3), normals[mine], material=material)
            self.links.append(path)

    def write_shot(self, path: Path, shot: dict, times, fps: float) -> None:
        """A take at ``times`` (s). ``shot``: position, target, focus (m), focal_length_mm, f_stop, its ``span`` (s) and
        ``to``, the position / target / focus it has moved to by then."""
        stage = new_stage(path, frames=len(times), fps=fps)
        stage.GetRootLayer().subLayerPaths = [str(self.set)]
        start, end = shot["span"]
        k = np.clip((np.asarray(times) - start) / (end - start), 0.0, 1.0)[:, None]
        eye, target, focus = ((1 - k) * shot[key] + k * shot["to"].get(key, shot[key]) for key in ("position", "target", "focus"))
        camera = film_camera(stage, "/World/ShotCamera", eye, target, focus, shot["focal_length_mm"], shot["f_stop"]).GetPrim()
        # scene-linear pictures, dark enough to keep the highlights, for film_finish.py
        camera.AddAppliedSchema("OmniRtxCameraExposureAPI_1")
        camera.CreateAttribute("exposure:time", Sdf.ValueTypeNames.Float, custom=False).Set(0.01)
        stage.OverridePrim("/Render/Camera").CreateAttribute(
            "omni:rtx:post:tonemap:operator", Sdf.ValueTypeNames.Token, custom=False).Set("none")
        for i, t in enumerate(times):
            self._pose(stage, t, i)
        poses = np.stack([self.record.poses(t) for t in times])
        for link, pose in zip(self.links, poses.swapaxes(0, 1)):
            moving = np.ptp(pose, axis=0).max() > 1e-6
            _xform_samples(stage, link, pose if moving else pose[:1], range(len(times)))
        stage.GetRootLayer().Save()

    def _pose(self, stage, t, frame):
        """The film, the waybill and the T-shirt at time ``t`` as time code ``frame``."""
        mesh = lambda path: UsdGeom.Mesh(stage.OverridePrim(path))
        points, normals, fringes = self.film.frame(t)
        label = self.label.frame(points[FRONT], normals[FRONT])
        sheets = [*zip(points, normals), *((p, _vertex_normals(p, f)) for (p, _), f in zip(fringes, self.fringe_faces)),
                  (label, _vertex_normals(label, self.label.faces))]
        for (over, under, half), (p, n) in zip(self.sheets, sheets):
            set_points(mesh(over), p + half * n, n, frame)
            set_points(mesh(under), p - half * n, -n, frame)
        for (over, under, _), (_, st) in zip(self.sheets[len(points):], fringes):
            for path in (over, under):
                stage.GetPrimAtPath(path).GetAttribute("primvars:st").Set(st.astype(np.float32), frame)
        shirt = self.record.points("shirt", t)
        centre, size = shirt.mean(axis=0), np.ptp(shirt, axis=0)
        shirt = centre + (shirt - centre) * np.maximum(size - 2 * SHIRT_INSET_M, 1e-3) / np.maximum(size, 1e-3)
        n = _vertex_normals(shirt, self.record.arrays["shirt_tris"])
        for path, ids in self.shirt:
            set_points(mesh(path), shirt[ids], n[ids], frame)
