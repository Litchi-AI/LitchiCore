"""Render-only USD layer for the recorded marker-board lesson."""

import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, UsdShade

from litchisim.render.ovrtx import film

from .._board_wipe.look import box_quads
from .surfaces import materials, texture, wood


def _camera(stage, name, seconds):
    # Cut during the unloaded vertical shifts. Focus stays at the writing face.
    wide = ((0.96, -2.4, 1.55), (-0.106, 0.0, 1.475), 34, 5.6)
    detail = ((1.18, -0.915, 1.94), (-0.205, 0.0, 1.652), 68, 6.3)
    medium = ((1.25, -1.34, 2.47), (-0.26, 0.0, 1.789), 57, 5.6)
    shots = [medium if t < 4.125 else detail if t < 9.4 else wide for t in seconds]
    eyes, aims, lenses, stops = zip(*shots)
    film.film_camera(stage, f"/World/{name}", eyes, aims, aims, lenses, stops)


def _lighting(stage):
    # A bank of windows on camera right, outside the mirror direction of the board.
    film.area_light(stage, "/Room/Side", (1.17, 1.69), (1.98, -1.26, 1.91),
                    (-0.4, -0.2, 1.42), 4500, (0.81, 0.91, 1.0))
    film.area_light(stage, "/Room/Pendant", (0.95, 0.26), (-1.08, -1.06, 2.58),
                    (-0.54, -0.19, 1.42), 5650, (1.0, 0.85, 0.69))
    film.area_light(stage, "/Room/Bounce", (0.65, 1.14), (-2.4, -0.53, 2.02),
                    (-0.2, -0.4, 1.46), 4850, (0.78, 0.9, 1.0))
    film.area_light(stage, "/Room/Ceiling", (1.5, 0.21), (-0.55, -2.25, 2.58),
                    (-0.1, -0.3, 1.4), 2300, (1, 0.96, 0.89))


def _box(stage, name, lo, hi, material):
    points, normals, uv = [], [], []
    for corners, normal, coords in box_quads(lo, hi):
        points.extend(corners)
        normals.extend([normal] * 4)
        st = np.array(coords)
        st -= st.min(axis=0)
        if name == "Shelf":
            st = st[:, ::-1]
        else:
            st /= np.maximum(st.max(axis=0), 1)
            st[:, 0] += lo[0] % 0.76 if name.startswith("Fin") else 0
        uv.extend(st)
    triangles = [(i, i + j, i + j + 1) for i in range(0, 24, 4) for j in (1, 2)]
    return film.write_mesh(stage, f"/Room/{name}", points, triangles, normals, uv, material)


def _room(stage, directory):
    def paint(name, color, roughness=0.65):
        mat = UsdShade.Material.Define(stage, f"/Room/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"/Room/Looks/{name}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    oak = paint("Oak", (0.33, 0.16, 0.07), 0.42)
    wood(stage, oak, directory)
    charcoal = paint("Acoustic", (0.052, 0.068, 0.075))
    paper = paint("Paper", (0.65, 0.63, 0.56))
    sage = paint("Sage", (0.23, 0.36, 0.34))
    _box(stage, "Soffit", (-2.5, -2.5, 2.70), (2.5, 0.022, 2.74), paper)
    _box(stage, "Carpet", (-2.5, -2.5, -0.04), (2.5, 0.022, 0.0), charcoal)
    _box(stage, "Joint", (-0.944, 0.020, 0.02), (-0.941, 0.022, 2.69), charcoal)
    _box(stage, "Backing", (0.94, 0.016, 0.02), (2.42, 0.022, 2.69), charcoal)
    for k in range(28):
        x = 0.945 + k * 0.052
        _box(stage, f"Fin{k}", (x, -0.014, 0.02), (x + 0.035, 0.016, 2.69), oak)
    _box(stage, "Shelf", (-1.9, -0.28, 1.07), (-1.00, 0.022, 1.099), oak)
    _noticeboard(stage, directory, paint)
    _shelf(stage, paint, paper, charcoal, sage)


def _noticeboard(stage, directory, paint):
    """An unbranded project schedule and a pair of notes on the existing cork."""
    page = Image.new("RGB", (768, 1086), (237, 236, 226))
    draw = ImageDraw.Draw(page)
    rng = np.random.default_rng(207)
    colors = [(34, 87, 90), (89, 148, 138), (216, 144, 71), (106, 143, 177)]
    draw.rectangle((42, 72, 388, 92), fill=colors[0])
    for k in range(6):
        draw.rectangle((42, 145 + 18 * k, 351 - int(rng.integers(55)), 150 + 18 * k), fill="#999895")
    for k in range(9):
        x = 406 + 34 * k
        draw.rectangle((x, 255 - int(rng.integers(30, 162)), x + 21, 255), fill=colors[k % 2])
    for k in range(15):
        y = 340 + 40 * k
        draw.line((42, y, 727, y), fill="#acaeab", width=2)
        draw.rectangle((42, y + 14, int(rng.integers(92, 227)), y + 21), fill="#878d8b")
        start = 255 + 24 * k
        draw.rectangle((start, y + 9, start + int(rng.integers(35, 120)), y + 27), fill=colors[(k // 4) % 4])
    path = directory / "schedule.png"
    page.save(path)
    chart = paint("Schedule", (0.8, 0.8, 0.8))
    texture(stage, chart, "diffuseColor", path)
    import trimesh

    pin = trimesh.creation.icosphere(subdivisions=2, radius=0.005)
    cap = paint("Pin", (0.45, 0.08, 0.015), 0.19)
    film.write_mesh(stage, "/Room/Tack", pin.vertices + [-1.218, -0.014, 1.927], pin.faces,
                    pin.vertex_normals, material=cap)
    cards = [(-1.222, 1.788, 0.210, 0.297, -0.032, chart),
             (-1.071, 1.636, 0.076, 0.076, 0.09, paint("Mint", (0.25, 0.49, 0.43))),
             (-1.063, 1.535, 0.075, 0.075, -0.055, paint("Honey", (0.90, 0.53, 0.13)))]
    for k, (x, z, w, h, a, mat) in enumerate(cards):
        p = []
        st = [(0, 0), (1, 0), (0, 1), (1, 1)]
        for u, v in st:
            dx, dz = (u - 0.5) * w, (v - 0.5) * h
            p.append((x + dx - a * dz, -0.0084 - (0.008 + u * 0.003) * (1 - v), z + dz + a * dx))
        film.write_mesh(stage, f"/Room/Plan{k}", p, [(0, 1, 2), (2, 1, 3)], uv=st, material=mat)


def _shelf(stage, paint, paper, charcoal, sage):
    clay = paint("Ceramic", (0.39, 0.42, 0.39), 0.23)
    for k, mat in enumerate((sage, charcoal, paper)):
        x = -1.84 + k * 0.059
        _box(stage, f"File{k}", (x, -0.25, 1.099), (x + 0.057, -0.024, 1.404), mat)
        _box(stage, f"Tab{k}", (x + 0.009, -0.2505, 1.227), (x + 0.048, -0.25, 1.338), paper)
    for k, mat in enumerate((paper, charcoal, sage)):
        h = 1.099 + k * 0.026
        left = -1.615 + 0.005 * k
        front = -0.235 + 0.011 * k
        _box(stage, f"Pages{k}", (left, front + 0.005, h + 0.002), (-1.382, -0.026, h + 0.023), paper)
        _box(stage, f"Spine{k}", (left, front, h + 0.002), (-1.382, front + 0.005, h + 0.023), mat)
        for j, (z0, z1) in enumerate(((0, 0.002), (0.023, 0.026))):
            _box(stage, f"Cover{k}_{j}", (left, front, h + z0), (-1.378, -0.024, h + z1), mat)

    import trimesh

    centre = np.array([-1.20, -0.16, 1.099])
    cup = trimesh.creation.revolve([(0, 0), (0.054, 0), (0.064, 0.011), (0.073, 0.128),
                                   (0.072, 0.132), (0.066, 0.132), (0.064, 0.116), (0, 0.116)], sections=48)
    film.write_mesh(stage, "/Room/Planter", cup.vertices + centre, cup.faces, cup.vertex_normals, material=clay)
    soil = trimesh.creation.cylinder(radius=0.063, height=0.006, sections=48)
    film.write_mesh(stage, "/Room/Soil", soil.vertices + centre + [0, 0, 0.119], soil.faces, material=charcoal)
    greens = [paint(f"Leaf{k}", color, 0.38) for k, color in enumerate(
        [(0.035, 0.112, 0.052), (0.067, 0.177, 0.079), (0.13, 0.225, 0.065)])]
    rng = np.random.default_rng(84)
    for k in range(27):
        a = 2.4 * k
        side = np.array([-np.sin(a), np.cos(a), 0])
        axis = np.array([np.cos(a), np.sin(a), 0])
        height = rng.uniform(0.12, 0.245) - k * 0.002
        width = rng.uniform(0.009, 0.021)
        radius = rng.uniform(0.023, 0.049) + k * 0.0024
        points, faces = [], []
        for j, t in enumerate(np.linspace(0, 1, 14)):
            stem = centre + axis * (radius * (0.23 + t ** 1.65)) + [0, 0, 0.122 + height * (t - k * t ** 3 / 43)]
            for u in (-1, 0, 1):
                span = width * (0.05 + np.sin(np.pi * t) ** 0.6)
                points.append(stem + span * (u * side + abs(u) * 0.36 * axis))
            if j:
                for i in (3 * j - 3, 3 * j - 2):
                    faces.extend([(i, i + 1, i + 3), (i + 3, i + 1, i + 4)])
        film.write_mesh(stage, f"/Room/Blade{k}", points, faces, material=greens[k % 3])


def environment(bundle, directory, frames, *, recorded_camera=False):
    """Layer only finishes, the room and cinematography over the solved animation."""
    from litchisim.render.ovrtx import load_bundle

    manifest, root = load_bundle(bundle)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "meeting.usdc"
    fps = manifest["fps"]
    stage = film.new_stage(path, fps=fps)
    if not recorded_camera:
        camera = next(c for c in manifest["cameras"] if c["name"] == manifest["default_camera"])
        _camera(stage, camera["prim_name"], np.array(frames) / fps)
    _lighting(stage)
    _room(stage, directory)
    materials(stage, directory, root, manifest["objects"])
    stage.GetRootLayer().Save()
    return path
