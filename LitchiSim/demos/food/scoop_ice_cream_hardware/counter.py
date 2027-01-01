"""Render-only ice-cream counter around the default tray scene: set, finishes, lights and film view.

The recorded tray, spoon, arms, cup and particles keep their geometry and poses. The slotted bench is drawn
as a freezer worktop at the same height, and every added prop stays outside the volume swept by the arms.
"""

from pathlib import Path
from shutil import copyfile

import numpy as np
import trimesh
from pxr import Sdf, Usd, UsdGeom

from litchisim.render.ovrtx.film import area_light, film_camera, omni_surface, set_points, write_mesh
from litchisim.render.ovrtx.solids import Part, creased, height_field, lathe, merge, rounded_box, smoothstep, tube

from . import textures as tx
from .geometry import pan_mesh
from .workcell import static_parts, tool_parts

ROOT = Path(__file__).resolve().parents[3]
ROBOT_MESHES = ROOT / "data/runtime/robots/franka_panda/meshes/visual"
SKY = ROOT / "data/runtime/sets/home_rooms/hdri/residential_garden_2k.hdr"
FLAVOURS = {
    "Chocolate": (0.105, 0.043, 0.021),
    "Strawberry": (0.70, 0.235, 0.235),
    "Pistachio": (0.40, 0.47, 0.19),
    "Hazelnut": (0.45, 0.27, 0.135),
    "Mango": (0.85, 0.47, 0.085),
    "Blueberry": (0.23, 0.115, 0.27),
}
WALL = -0.350
FILM_VIEW = dict(
    eye=(0.935, -0.165, 0.345), target=(0.445, 0.034, 0.088), focus=(0.484, 0.0, 0.075), lens=38.0, stop=5.6
)


class Looks(dict):
    """Materials paired with the width of one texture tile."""

    def __init__(self, stage):
        def tex(name):
            return Path("textures") / (name + ".png")

        def add(name, tile=1.0, **inputs):
            self[name] = omni_surface(stage, "/World/Looks/" + name, **inputs), tile

        def metal(name, tile, maps, **inputs):
            images = dict(
                diffuse_reflection_color_image=tex(maps + "_color"),
                specular_reflection_roughness_image=tex(maps + "_roughness"),
                geometry_normal_image=tex(maps + "_normal"),
            )
            add(name, tile, metalness=1.0, specular_reflection_weight=1.0, **images, **inputs)

        metal("worktop", tx.STEEL_TILE, "steel", specular_reflection_anisotropy=0.55)
        rime = dict(metalness_image=tex("frost_metalness"), specular_reflection_anisotropy=0.35)
        metal("pan", tx.FROST_TILE, "frost", **rime)
        plain = dict(metalness=1.0, specular_reflection_weight=1.0)
        add("spoon", diffuse_reflection_color=(0.66, 0.655, 0.64), specular_reflection_roughness=0.13, **plain)
        add("dark_steel", diffuse_reflection_color=(0.30, 0.31, 0.32), specular_reflection_roughness=0.36, **plain)
        add(
            "board",
            tx.BOARD_CANVAS,
            diffuse_reflection_color_image=tex("board_color"),
            specular_reflection_roughness_image=tex("board_roughness"),
            geometry_normal_image=tex("board_normal"),
            specular_reflection_weight=0.55,
        )
        add(
            "cup",
            tx.PAPER_TILE,
            diffuse_reflection_color_image=tex("paper_color"),
            geometry_normal_image=tex("paper_normal"),
            specular_reflection_weight=0.45,
            specular_reflection_roughness=0.46,
        )
        lacquer = dict(
            specular_reflection_roughness_image=tex("shell_roughness"),
            geometry_normal_image=tex("shell_normal"),
        )
        add("shell_white", tx.SHELL_TILE, diffuse_reflection_color=(0.60, 0.605, 0.60), **lacquer)
        add("shell_grey", tx.SHELL_TILE, diffuse_reflection_color=(0.50, 0.515, 0.525), **lacquer)
        add("shell_dark", tx.SHELL_TILE, diffuse_reflection_color=(0.035, 0.037, 0.040), **lacquer)
        add("shell_blue", tx.SHELL_TILE, diffuse_reflection_color=(0.012, 0.16, 0.36), **lacquer)
        add(
            "rubber",
            tx.PAPER_TILE,
            diffuse_reflection_color=(0.030, 0.031, 0.033),
            specular_reflection_roughness=0.62,
            specular_reflection_weight=0.6,
            geometry_normal_image=tex("paper_normal"),
        )
        add(
            "vanilla",
            tx.ICE_TILE,
            diffuse_reflection_color_image=tex("ice_color"),
            diffuse_reflection_roughness=0.7,
            specular_reflection_roughness_image=tex("ice_roughness"),
            specular_reflection_weight=0.8,
            geometry_normal_image=tex("ice_normal"),
            subsurface_weight=0.42,
            subsurface_transmission_color=(1.0, 0.92, 0.78),
            subsurface_scattering_color=(0.995, 0.955, 0.87),
            subsurface_scale=0.0026,
        )
        for name in FLAVOURS:
            add(
                name.lower(),
                tx.ICE_TILE,
                diffuse_reflection_color_image=tex(name.lower() + "_color"),
                diffuse_reflection_roughness=0.6,
                specular_reflection_roughness=0.38,
                specular_reflection_weight=0.75,
                geometry_normal_image=tex("ice_normal"),
            )
            add("label_" + name.lower(), diffuse_reflection_color_image=tex(f"label_{name.lower()}_color"))
        for k, colour in enumerate(((0.60, 0.615, 0.575), (0.64, 0.65, 0.61), (0.555, 0.575, 0.54))):
            add(f"glaze_{k}", diffuse_reflection_color=colour, specular_reflection_roughness=0.13, coat_weight=0.6)
        for name, colour, rough in (
            ("grout", (0.17, 0.165, 0.15), 0.9),
            ("plaster", (0.56, 0.53, 0.48), 0.85),
            ("floor", (0.12, 0.115, 0.11), 0.5),
            ("oak", (0.32, 0.185, 0.085), 0.5),
            ("ceramic", (0.72, 0.69, 0.62), 0.22),
            ("caramel", (0.36, 0.13, 0.025), 0.28),
            ("berry", (0.28, 0.018, 0.035), 0.28),
        ):
            add(name, diffuse_reflection_color=colour, specular_reflection_roughness=rough)


def box(low, high, radius=0.002):
    low, high = np.asarray(low, float), np.asarray(high, float)
    return rounded_box(high - low, (low + high) / 2, radius)


def brushed(part, axis):
    """Project from the dominant face normal, with the brushing direction along world ``axis``."""
    a, b = (k for k in range(3) if k != axis)
    across = np.where(np.abs(part.n[:, a]) > np.abs(part.n[:, b]), part.v[:, b], part.v[:, a])
    return part._replace(uv=np.c_[part.v[:, axis], across])


def rim_length(xy, half, corner):
    """Arc length around the rounded rim below each point, and its distance outside the straight sides' core."""
    core = np.asarray(half) - corner
    x, y = np.abs(xy).T
    quarter = core[0] + core[1] + corner * np.pi / 2
    past = np.maximum(np.c_[x, y] - core, 0)
    turn = np.arctan2(past[:, 1], past[:, 0])
    on_end = (y < core[1]) & ((x > core[0]) | (core[0] - x < core[1] - y))
    s = np.where(on_end, y, core[1] + corner * turn + np.where(x < core[0], core[0] - x, 0))
    right, back = xy[:, 0] >= 0, xy[:, 1] >= 0
    s = np.where(back, np.where(right, s, 2 * quarter - s), np.where(right, 4 * quarter - s, 2 * quarter + s))
    return s, np.linalg.norm(past, axis=1), 4 * quarter


def pan_part(spec):
    """The tray solid with brushing along its walls and texture height measured up its profile."""
    part = creased(*(lambda m: (m.vertices, m.faces))(pan_mesh(spec)), angle=50)
    half, corner = np.array(spec["rim_half_extents"]), spec["corner"]
    u, outward, loop = rim_length(part.v[:, :2], half, corner)
    u = u.reshape(-1, 3)
    u += loop * (u.max(1, keepdims=True) - u > loop / 2)  # triangles across the start of the loop
    lip = np.where(part.v[:, 2] > spec["height"] - 0.003, outward - corner, 0)
    corners = part.v.reshape(-1, 3, 3)
    face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    away = (face[:, :2] * corners[:, :, :2].mean(1) / half**2).sum(1)
    steep = np.abs(face[:, 2]) < 0.7 * np.linalg.norm(face, axis=1)
    outside = np.repeat((away > 0) & steep, 3)
    return part._replace(uv=np.c_[u.ravel(), part.v[:, 2] + lip + outside * tx.FROST_TILE / 2])


def board_uv(part, low, high):
    """Atlas positions of ``textures.board``: every face samples the same solid grain."""
    p, n = part.v - low, np.abs(part.n)
    face = n.argmax(1)
    uv = p[:, :2].copy()
    side, end, far = face == 0, face == 1, p[:, 1] > (high - low)[1] / 2
    uv[side] = np.c_[np.where(p[side, 0] < 0.1, 0.218, 0.248) + p[side, 2], p[side, 1]]
    uv[end & ~far] = np.c_[p[:, 0], 0.371 + p[:, 2]][end & ~far]
    uv[end & far] = np.c_[0.290 + p[:, 2], p[:, 0]][end & far]
    return part._replace(uv=uv)


def gelato(half, seed):
    """A tub paddled into overlapping folds, heaped in the middle and below the rim at the walls."""
    rng = np.random.default_rng(seed)
    x, y = np.linspace(-half[0], half[0], 420), np.linspace(-half[1], half[1], 200)
    xx, yy = np.meshgrid(x, y)
    bend = tx.grain(xx.shape, (55, 75), seed) * 0.0085
    s = xx + 0.016 * np.sin(yy / half[1] * 1.6 + rng.uniform(0, 6)) - 0.22 * yy + bend
    pitch = rng.uniform(0.066, 0.086)
    phase = (s / pitch + rng.uniform()) % 1.0
    fold = np.where(phase < 0.68, np.sin(phase / 0.68 * np.pi / 2) ** 1.7, smoothstep((1 - phase) / 0.32))
    edge = np.clip(np.minimum((half[0] - abs(xx)) / 0.045, (half[1] - abs(yy)) / 0.034), 0, 1)
    edge = edge * (2 - edge)
    drag = tx.grain(xx.shape, (16, 18), seed + 1) * 0.0006 + tx.grain(xx.shape, (1.6, 2.4), seed + 2) * 0.00022
    return height_field(x, y, -0.026 + edge * (0.028 + 0.014 * fold + drag) + 0.004 * edge * yy / half[1])


def furnish(put):
    """Place the set with ``put(name, part, finish)``. Everything here is static and stands on something."""
    front, back, ends = (0.291, 1.22), (WALL, -0.112), (-1.25, 1.25)
    put("worktop", brushed(box((front[0], ends[0], -0.042), (front[1], ends[1], 0.0), 0.004), 1), "worktop")
    put("ledge", brushed(box((back[0], ends[0], -0.042), (back[1], ends[1], 0.0), 0.004), 1), "worktop")
    put("front_panel", brushed(box((1.17, ends[0], -0.88), (1.19, ends[1], -0.042)), 1), "worktop")
    put("upstand", brushed(box((WALL, ends[0], 0.0), (WALL + 0.014, ends[1], 0.075), 0.003), 1), "worktop")
    # A row of tubs hangs in the freezer opening between the worktop and the ledge.
    tub = dict(rim_half_extents=(0.186, 0.076), height=0.120, wall=0.002, taper=0.010, corner=0.020, flange=0.009)
    shell, names = pan_part(tub), list(FLAVOURS)
    bars, tubs = [], []
    for i in range(13):
        y = -1.075 + 0.1805 * i
        tubs.append(shell.moved((0.0895, y, -0.1195)))
        bar = box((back[1] - 0.004, y + 0.0862, -0.030), (front[0] + 0.004, y + 0.0943, -0.0012), 0.001)
        bars.append(brushed(bar, 0))
        name = names[(i + 1) % len(names)]
        put(f"tub_{i}", gelato((0.1815, 0.0715), 70 + i).moved((0.0895, y, -0.002)), name.lower())
        card = np.array([[0, -0.033, 0], [0, 0.033, 0], [0, 0.033, 0.038], [0, -0.033, 0.038]], float)
        tilt = np.array([[1, 0, -0.55], [0, 1, 0], [0.55, 0, 1]]) / np.array([1.1413, 1, 1.1413])
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        face = Part(card, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([1.0, 0, 0], (4, 1)), uv)
        put(f"card_{i}", face.moved((0.3012, y, 0.0065), tilt), "label_" + name.lower())
        plate = box((-0.0016, -0.035, 0.0), (-0.0003, 0.035, 0.040), 0.0005)
        foot = box((-0.012, -0.035, -0.001), (0.004, 0.035, 0.0012), 0.0005)
        stand = merge([plate, foot])
        bars.append(brushed(stand.moved((0.3012, y, 0.0062), tilt), 1))
        bars.append(brushed(box((0.293, y - 0.034, 0.0), (0.307, y + 0.034, 0.0075), 0.001), 1))
    put("tub_shells", merge(tubs), "pan")
    put("tub_bars", merge(bars), "worktop")
    # Splash wall of hand-set tiles, each a fraction of a degree off.
    rng = np.random.default_rng(3)
    pitch = 0.1035
    tiles = [[], [], []]
    for row in range(17):
        for col in range(38):
            turn = rng.normal(0, 0.0022, 2)
            r = np.array([[1, turn[0], turn[1]], [-turn[0], 1, 0], [-turn[1], 0, 1]])
            at = (WALL + 0.001, -1.9 + pitch * (col + 0.5 * (row % 2)), 0.126 + pitch * row)
            tiles[rng.integers(3)].append(rounded_box((0.008, 0.1005, 0.1005), radius=0.0016).moved(at, r))
    for k, group in enumerate(tiles):
        put(f"tiles_{k}", merge(group), f"glaze_{k}")
    put("grout", box((WALL - 0.03, -2.1, -0.9), (WALL + 0.0015, 2.2, 2.4)), "grout")
    # Oak shelf on steel brackets.
    put("shelf", box((WALL + 0.005, -0.75, 0.330), (WALL + 0.165, 1.02, 0.352), 0.003), "oak")
    brackets = []
    for y in (-0.62, 0.14, 0.90):
        brackets.append(box((WALL + 0.004, y - 0.012, 0.235), (WALL + 0.008, y + 0.012, 0.330), 0.001))
        brackets.append(tube([(WALL + 0.007, y, 0.243), (WALL + 0.150, y, 0.327)], 0.005))
    put("brackets", merge(brackets), "dark_steel")
    jar = lathe([(0, 0), (0.044, 0), (0.047, 0.004), (0.047, 0.088), (0.040, 0.100), (0.040, 0.112), (0, 0.112)])
    put("jars", merge([jar.moved((WALL + 0.085, y, 0.352)) for y in (-0.40, -0.27, 0.32, 0.45, 0.58)]), "ceramic")
    # Clean tubs, cups and sauces on the ledge.
    small = dict(rim_half_extents=(0.076, 0.110), height=0.064, wall=0.002, taper=0.009, corner=0.018, flange=0.009)
    spare = pan_part(small)
    nested = [spare.moved((-0.225, -0.020 + 0.0015 * (i % 3), 0.0105 * i)) for i in range(8)]
    put("spare_tubs", merge(nested), "worktop")
    cup = lathe([(0.0365, 0), (0.0375, 0.0012), (0.0365, 0.0024), (0.0255, 0.064), (0.0245, 0.0645), (0, 0.0625)])
    stacks = ((-0.225, 0.215, 9), (-0.250, 0.300, 6), (-0.172, 0.292, 4))
    stack = [cup.moved((x, y, 0.0085 * i)) for x, y, n in stacks for i in range(n)]
    put("spare_cups", merge(stack), "cup")
    bottle = [(0, 0), (0.026, 0), (0.028, 0.003), (0.028, 0.115), (0.022, 0.128), (0.015, 0.132)]
    nozzle = [(0.0155, 0.128), (0.0165, 0.129), (0.0165, 0.142), (0.006, 0.150), (0.0028, 0.185), (0.0, 0.1855)]
    for name, y in (("caramel", 0.432), ("berry", 0.502)):
        put(name + "_bottle", lathe(bottle).moved((-0.215, y, 0)), name)
        put(name + "_nozzle", lathe(nozzle).moved((-0.215, y, 0)), "ceramic")
    well = [(0, 0), (0.043, 0), (0.045, 0.002), (0.045, 0.118), (0.0465, 0.120)]
    well += [(0.044, 0.120), (0.043, 0.010), (0, 0.010)]
    put("dipper", brushed(lathe(well).moved((-0.215, 0.635, 0)), 2), "worktop")
    grips = []
    for turn, lean in ((0.4, 0.17), (2.3, 0.2), (4.2, 0.16)):
        d = np.array([np.cos(turn) * lean, np.sin(turn) * lean, 1.0])
        grips.append(tube(np.array([-0.215, 0.635, 0.013]) + np.linspace(0.0, 0.205, 12)[:, None] * d, 0.0058))
    put("dipper_grips", merge(grips), "spoon")
    put("socket", box((WALL + 0.004, 0.700, 0.100), (WALL + 0.013, 0.786, 0.186), 0.003), "ceramic")
    # Plinths carry the arm bases, which the recording places 25 mm above the worktop.
    for name, (x, y) in (("near", (0.895, -0.528)), ("far", (0.470, 0.722))):
        plinth = box((x - 0.150, y - 0.145, 0.0), (x + 0.150, y + 0.145, 0.025), 0.003)
        put(name + "_plinth", brushed(plinth, 1), "dark_steel")
    # The recorded cup stands 2 mm above the board, on this rubber coaster.
    coaster = lathe([(0, 0), (0.0332, 0), (0.0336, 0.0004), (0.0336, 0.0016), (0.0332, 0.002), (0, 0.002)])
    put("coaster", coaster.moved((0.480, 0.161, 0.022)), "rubber")
    # Plain room shell, seen in reflections only. The -y side is the shop window.
    put("floor", box((-0.4, -2.2, -0.93), (3.2, 2.3, -0.88)), "floor")
    put("ceiling", box((-0.4, -2.2, 2.40), (3.2, 2.3, 2.45)), "plaster")
    put("side_wall", box((-0.4, 2.2, -0.9), (3.2, 2.25, 2.4)), "plaster")
    put("rear_wall", box((3.1, -2.2, -0.9), (3.15, 2.3, 2.4)), "plaster")


def robot_groups(name):
    """Finish and face count of each shell in the arm's source mesh, in recorded face order."""
    link = name.split("panda_")[1].rsplit("_", 1)[0].replace("left", "").replace("right", "")
    path = ROBOT_MESHES / (link + ".obj")
    if not path.is_file():
        return None
    scene = trimesh.load(path, process=False)
    out = []
    for mesh in scene.geometry.values() if hasattr(scene, "geometry") else [scene]:
        c = np.asarray(mesh.visual.material.diffuse[:3], float) / 255
        blue, grey = c[2] - c[0] > 0.3, c.mean()
        look = "shell_blue" if blue else "shell_dark" if grey < 0.4 else "shell_white" if grey > 0.97 else "shell_grey"
        out.append((look, len(mesh.faces)))
    return out


def robot_shells(name, v, f):
    groups = robot_groups(name)
    if "finger" in name:
        groups = [("rubber", len(f))]
    elif groups is None or sum(n for _, n in groups) != len(f):
        groups = [("shell_white", len(f))]
    looks = np.repeat([look for look, _ in groups], [n for _, n in groups])
    for look in dict.fromkeys(looks):
        yield look, creased(v, f[looks == look], 32)


def dress(stage, cfg, models, meshes):
    """Author the set, the static tray scene, the spoon and the arms. Returns the ice-cream material."""
    folder = Path(stage.GetRootLayer().realPath).parent / "textures"
    tx.write_all(folder, FLAVOURS)
    looks = Looks(stage)

    def put(name, part, finish, parent="/World/Counter"):
        material, tile = looks[finish]
        write_mesh(stage, f"{parent}/{name}", *part, material, tile=tile)

    furnish(put)
    for name, mesh, finish in static_parts(cfg):
        if name.startswith(("aluminium_slat", "table_slot")):
            continue
        part = creased(mesh.vertices, mesh.faces, 40)
        if name == "stainless_pan":
            part, finish = pan_part(cfg["pan"]).moved(cfg["pan"]["position"]), "pan"
        elif name == "wooden_insert":
            part, finish = board_uv(part, *mesh.bounds), "board"
        else:
            finish = {"ivory": "cup", "rubber": "rubber", "metal_base": "worktop", "charcoal": "dark_steel"}[finish]
        put(name, part, finish, "/World")
    for name, mesh, _ in tool_parts(cfg):
        put(name, creased(mesh.vertices, mesh.faces, 40), "spoon", "/World/Utensil")
    for i, (name, _) in enumerate(models):
        for look, part in robot_shells(name, meshes[f"v{i}"], meshes[f"f{i}"]):
            put(look, part, look, f"/World/Arm_{i}")
    return looks["vanilla"]


def write_surface(stage, frames, material):
    """Time-sample ``(frame, (points, faces, normals, coordinates))`` as one mesh.

    The renderer asks for ``frame / fps`` seconds, which can round to just below the frame (123 at 30 fps).
    Its topology changes, so that lookup would hold the previous surface. Samples start slightly early instead.
    """
    from pxr import Vt

    look, tile = material
    mesh = None
    for frame, (v, f, n, uv) in frames:
        if mesh is None:
            mesh = write_mesh(stage, "/World/NativeMaterial", v, f, n, uv, look, tile=tile)
            st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
        at = frame - 0.001
        set_points(mesh, v, n, at)
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(len(f), 3), at)
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(f, np.int32).ravel()), at)
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv / tile, np.float32)), at)


def relative_assets(stage):
    """Anchor texture paths to their own layer, so an output folder can be moved as a whole."""
    for prim in stage.Traverse():
        for attribute in prim.GetAttributes():
            value = attribute.Get()
            if isinstance(value, Sdf.AssetPath) and value.path.startswith("textures/"):
                attribute.Set(Sdf.AssetPath("./" + value.path))


def film_view(stage, path):
    view = FILM_VIEW
    return film_camera(stage, path, view["eye"], view["target"], view["focus"], view["lens"], view["stop"])


def sky_texture(path):
    """Copy the workcell HDRI next to the light layer ``path`` and return its layer-relative name."""
    if SKY.stat().st_size < 2000:
        raise ValueError("hydrate the workcell HDRI using Git LFS")
    folder = path.parent / "textures"
    folder.mkdir(exist_ok=True)
    copyfile(SKY, folder / SKY.name)
    return f"./textures/{SKY.name}"


def light(path):
    """Shop-window daylight from the left, warm lamps above the tubs and under the shelf, and a dim room."""
    scene = Usd.Stage.CreateNew(str(path))
    sky = scene.DefinePrim("/Studio/Sky", "DomeLight")
    for name, kind, value in (
        ("inputs:intensity", "Float", 650.0),
        ("inputs:texture:file", "Asset", Sdf.AssetPath(sky_texture(path))),
        ("inputs:texture:format", "Token", "latlong"),
    ):
        sky.CreateAttribute(name, getattr(Sdf.ValueTypeNames, kind)).Set(value)
    for name, size, eye, target, power, colour in (
        ("Window", (1.5, 1.1), (-0.15, -1.55, 0.95), (0.46, 0.0, 0.06), 18500.0, (0.95, 0.975, 1.0)),
        ("Strip", (1.25, 0.07), (0.12, 0.05, 1.10), (0.45, 0.02, 0.0), 6000.0, (1.0, 0.90, 0.78)),
        ("Shelf", (1.55, 0.022), (WALL + 0.150, 0.13, 0.324), (0.46, 0.05, 0.05), 15000.0, (1.0, 0.89, 0.76)),
        ("Ceiling", (1.8, 1.8), (0.95, 0.20, 2.36), (0.95, 0.20, 0.0), 1000.0, (1.0, 0.96, 0.90)),
        ("Room", (1.4, 0.9), (2.1, 0.45, 1.25), (0.45, 0.05, 0.05), 800.0, (1.0, 0.95, 0.88)),
    ):
        up = (0, 0, 1) if name in ("Window", "Room") else (1, 0, 0)
        area_light(scene, "/Studio/" + name, size, eye, target, power, colour, up=up)
    scene.GetRootLayer().Save()


def keep_grain(path, samples):
    """Mix part of the unfiltered image back in, because the denoiser combs fine ice-cream grain into fibres.

    The share grows with the samples per pixel, so quick previews stay free of noise.
    """
    scene = Usd.Stage.Open(str(path))
    product = scene.OverridePrim("/Render/Camera")
    blend = product.CreateAttribute("omni:rtx:pt:denoising:blendFactor", Sdf.ValueTypeNames.Float, custom=False)
    blend.Set(0.7 * min(samples / 1024, 1.0))
    scene.GetRootLayer().Save()
