"""A daylight potting corner, its lights and the film camera, layered above the solved USD stage."""

import numpy as np
from pxr import Gf, UsdLux, UsdShade

from demos.food.lemon_tea.maps import mix, step
from litchisim.core.demo_registry import repository_root
from litchisim.render.ovrtx.film import area_light, film_camera, new_stage, write_mesh
from litchisim.render.ovrtx.solids import crease_normals, lathe, merge, rounded_box, tube, unit

from .soil import BENCH, NEW_X, OLD_X
from .surfaces import bisque, dress, leaf, noise, oak

# Everything here stands behind y = 0.30. The arms and hands never pass y = 0.26.
LEAVES = repository_root() / "data/runtime/plants/potted_plant_02"
POT = np.array([(0.79, 0.04), (1.0, 1.09), (1.0, 1.17), (1.056, 1.18), (1.07, 1.14), (1.045, 1.08), (0.83, 0.0),
                (0.79, 0.04)])  # the planter outline of soil.py, per unit of rim radius


def _painted(finishes, name, base, under, seed):
    """Brushed paint, thin on the arrises and lifted along the grain."""
    shape, rng = (1024, 2048), np.random.default_rng(seed)
    wood, _, relief = oak(shape, 0.0007, 1, seed, seams=False)
    broad, mid, brush = noise(rng, shape, 90), noise(rng, shape, (9, 30)), noise(rng, shape, (0.9, 60))
    worn = step(0.5 * broad + 0.55 * mid + 0.3 * brush, 1.5, 2.3)
    color = np.ones((*shape, 3), np.float32) * base * (1 + 0.035 * broad + 0.028 * brush)[..., None]
    color = mix(color, wood * under, 0.75 * worn)
    return finishes.mapped(name, color, 0.60 + 0.03 * mid + 0.14 * worn, 0.02 * brush + 0.3 * relief - 0.05 * worn, 0.7)


def _foliage(root, height, count, seed):
    """Petioles and cupped blades around one crown; blades carry the photographed leaf."""
    rng = np.random.default_rng(seed)
    stems, blades = [], []
    grid = np.linspace(-1, 1, 15)
    a, b = np.meshgrid(grid, grid)
    disc = np.dstack([a * np.sqrt(1 - b * b / 2), b * np.sqrt(1 - a * a / 2)]).reshape(-1, 2)
    corner = np.arange(14)[:, None] * 15 + np.arange(14)
    faces = np.concatenate([np.c_[c, c + 1, c + 16, c, c + 16, c + 15].reshape(-1, 3) for c in corner])
    for i in range(count):
        turn = 2.4 * i + rng.uniform(-0.3, 0.3)
        out = np.array([np.cos(turn), np.sin(turn) * (1.0 if np.sin(turn) > 0 else 0.45), 0.0])  # trained off the bench
        rise = height * rng.uniform(0.55, 1.0)
        reach = height * rng.uniform(0.18, 0.46)
        t = np.linspace(0, 1, 9)[:, None]
        path = root + out * reach * t**1.7 + [0, 0, rise] * np.sin(t * np.pi / 2)
        stems.append(tube(path, np.linspace(0.0019, 0.0011, 9), 8))
        long, wide = height * rng.uniform(0.17, 0.24) * np.array([1.0, 0.52])
        side = np.cross([0, 0, 1.0], out)
        droop = unit(out + [0, 0, rng.uniform(-0.65, 0.15)])
        lift = np.cross(droop, side)
        x, y = disc[:, :1] + 0.92, disc[:, 1:]
        points = path[-1] + droop * long * x + side * wide * y + lift * long * (0.20 * y * y - 0.10 * x * x)
        blades.append((points, faces + 225 * i, disc * 0.5 + 0.5))
    return merge(stems), [np.concatenate(k) for k in zip(*blades)]


def _corner(stage, finishes, wide):
    looks = {name: UsdShade.Material.Get(stage, f"/World/Looks/{name}") for name in ("Bisque", "Moulded", "Mix0")}
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(POT, axis=0), axis=1))]
    looks["Limed"] = bisque(finishes, along * 60, "Limed", shape=(1024, 2304), seed=71, age=2.6)
    timber = finishes.mapped("Shelf", *_shelf_wood(), 0.35, specular_reflection_weight=0.5)
    wall = _painted(finishes, "WallPaint", [0.485, 0.545, 0.480], 0.95, 5)
    trim = _painted(finishes, "TrimPaint", [0.735, 0.720, 0.650], 1.0, 9)
    iron = finishes.plain("Iron", (0.045, 0.047, 0.045), 0.52, 0.8)
    steel = finishes.plain("Zinc", (0.50, 0.52, 0.53), 0.38, 1.0)
    foliage = leaf(finishes, "ShelfLeaf", LEAVES, "broad")
    young = finishes.plain("Petiole", (0.13, 0.22, 0.06), 0.5)
    rng = np.random.default_rng(14)

    def put(part, look, tile=1.0):
        put.count += 1
        write_mesh(stage, f"/World/Nursery/part_{put.count:03}", part.v, part.f, part.n, part.uv, look, tile=tile)

    put.count = 0

    def board(size, centre, look, tile, radius=0.0025):
        part = rounded_box(size, centre, radius)
        put(part._replace(uv=part.uv + rng.uniform(0, 1, 2)), look, tile)

    # Tongue-and-groove lining, a painted rail and one thick shelf on iron brackets.
    for i in range(-8, 9):
        board((0.1040, 0.014, 1.30), (i * 0.1055, 0.487, 0.62), wall, (1.4, 0.70), 0.0035)
    board((1.9, 0.018, 0.075), (0, 0.473, 0.082), trim, (1.4, 0.70), 0.004)
    board((1.42, 0.128, 0.022), (0.0, 0.409, 0.232), timber, (1.05, 0.525), 0.003)
    board((1.42, 0.016, 0.040), (0.0, 0.468, 0.201), timber, (1.05, 0.525), 0.002)
    for x in (-0.47, -0.02, 0.43):
        put(tube([(x, 0.470, 0.112), (x, 0.470, 0.214), (x, 0.360, 0.214)], 0.0042, 10), iron)
        put(tube([(x, 0.470, 0.128), (x, 0.440, 0.146), (x, 0.396, 0.212)], 0.0034, 10), iron)

    top = 0.2431

    def pot(x, y, radius, z=top, look="Bisque", turn=0.0):
        part = lathe(POT * radius, 72)
        height = part.v[:, 2] / radius
        rho = np.linalg.norm(part.v[:, :2], axis=1) / radius
        inside = rho < np.interp(height, [0.0, 1.17], [0.81, 1.02])
        v = np.where(inside, np.interp(height, POT[:3, 1], along[:3]), np.interp(-height, -POT[4:7, 1], along[4:7]))
        u = part.uv[:, 0] / (2 * np.pi * radius * POT[:, 0].max()) + turn
        put(part._replace(uv=np.c_[u, v / along[-1]]).moved((x, y, z)), looks[look])

    for x, y, radius, count, turn, look in ((-0.345, 0.405, 0.050, 4, 0.1, "Limed"), (0.205, 0.412, 0.046, 3, 0.6, "Bisque")):
        for k in range(count):
            pot(x + rng.normal(0, 0.0012), y, radius, top + 0.0155 * k * radius / 0.05, look, turn + 0.23 * k)
    for k in range(3):
        pot(-0.225, 0.415, 0.038, top + 0.012 * k, "Moulded", 0.3 * k)
    for x, y, radius, height, count, seed in ((-0.075, 0.405, 0.043, 0.165, 9, 4), (0.350, 0.405, 0.052, 0.21, 11, 8)):
        pot(x, y, radius, turn=0.37)
        put(lathe([(0, 0.99 * radius), (0.975 * radius, 0.96 * radius)][::-1], 48).moved((x, y, top)), looks["Mix0"], 0.03)
        stems, (points, faces, uv) = _foliage(np.array([x, y, top + 0.95 * radius]), height, count, seed)
        put(stems, young)
        put.count += 1
        write_mesh(stage, f"/World/Nursery/part_{put.count:03}", points, faces, crease_normals(points, faces, 80), uv, foliage)

    # Hand-tool hooks below the shelf rail, and a loose stack of saucers.
    for x in (-0.60, -0.545):
        put(tube([(x, 0.470, 0.190), (x, 0.452, 0.186), (x, 0.446, 0.196)], 0.0018, 8), steel)
    saucer = lathe([(0, 0.0032), (0.0335, 0.0032), (0.0385, 0.0125), (0.0412, 0.0125), (0.0360, 0), (0, 0)][::-1], 72)
    for k in range(4):
        look = looks["Limed" if k % 2 else "Bisque"]
        shift = (0.083 + rng.normal(0, 0.0014), 0.403 + rng.normal(0, 0.0014), top + 0.0056 * k)
        put(saucer._replace(uv=np.c_[saucer.uv[:, 0] / 0.26 + 0.31 * k, 0.33 + 0.10 * saucer.v[:, 2] / 0.0125]).moved(shift), look)
    if wide:  # the solved camera also sees past the lining
        plaster = finishes.plain("Plaster", (0.40, 0.42, 0.37), 0.85)
        put(rounded_box((9.0, 0.02, 4.2), (0, 0.506, 1.2), 0.002), plaster)


def _shelf_wood():
    color, rough, height = oak((1500, 3000), 0.00035, 2, 23, seams=False)
    return color * [0.80, 0.76, 0.72], rough + 0.06, height


def _camera(stage, manifest):
    """Three held views: the lift and carry, the raking finger, then the released plant."""
    frames = np.arange(manifest["frames"]) / manifest["fps"]
    wide = ((0.030, -0.74, 0.402), (-0.025, 0, 0.178), 47, 7.5)
    rake = ((0.270, -0.274, 0.438), (0.110, 0.004, 0.093), 64, 11)
    release = ((0.255, -0.525, 0.345), (0.034, 0, 0.133), 51, 7)
    shots = [wide if t < 3.36 else rake if t < 6.28 else release for t in frames]
    eyes, targets, lenses, stops = zip(*shots)
    camera = next(c for c in manifest["cameras"] if c["name"] == manifest["default_camera"])
    film_camera(stage, "/World/" + camera["prim_name"], eyes, targets, targets, lenses, stops)


def _daylight(stage, wide):
    """A low window on the working side, open sky, a cool pane at the back right and a soft work lamp."""
    dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
    dome.CreateIntensityAttr(190)
    dome.CreateColorAttr(Gf.Vec3f(0.84, 0.93, 1.0))
    target = np.array([(OLD_X + NEW_X) / 2, 0, BENCH + 0.06])
    window = target + 1.15 * np.array([-0.443, -0.567, 0.695])
    area_light(stage, "/World/Window", (0.30, 0.38), window, target, 52000, (1, 0.905, 0.775))
    # Hung parallel to the lining when that is in full view, so the pane draws no edge of light across the boards.
    pane = np.array([0.46, 0.32, 0.61])
    aim, power = (pane - [0, 1, 0], 4700) if wide else (target, 2100)
    area_light(stage, "/World/Clerestory", (0.72, 0.35), pane, aim, power, (0.86, 0.94, 1))
    # Over the shoulder of the raking view: the one direction that reaches the fingertip inside the pot.
    pot = np.array([NEW_X, 0, BENCH + 0.045])
    area_light(stage, "/World/WorkLamp", (0.40, 0.40), pot + [0.354, -0.612, 0.707], pot, 7800, (1, 0.945, 0.86))


def environment(out, root, manifest, reference_camera):
    layer = out / "potting.usdc"
    stage = new_stage(layer, frames=manifest["frames"], fps=manifest["fps"])
    if not reference_camera:
        _camera(stage, manifest)
    finishes = dress(stage, out / "maps", root, manifest, LEAVES)
    _corner(stage, finishes, reference_camera)
    _daylight(stage, reference_camera)
    stage.GetRootLayer().Save()
    return layer
