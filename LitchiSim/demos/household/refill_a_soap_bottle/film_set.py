"""The render-only washstand around the refill, written as a USD environment layer with its own lights.

World frame of the simulation: the counter top is z = 0, the tiled wall stands behind it at +y and the camera looks along
+y. Only what the camera sees, or sees reflected, is modelled. Nothing here is simulated and nothing moves.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import area_light, new_stage, omni_surface, write_mesh
from litchisim.render.ovrtx.solids import Part, grid_faces, lathe, merge, rounded_box, tube, unit

from .film_maps import COUNTER, GLAZE, LINEN, PLASTER, STEEL
from .film_parts import beads, rolled

WALL_Y = .366                               # the face of the recorded backsplash
ROOM = ((-1.45, 1.75), (-2.1, WALL_Y), (-.90, 1.55))
WINDOW = ((-1.45, .0), (.02, 1.30))         # opening in the left wall: extent along y, then in height
BASIN, TAP, SHELF_Z = (-.385, .100), (-.246, .285), .172
DAYLIGHT, SUN, WARM = (.84, .93, 1.), (1., .93, .82), (1., .78, .54)


def paint(colour, roughness, **more):
    """Colour and roughness are each a linear value or a texture."""
    return {"diffuse_reflection_weight": 1., "diffuse_reflection_color" + "_image" * isinstance(colour, Path): colour,
            "specular_reflection_roughness" + "_image" * isinstance(roughness, Path): roughness, **more}


def metal(colour, roughness, **more):
    return paint(colour, roughness, metalness=1., **more)


def clear(colour=(1., 1., 1.), depth=0., roughness=.0, ior=1.5, weight=1., **more):
    """A refracting solid that filters light to ``colour`` over ``depth`` metres; what ``weight`` leaves scatters back."""
    return {"diffuse_reflection_weight": 1., "enable_specular_transmission": True,
            "specular_transmission_weight" + "_image" * isinstance(weight, Path): weight,
            "specular_transmission_color": list(colour), "specular_transmission_scattering_depth": depth,
            "specular_reflection_roughness" + "_image" * isinstance(roughness, Path): roughness,
            "specular_reflection_ior": ior, **more}


def looks(maps):
    oak, glaze, linen, plaster = (maps[k] for k in ("counter", "glaze", "linen", "plaster"))
    return dict(
        oak=paint(oak["colour"], oak["rough"], geometry_normal_image=oak["normal"], specular_reflection_ior=1.48),
        tile=paint(glaze["colour"], glaze["rough"], geometry_normal_image=glaze["normal"], specular_reflection_ior=1.55),
        grout=paint([.42, .40, .36], .9),
        plaster=paint([.42, .40, .37], .85, geometry_normal_image=plaster["normal"]),
        floor=paint([.13, .105, .085], .5),
        clay=paint([.46, .34, .235], .8),
        ceramic=paint([.76, .75, .72], .13, specular_reflection_ior=1.52),
        steel=metal([.62, .59, .55], maps["steel"]["rough"]),
        linen=paint(linen["colour"], .92, geometry_normal_image=linen["normal"], specular_reflection_weight=.3),
        water=clear(ior=1.33),
        frame=paint([.55, .54, .52], .45),
        shade=paint([.045, .045, .043], .45))


REPEAT = dict(oak=COUNTER, tile=GLAZE, grout=1., plaster=PLASTER, steel=STEEL, linen=LINEN)


def box(lo, hi, radius=.002):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return rounded_box(hi - lo, (lo + hi) / 2, radius)


def worktop():
    """The recorded counter's slab; staves run along x and wrap over the front edge."""
    slab = box((-.56, -.345, -.030), (.56, .335, 0.), .0025)
    return slab._replace(uv=np.c_[slab.v[:, 0] + .56, slab.v[:, 1] + .345 + slab.v[:, 2] * (slab.v[:, 1] < 0)])


def tiles(x0, x1, z0, z1, size=(.132, .066), gap=.0026):
    """Hand-set glazed bricks in running bond, each slightly out of plane and off its neighbours' tone."""
    rng = np.random.default_rng(3)
    r = .0024

    def ticks(half):
        return np.r_[-half, -half + r * .35, -half + r, np.linspace(-half + .012, half - .012, 4), half - r, half - r * .35, half]
    w, h = ((s - gap) / 2 for s in size)
    X, Z = np.meshgrid(ticks(w), ticks(h))
    edge = np.minimum(w - np.abs(X), h - np.abs(Z))
    inside = np.clip((r - edge) / r, 0, 1)
    drop = r * (1 - np.sqrt(1 - .96 * inside ** 2)) + .0005 * ((X / w) ** 2 + (Z / h) ** 2)
    slope = [np.where(half - np.abs(a) < r, np.sign(a) * inside, .001 * a / half ** 2) for a, half in ((X, w), (Z, h))]
    n = unit(np.dstack([slope[0], -np.sqrt(1 - .96 * inside ** 2), slope[1]]))
    brick = Part(np.dstack([X, drop, Z]).reshape(-1, 3), grid_faces(*X.shape), n.reshape(-1, 3), np.c_[X.ravel(), Z.ravel()])
    parts = []
    for row, z in enumerate(np.arange(z0 + size[1] / 2, z1, size[1])):
        for x in np.arange(x0 + size[0] / 2 * (1 + row % 2), x1, size[0]):
            lean = rng.normal(size=2) * .0040
            turn = Rotation.from_rotvec([lean[0], 0., lean[1]]).as_matrix()
            at = (x + rng.normal() * .0004, WALL_Y + rng.normal() * .0004, z + rng.normal() * .0003)
            parts.append(brick._replace(uv=brick.uv + rng.random(2) * GLAZE).moved(at, turn))
    return merge(parts)


def cloth(path, width, thick, rng, sag):
    """A soft sheet whose section follows ``path`` in (y, z), ``width`` wide along x and rounded at its hems."""
    side = unit(np.gradient(path, axis=0))[:, ::-1] * [1, -1]
    a = np.linspace(0, np.pi, 9)[1:-1]
    ahead, back = unit(path[-1] - path[-2]), unit(path[0] - path[1])
    out = np.vstack([side, np.outer(np.cos(a), side[-1]) + np.outer(np.sin(a), ahead), -side[::-1],
                     np.outer(-np.cos(a), side[0]) + np.outer(np.sin(a), back), side[:1]]) * thick / 2
    core = np.vstack([path, np.repeat(path[-1:], len(a), 0), path[::-1], np.repeat(path[:1], len(a) + 1, 0)])
    bend = np.sin(np.linspace(0, np.pi / 2, 6)[:-1])            # the hem's round edge, from its tip inwards
    hem = thick / 2 * (1 - np.sqrt(1 - bend ** 2))
    x = np.r_[hem - width / 2, np.linspace(thick / 2 - width / 2, width / 2 - thick / 2, 40), width / 2 - hem[::-1]]
    full = np.r_[bend, np.ones(40), bend[::-1]]
    drift = gaussian_filter1d(rng.normal(size=(2, len(x))), 6, axis=1)
    drift *= sag / np.abs(drift).max()
    rim = core + full[:, None, None] * out
    v = np.empty((len(x), len(core), 3))
    v[..., 0] = x[:, None]
    v[..., 1] = rim[..., 0] + drift[0][:, None]
    v[..., 2] = np.maximum(rim[..., 1] + drift[1][:, None] * core[:, 1] / core[:, 1].max(), .0002)
    n = unit(np.cross(np.gradient(v, axis=1), np.gradient(v, axis=0)))
    f = grid_faces(*v.shape[:2])
    if n.reshape(-1, 3)[v[..., 2].argmax(), 2] < 0:
        f, n = f[:, ::-1], -n
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(core + out, axis=0), axis=1))]
    uv = np.dstack(np.broadcast_arrays(x[:, None], length))
    strip = np.arange(len(path) - 1)
    under = 2 * len(path) + len(a) - 1 - np.arange(len(path))   # the point below each point of the sheet's first face
    side = np.vstack([np.c_[strip, strip + 1, under[1:]], np.c_[strip, under[1:], under[:-1]]])
    ends = [Part(v[end], side, np.tile([way, 0., 0.], (len(core), 1)), v[end][:, 1:]) for end, way in ((0, -1.), (-1, 1.))]
    return merge([Part(v.reshape(-1, 3), f, n.reshape(-1, 3), uv.reshape(-1, 2)), *ends])


def folded(width, depth, layers, thick, seed):
    """A towel folded back and forth: one sheet whose section snakes through the stack, front folds towards -y."""
    pitch, half = thick * 1.04, depth / 2
    path = []
    for k in range(layers):
        z, way = pitch * (k + .5), 1 if k % 2 else -1
        path.append(np.c_[np.linspace(-way * half, way * half, 24), np.full(24, z)])
        if k + 1 < layers:
            a = np.linspace(-np.pi / 2, np.pi / 2, 12)[1:-1]
            path.append(np.c_[way * (half + pitch / 2 * np.cos(a)), z + pitch / 2 * (1 + np.sin(a))])
    return cloth(np.vstack(path), width, thick, np.random.default_rng(seed), .0016)


def coiled(length, radius, thick, seed):
    """A towel rolled up along x, its loose edge tucked under on the +y side."""
    pitch = thick * 1.05
    turns = (radius - thick) / pitch
    a = np.linspace(0, 2 * np.pi * turns, int(turns * 36))
    r = thick / 2 + pitch * a / (2 * np.pi)
    a = a - a[-1] - .9
    z = r * np.sin(a)
    return cloth(np.c_[r * np.cos(a), z - z.min() + thick / 2], length, thick, np.random.default_rng(seed), .0010)


def dress(add):
    """Counter, wall and what stands on them."""
    x, y, z = ROOM
    add("counter", worktop(), "oak")
    add("upstand", box((-.56, .3352, -.030), (.56, WALL_Y + .004, .016)), "ceramic")
    add("cabinet", box((-.54, -.32, z[0]), (.54, WALL_Y, -.0302)), "oak")
    add("grout", box((x[0], WALL_Y + .0028, z[0]), (x[1], WALL_Y + .1, .92), .0005), "grout")
    add("tiles", tiles(x[0], x[1], .0172, .90), "tile")
    add("wall_upper", box((x[0], WALL_Y, .92), (x[1], WALL_Y + .1, z[1]), .0005), "plaster")

    r, h = .160, .112
    bowl = rolled([(0, .0), (.062, .0), (.074, .006), (r - .006, h - .010), (r, h), (r - .008, h), (r - .016, h - .012), (.066, .016), (0, .013)],
                  [0, .002, .03, .03, .003, .003, .03, .03, 0])
    add("basin", lathe(bowl, 160, 60.).moved((*BASIN, .0002)), "ceramic")
    drain = rolled([(0, .0), (.022, .0), (.022, .0035), (.013, .0035), (.011, .002), (0, .0018)], [0, 0, .001, .001, 0, 0])
    add("drain", lathe(drain, 64).moved((*BASIN, .0135)), "steel")

    a = np.linspace(0, np.pi, 40)
    aim = unit(np.subtract(BASIN, TAP))
    reach = np.r_[np.zeros(20), .060 * (1 - np.cos(a[1:])), np.full(8, .120)]
    rise = np.r_[np.linspace(.004, .235, 20), .235 + .060 * np.sin(a[1:]), np.linspace(.231, .205, 8)]
    add("tap", tube(np.c_[TAP[0] + aim[0] * reach, TAP[1] + aim[1] * reach, rise], .0098, 40), "steel")
    base = rolled([(0, 0), (.0215, 0), (.0215, .006), (.0165, .009), (.0165, .052), (.0125, .058), (0, .058)], [0, .0006, .002, .002, .003, .002, 0])
    add("tap_base", lathe(base, 72).moved((*TAP, .0001)), "steel")
    add("lever", tube([[TAP[0] + .012, TAP[1], .038], [TAP[0] + .030, TAP[1] - .004, .041], [TAP[0] + .058, TAP[1] - .012, .052]],
                      [.0062, .0050, .0044], 24), "steel")

    turn = Rotation.from_euler("z", -.10).as_matrix()
    for k, (width, depth, layers) in enumerate(((.205, .135, 4), (.196, .128, 4), (.200, .130, 3))):
        lift = .0004 + sum((.0416, .0416)[:k])
        add(f"towel_{k}", folded(width, depth, layers, .0098, 20 + k).moved((.344 + .003 * k, .240 + .002 * k, lift), turn), "linen")

    add("shelf", box((.165, .250, SHELF_Z), (.62, WALL_Y - .0012, SHELF_Z + .018), .0025), "oak")
    for k, at in enumerate((.300, .555)):
        add(f"bracket_{k}", merge([box((at - .009, WALL_Y - .0045, SHELF_Z - .085), (at + .009, WALL_Y + .0008, SHELF_Z), .0008),
                                   box((at - .009, .262, SHELF_Z - .0045), (at + .009, WALL_Y, SHELF_Z), .0008)]), "shade")
    cup = rolled([(.0318, .0150), (.0332, .0150), (.0362, .092), (.0336, .092), (.0300, .020), (0, .018)], [0, .0008, .0013, .0013, .003, 0])
    bare = rolled([(0, 0), (.0290, 0), (.0322, .004), (.0327, .0156), (.0310, .0156)], [0, .001, .003, .0004, 0])
    for name, outline, look in (("cup", cup, "ceramic"), ("cup_foot", bare, "clay")):
        add(name, lathe(outline, 96).moved((.226, .312, SHELF_Z + .0182)), look)
    for k, (at, lean) in enumerate(((.325, .06), (.396, -.03))):
        across = Rotation.from_euler("z", np.pi / 2 + lean).as_matrix()
        add(f"rolled_towel_{k}", coiled(.104, .0335, .0062, 30 + k).moved((at, .306, SHELF_Z + .0181), across), "linen")

    rng = np.random.default_rng(9)
    spots = [(-.212, .030), (-.196, .016), (-.205, .052), (-.183, .041), (-.221, -.004), (-.176, .012), (-.190, .071), (-.232, .018)]
    add("drops", beads(np.array(spots) + rng.normal(size=(8, 2)) * .003, np.array([.0052, .0021, .0034, .0044, .0016, .0027, .0019, .0036])), "water")


def room(add):
    """Closed walls, so that daylight enters by the window alone and shiny things have something to mirror."""
    x, y, z = ROOM
    add("floor", box((x[0], y[0], z[0] - .05), (x[1], y[1], z[0])), "floor")
    add("ceiling", box((x[0], y[0], z[1]), (x[1], y[1], z[1] + .05)), "plaster")
    add("right_wall", box((x[1], y[0], z[0]), (x[1] + .05, y[1], z[1])), "plaster")
    add("front_wall", box((x[0], y[0] - .05, z[0]), (x[1], y[0], z[1])), "plaster")
    add("door", box((.55, y[0] - .01, z[0]), (1.35, y[0] + .03, 1.12), .004), "shade")
    (y0, y1), (z0, z1) = WINDOW
    for k, (a0, a1, b0, b1) in enumerate(((y[0], y[1], z[0], z0), (y[0], y[1], z1, z[1]), (y[0], y0, z0, z1), (y1, y[1], z0, z1))):
        add(f"left_wall_{k}", box((x[0] - .05, a0, b0), (x[0], a1, b1)), "plaster")
    for k, at in enumerate(np.linspace(y0, y1, 4)):
        add(f"mullion_{k}", box((x[0], at - .020, z0), (x[0] + .05, at + .020, z1)), "frame")
    for k, at in enumerate((z0, .86, z1)):
        add(f"transom_{k}", box((x[0], y0, at - .020), (x[0] + .05, y1, at + .020)), "frame")
    add("lamp_bar", box((-.36, .285, .652), (.40, .345, .690), .006), "shade")
    add("lamp_arm", box((.00, .330, .660), (.04, WALL_Y, .682), .002), "shade")


def light(stage):
    """Soft sky light from the left window, a small roof light above the wall as the key, and the warm bar lamp on the tiles."""
    (y0, y1), (z0, z1) = WINDOW
    centre = np.array([ROOM[0][0] + .004, (y0 + y1) / 2, (z0 + z1) / 2])
    area_light(stage, "/World/Lights/Window", (y1 - y0, z1 - z0), centre, centre + [1., 0., 0.], 5600., DAYLIGHT)
    area_light(stage, "/World/Lights/Roof", (.28, .28), (-.62, .26, 1.32), (.02, .0, .06), 105000., SUN)
    area_light(stage, "/World/Lights/Bar", (.70, .036), (.02, .315, .650), (.02, .16, 0.), 13000., WARM, up=(0., 1., 0.))


def build(path, maps):
    """Write the environment layer to ``path``; ``maps`` are given relative to it."""
    stage = new_stage(path)
    materials = {name: omni_surface(stage, f"/World/SetLooks/{name}", **inputs) for name, inputs in looks(maps).items()}

    def add(name, part, look):
        write_mesh(stage, f"/World/Set/{name}", *part, materials[look], tile=REPEAT.get(look, 1.))
    dress(add)
    room(add)
    light(stage)
    stage.GetRootLayer().Save()
    return path
