"""The render-only ice cream shop around the soft-serve machine, written as a USD environment layer.

World frame of the simulation: the robot faces +x, +y is its left, the counter top is z = 0. The machine stands on a
wooden counter against a glazed-tile wall with a shelf. To the right the wall ends and the shop opens up; behind the
camera the room continues to its front windows, which the machine's steel reflects. Only what the cameras see, or see
reflected, is modelled. Nothing here is simulated and nothing moves.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import area_light, look_at, matrix, new_stage, omni_surface, write_mesh
from litchisim.render.ovrtx.solids import Part, grid_faces, lathe, merge, tube, unit

from .appearance import cup_parts, turned
from .geometry import box, prism, rounded_rect
from .materials import TILE, shop_looks

SKY = Path(__file__).resolve().parents[3]/'data/runtime/sets/home_rooms/hdri/residential_garden_2k.hdr'
FLOOR, CEILING = -.90, 1.95
WALL_X, WALL_END = 1.135, -.40       # tiled wall plane and where it stops to the right
LEFT_Y, RIGHT_Y, BACK_X, FAR_X = 2.1, -3.2, -3.4, 5.4
# Windows: extent along the wall, then in height.
SIDE_WINDOW, FRONT_WINDOW, STREET_WINDOW = ((-1.2, 1.0), (.02, 1.60)), ((-1.5, 1.1), (0., 1.55)), ((-3.2, -.95), (.05, 1.45))
DAYLIGHT, WARM = (.86, .94, 1.), (1., .82, .62)
# Ceiling track lamps: place, the spot they aim at, and intensity.
TRACK = (((-1.1, .35), (.44, .02), 1.87e6), ((.35, .75), (.75, .35), .88e6), ((.45, -1.05), (.95, -.45), .88e6))
PENDANTS = ((2.3, -.95, .95), (3.2, -1.55, .95), (4.1, -2.15, .95))         # rims of the shades over the tables


def turn(angle):
    return Rotation.from_euler('z', angle).as_matrix()


def wall_tiles(y0, y1, z0, z1, pitch=.100, gap=.0026):
    """Individually set square tiles with pillowed faces, each slightly out of plane and off its neighbours' tone."""
    rng = np.random.default_rng(3)
    half, r = (pitch-gap)/2, .0022
    s = np.r_[-half, -half+r*.35, -half+r, np.linspace(-half+.012, half-.012, 3), half-r, half-r*.35, half]
    Y, Z = np.meshgrid(s, s)

    def rolled(a):      # sine of the rolled edge's slope towards its nearer side, plus the pillow
        return np.where(half-np.abs(a) < r, np.sign(a)*(1-(half-np.abs(a))/r), .0014*a/half**2)
    inside = np.clip((r-np.minimum(half-np.abs(Y), half-np.abs(Z)))/r, 0, 1)
    drop = r*(1-np.sqrt(1-inside**2))+.00035*((Y/half)**2+(Z/half)**2)
    v = np.dstack([drop, Y, Z]).reshape(-1, 3)
    n = np.dstack([-np.sqrt(np.maximum(1-inside**2, .04)), rolled(Y), rolled(Z)]).reshape(-1, 3)
    tile = Part(v, grid_faces(len(s), len(s))[:, ::-1], unit(n), v[:, 1:])
    parts = []
    for y in np.arange(y1-pitch/2, y0-pitch/2, -pitch):
        for z in np.arange(z0+pitch/2, z1+pitch/2, pitch):
            sideways, back = rng.normal(size=2)*.0045
            tilt = Rotation.from_rotvec([0., -back, sideways]).as_matrix()
            at = (WALL_X-.008+rng.normal()*.0004, y, z)
            parts.append(tile._replace(uv=tile.uv+rng.random(2)*TILE['tile']).moved(at, tilt))
    return merge(parts)


def waffle_cone(height=.135, radius=.027):
    """A rolled cone, apex at z = 0 and open rim at the top."""
    return lathe([(.002, 0.), (radius, height), (radius-.0016, height), (.001, .004)], 72)


def sprinkles(count, radius, top, rod, seed):
    """Short rods of ``rod`` = (radius, length) settled in a jar, populated only against the glass and on top."""
    rng = np.random.default_rng(seed)
    thick, length = rod
    piece = turned([(0., 0.), (thick, 0.), (thick, length), (0., length)], [0, .0009, .0009, 0], 8)
    parts = []
    for _ in range(count):
        z, a = .006+(top-.006)*rng.random(), rng.random()*2*np.pi
        r = radius*(np.sqrt(rng.random()) if z > top-.004 else 1-.10*rng.random())
        parts.append(piece.moved((r*np.cos(a), r*np.sin(a), z), Rotation.random(random_state=rng).as_matrix()))
    return parts


def jar(radius, height, wall=.0028):
    neck, body = radius*.80, radius
    return turned([(0., 0.), (body, 0.), (body, height*.80), (neck, height*.90), (neck, height), (neck-wall, height),
                   (neck-wall, height*.89), (body-wall, height*.79), (body-wall, wall*1.6), (0., wall*1.6)],
                  [0, .006, .012, .006, 0, 0, .006, .012, .006, 0], 96)


def dress(add, cup):
    """The counter, the tiled wall and everything that stands against it."""
    add('counter', box((.16, -1.25, -.040), (WALL_X+.002, LEFT_Y, 0.), .006), 'counter', .9)
    add('cabinet', box((.22, -1.20, FLOOR), (WALL_X, LEFT_Y, -.040)), 'oak')
    add('robot_stand', box((-.105, -.13, FLOOR), (.085, .13, -.004), .006), 'stand')
    add('robot_foot', box((-.24, -.26, FLOOR), (.20, .26, FLOOR+.022)), 'stand')    # dark in the sunlit floor's bounce
    add('upstand', box((WALL_X-.026, WALL_END, 0.), (WALL_X-.006, LEFT_Y, .022)), 'counter', .9)
    add('grout', box((WALL_X-.0045, WALL_END, 0.), (WALL_X+.10, LEFT_Y, 1.15)), 'grout')
    add('tiles', wall_tiles(WALL_END+.004, LEFT_Y, .002, 1.10), 'tile')
    add('wall_upper', box((WALL_X-.002, WALL_END, 1.10), (WALL_X+.10, LEFT_Y, CEILING)), 'plaster', 2.)
    add('wall_trim', box((WALL_X-.016, WALL_END-.022, 0.), (WALL_X+.112, WALL_END+.002, CEILING), .003), 'oak')

    shelf = .44
    add('shelf', box((WALL_X-.215, .36, shelf-.028), (WALL_X-.006, 1.15, shelf), .003), 'oak')
    add('bracket', tube([[WALL_X-.012, .45, shelf-.19], [WALL_X-.012, .45, shelf-.034], [WALL_X-.19, .45, shelf-.034]], .005, 20),
        'brass')
    for k, (x, y, count) in enumerate(((1.03, .46, 6), (1.035, .56, 4))):       # cups nested upside down
        for j in range(count):
            pose = turn(.7*j+k) @ np.diag([1., -1., -1.])
            for name, part, look in cup_parts(cup):
                add(f'cup_{k}_{j}_{name}', part.moved((x, y, shelf+cup['height']+.0012+j*.0105), pose), look)

    x, y = .93, -.33                                                            # cones in a wooden rack
    add('rack', prism(rounded_rect(.21, .105, .014), .088, .100, .003).moved((x, y, 0.), turn(np.pi/2)), 'oak')
    for i, (dx, dy) in enumerate(((-.040, -.090), (.040, -.090), (-.040, .090), (.040, .090))):
        add(f'rack_leg_{i}', box((x+dx-.006, y+dy-.006, 0.), (x+dx+.006, y+dy+.006, .089)), 'oak')
    rng = np.random.default_rng(41)
    for i, (dy, count) in enumerate(((-.066, 3), (0., 4), (.066, 3))):
        for j in range(count):
            east, north = rng.normal(size=2)*.035
            pose = Rotation.from_rotvec([-north, east, 0.]).as_matrix() @ turn(rng.random()*2*np.pi)
            cone = waffle_cone()
            cone = cone._replace(uv=cone.uv+rng.random(2)*TILE['waffle'])
            add(f'cone_{i}_{j}', cone.moved((x, y+dy, .010+j*.011), pose), 'waffle')

    radius, height, thin, thick = .045, .150, (.0012, .0060), (.0032, .0052)
    jars = ((.985, .50, .50, 1500, thin, ('candy_pink', 'candy_yellow', 'candy_blue', 'candy_white')),
            (.955, .63, .77, 1500, thin, ('chocolate',)), (.98, .76, .68, 420, thick, ('nut',)),
            (.94, -.52, .59, 420, thick, ('strawberry',)))
    lid = turned([(0., height-.004), (radius*.80-.004, height-.004), (radius*.80-.004, height+.001), (radius*.86, height+.001),
                  (radius*.86, height+.016), (0., height+.016)], [0, 0, 0, .002, .003, 0], 72)
    for k, (x, y, level, count, rod, colours) in enumerate(jars):
        at = (x, y, .0005)
        add(f'jar_{k}', jar(radius, height).moved(at), 'glass')
        add(f'jar_lid_{k}', lid.moved(at), 'oak', .5)
        pieces = sprinkles(count, radius-.0047, height*level, rod, 60+k)
        for i, colour in enumerate(colours):
            add(f'jar_fill_{k}_{i}', merge(pieces[i::len(colours)]).moved(at), colour)

    for k, (width, length, z) in enumerate(((.150, .105, 0.), (.146, .102, .0075), (.148, .100, .0148))):
        stack = box((-width/2, -length/2, z), (width/2, length/2, z+.0085), .0042)
        add(f'napkins_{k}', stack.moved((.74+.002*k, -.40, .0005), turn(.35)), 'napkin')


def around(width, window):
    """The rectangles (a0, a1, z0, z1) of a wall below, above and beside its window."""
    (a0, a1), ((w0, w1), (z0, z1)) = width, window
    return (a0, a1, FLOOR, z0), (a0, a1, z1, CEILING), (w1, a1, z0, z1), (a0, w0, z0, z1)


def room(add):
    """The rest of the shop: closed walls, so that all light enters by the windows, and tables far out of focus."""
    add('floor', box((BACK_X, RIGHT_Y, FLOOR-.05), (FAR_X, LEFT_Y, FLOOR)), 'floor', 2.)
    add('ceiling', box((BACK_X, RIGHT_Y, CEILING), (FAR_X, LEFT_Y, CEILING+.05)), 'plaster', 2.)
    add('right_wall', box((BACK_X, RIGHT_Y-.1, FLOOR), (FAR_X, RIGHT_Y, CEILING)), 'plaster', 2.)
    for k, (y0, y1, z0, z1) in enumerate(around((RIGHT_Y, LEFT_Y), STREET_WINDOW)[:3]):     # it reaches the right wall
        add(f'far_{k}', box((FAR_X, y0, z0), (FAR_X+.1, y1, z1)), 'plaster' if k else 'dark_green', 2.)
    for k, y in enumerate((RIGHT_Y+.02, -2.45, -1.70, -.97)):
        add(f'far_mullion_{k}', box((FAR_X-.05, y-.025, .05), (FAR_X+.05, y+.025, 1.45)), 'walnut')
    add('far_sill', box((FAR_X-.18, RIGHT_Y, .03), (FAR_X+.02, -.95, .07)), 'walnut')
    add('street', box((FAR_X+.6, RIGHT_Y-1., -.6), (FAR_X+.62, -.2, 2.2)), 'street')         # overexposed daylight
    (y0, y1), (z0, z1) = FRONT_WINDOW
    for k, (a0, a1, b0, b1) in enumerate(around((RIGHT_Y, LEFT_Y), FRONT_WINDOW)):
        add(f'back_{k}', box((BACK_X-.1, a0, b0), (BACK_X, a1, b1)), 'plaster' if k else 'dark_green', 2.)
    for k, y in enumerate(np.linspace(y0, y1, 4)):
        add(f'back_mullion_{k}', box((BACK_X+.03, y-.03, z0), (BACK_X+.09, y+.03, z1)), 'black')
    add('back_transom', box((BACK_X+.03, y0, z1-.42), (BACK_X+.09, y1, z1-.37)), 'black')
    (x0, x1), (z0, z1) = SIDE_WINDOW
    for k, (a0, a1, b0, b1) in enumerate(around((BACK_X, FAR_X), SIDE_WINDOW)):
        add(f'left_{k}', box((a0, LEFT_Y, b0), (a1, LEFT_Y+.1, b1)), 'plaster', 2.)
    for k, x in enumerate(np.linspace(x0, x1, 4)):
        add(f'left_mullion_{k}', box((x-.025, LEFT_Y-.06, z0), (x+.025, LEFT_Y, z1)), 'black')

    for k, (place, _, _) in enumerate(TRACK):                   # the lamp housings, which shade part of each lamp
        add(f'track_{k}', turned([(.062, 0.), (.062, .14), (0., .14)], [0, .006, 0]).moved((*place, CEILING-.138)), 'black')
    shade = turned([(.13, 0.), (.11, .09), (.03, .15), (.012, .16)], [0, .02, .02, 0], 64)
    s = np.linspace(-np.pi/2, np.pi/2, 17)
    bulb = lathe(np.c_[.045*np.cos(s), .045*np.sin(s)], 40)
    for k, at in enumerate(PENDANTS):
        add(f'shade_{k}', shade.moved(at), 'brass')
        add(f'bulb_{k}', bulb.moved(np.add(at, (0., 0., .035))), 'lamp')
        add(f'cord_{k}', tube([np.add(at, (0., 0., .155)), (*at[:2], CEILING)], .004, 10), 'black')
    top = turned([(0., -.18), (.33, -.18), (.33, -.152), (0., -.152)], [0, .006, .006, 0], 72)
    foot = turned([(.20, FLOOR), (.20, FLOOR+.015), (.028, FLOOR+.03), (.028, -.18)], [0, .004, .01, 0])
    seat = turned([(0., -.46), (.17, -.46), (.17, -.42), (0., -.42)], [0, .01, .012, 0])
    for k, (x, y) in enumerate(((2.6, -1.35), (3.9, -2.2), (3.4, -.55))):
        add(f'table_{k}', top.moved((x, y, 0.)), 'oak')
        add(f'table_foot_{k}', foot.moved((x, y, 0.)), 'black')
        for j, a in enumerate((.6, 2.9, 4.6)):
            at = np.array([x+.58*np.cos(a+k), y+.58*np.sin(a+k), 0.])
            add(f'stool_{k}_{j}', seat.moved(at), 'seat')
            for q, b in enumerate(np.arange(4)*np.pi/2+.4):
                out = np.array([np.cos(b), np.sin(b), 0.])
                add(f'stool_leg_{k}_{j}_{q}', tube([at+.11*out+[0., 0., -.46], at+.17*out+[0., 0., FLOOR]], .011), 'walnut')


def light(stage):
    """Daylight in three windows, low sun through the side window, and warm track spots aimed at the counter."""
    lights = '/World/Lights'

    def window(name, centre, inward, opening, intensity):
        (a0, a1), (z0, z1) = opening
        area_light(stage, f'{lights}/{name}', (a1-a0, z1-z0), centre, np.add(centre, inward), intensity, DAYLIGHT)

    def middle(span):
        return sum(span)/2
    window('Side', (middle(SIDE_WINDOW[0]), LEFT_Y-.005, middle(SIDE_WINDOW[1])), (0., -1., 0.), SIDE_WINDOW, 3400.)
    window('Front', (BACK_X+.005, middle(FRONT_WINDOW[0]), middle(FRONT_WINDOW[1])), (1., 0., 0.), FRONT_WINDOW, 1500.)
    window('Street', (FAR_X+.02, middle(STREET_WINDOW[0]), middle(STREET_WINDOW[1])), (-1., 0., 0.), STREET_WINDOW, 5500.)
    for k, (eye, target, strength) in enumerate(TRACK):
        area_light(stage, f'{lights}/Spot_{k}', (.11, .11), (*eye, CEILING-.14), (*target, .15), strength, WARM, up=(1., 0., 0.))
    for k, at in enumerate(PENDANTS):
        bulb = UsdLux.SphereLight.Define(stage, f'{lights}/Pendant_{k}')
        bulb.CreateRadiusAttr(.047)
        bulb.CreateIntensityAttr(12000.)
        bulb.CreateColorAttr(Gf.Vec3f(*WARM))
        UsdGeom.Xformable(bulb).AddTranslateOp().Set(Gf.Vec3d(*np.add(at, (0., 0., .035)).tolist()))
    sun = UsdLux.DistantLight.Define(stage, f'{lights}/Sun')
    sun.CreateIntensityAttr(10000.)
    sun.CreateAngleAttr(1.2)
    sun.CreateColorAttr(Gf.Vec3f(1., .90, .76))
    UsdGeom.Xformable(sun).AddTransformOp().Set(matrix(look_at((0., 0., 0.), (.35, -2.06, -1.28))))
    sky = UsdLux.DomeLight.Define(stage, f'{lights}/Sky')
    sky.CreateIntensityAttr(5000.)
    sky.CreateTextureFileAttr(Sdf.AssetPath(str(SKY)))
    sky.CreateTextureFormatAttr('latlong')


def build(path, maps, cup):
    """Write the environment layer to ``path``."""
    stage = new_stage(path)
    looks = {name: omni_surface(stage, f'/World/ShopLooks/{name}', **inputs) for name, inputs in shop_looks(maps).items()}

    def add(name, part, look, tile=1.):
        write_mesh(stage, f'/World/Shop/{name}', *part, looks[look], tile=TILE.get(look, tile))
    dress(add, cup)
    room(add)
    light(stage)
    stage.GetRootLayer().Save()
    return path
