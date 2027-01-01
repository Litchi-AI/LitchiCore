"""The prep station: every static object, material and light around the cut. Distances are metres.

The steel table carries the board and the arm at their simulated heights and runs along a green tiled wall.
A shop window is to the right of the camera; a lamp strip under the wall shelf lights the tiles and the far edges.
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import area_light, look_at, new_stage, omni_surface, write_mesh
from litchisim.render.ovrtx.solids import creased, lathe, merge, rounded_box, tube

from . import textures
from .textures import srgb

TABLE = .003                # under the board and the robot base
FLOOR = TABLE-.87
WALL = -.93                 # face of the tiles
TABLE_X, TABLE_Y = (WALL+.012, .74), (-.80, 1.75)
SHELF = .50
DAY, WARM = (.92, .96, 1.), (1., .80, .57)


def turn(x=0., y=0., z=0.):
    """Rotation matrix for degrees about the fixed x, y and z axes, in that order."""
    return Rotation.from_euler('xyz', (x, y, z), degrees=True).as_matrix()


class Set:
    """The stage being written, with its lights and named finishes."""

    def __init__(self, folder, frames, fps):
        self.stage = new_stage(folder/'stage.usdc', frames=frames, fps=fps)
        self.lighting = new_stage(folder/'lights.usda')
        self.finishes = {}
        self.parts = 0

    def look(self, name, color=None, rough=.4, specular=.6, normal=None, tile=1., **extra):
        """Define a finish. Colour and roughness are values or maps; one map tile covers ``tile`` metres."""
        inputs = dict(diffuse_reflection_weight=1., specular_reflection_weight=specular, **extra)
        for key, value in (('diffuse_reflection_color', color), ('specular_reflection_roughness', rough),
                           ('geometry_normal', normal)):
            if value is not None:
                inputs[f'{key}_image' if isinstance(value, Path) else key] = value
        self.finishes[name] = omni_surface(self.stage, f'/World/Looks/{name}', **inputs), tile

    def add(self, finish, *parts, parent='/World/Station'):
        """Place solids that share a finish."""
        material, tile = self.finishes[finish]
        self.parts += 1
        return write_mesh(self.stage, f'{parent}/{finish}_{self.parts}', *merge(parts), material, tile=tile)

    def light(self, name, size, position, aim, intensity, color):
        area_light(self.lighting, f'/World/Lights/{name}', size, position, aim, intensity, color)

    def save(self):
        self.stage.Save()
        self.lighting.Save()


def define_finishes(scene, maps):
    look = scene.look
    look('steel', **textures.steel_maps(maps), specular=1., tile=.6, metalness=1., specular_reflection_anisotropy=.4)
    look('spun', (.52, .515, .50), .24, 1., metalness=1.)
    for k, color in enumerate(((58, 92, 76), (52, 84, 70), (66, 100, 83), (48, 79, 67))):
        look(f'tile{k}', srgb(*color), .11, .9)
    look('grout', srgb(158, 154, 142), .85, .2)
    look('plaster', srgb(176, 170, 156), .8, .2)
    look('floor', srgb(104, 92, 82), .45)
    look('cloth', **textures.cloth_maps(maps), rough=.9, specular=.15, tile=.20)
    look('paper', srgb(206, 186, 154), .75, .25)
    look('enamel', srgb(226, 223, 212), .13, .9)
    look('rim', srgb(36, 52, 84), .16, .9)
    look('walnut', srgb(74, 47, 33), .32)
    look('oak', srgb(150, 112, 74), .55, .4)
    look('garlic', srgb(228, 216, 198), .48, .45)
    look('salt', srgb(236, 234, 228), .7, .4)
    look('black', srgb(30, 30, 31), .42, .5)
    look('socket', srgb(214, 211, 202), .35)
    look('oil', srgb(70, 78, 20), .05, 1.)
    look('string', srgb(172, 146, 110), .9, .2)


def add_room(scene):
    """Floor, far walls and ceiling; they reach the picture only as light and reflections."""
    x0, x1, y0, y1, z0, z1 = WALL-.02, 2.6, -2.0, 2.9, FLOOR, 1.75
    x, y, z = (x0+x1)/2, (y0+y1)/2, (z0+z1)/2
    dx, dy, dz = x1-x0, y1-y0, z1-z0
    scene.add('plaster', rounded_box((.02, dy, dz), (x1, y, z)), rounded_box((dx, .02, dz), (x, y0, z)),
              rounded_box((dx, .02, dz), (x, y1, z)), rounded_box((dx, dy, .02), (x, y, z1)))
    scene.add('floor', rounded_box((dx, dy, .02), (x, y, z0-.01)))


def add_table(scene):
    """A folded steel worktop on legs, with an upstand that meets the tiles."""
    (x0, x1), (y0, y1) = TABLE_X, TABLE_Y
    x, y = (x0+x1)/2, (y0+y1)/2
    scene.add('steel', rounded_box((x1-x0, y1-y0, .040), (x, y, TABLE-.020), .004, 3),
              rounded_box((.016, y1-y0, .096), (x0+.008, y, TABLE+.047), .004, 3),
              rounded_box((x1-x0-.10, y1-y0-.10, .02), (x, y, FLOOR+.20), .003),
              *(rounded_box((.04, .04, TABLE-.04-FLOOR), (a, b, (TABLE-.04+FLOOR)/2), .003)
                for a in (x0+.06, x1-.06) for b in (y0+.06, y, y1-.06)))


def add_wall(scene):
    """Hand-set 150 x 75 mm glazed tiles; each leans a little, so each one catches the lamp differently."""
    rng = np.random.default_rng(3)
    wide, high, gap = .150, .075, .003
    courses = {k: [] for k in range(4)}
    for row in range(13):
        z = TABLE+.100+(row+.5)*(high+gap)
        for column in range(20):
            y = -1.10+(column+.5*(row % 2))*(wide+gap)
            lean = turn(y=rng.normal(0, .30), z=rng.normal(0, .30))
            tile = rounded_box((.008, wide, high), radius=.0022, steps=2)
            courses[rng.integers(4)].append(tile.moved((WALL-.004+rng.normal(0, .0003), y, z), lean))
    for k, tiles in courses.items():
        scene.add(f'tile{k}', *tiles)
    scene.add('grout', rounded_box((.02, 3.4, 1.12), (WALL-.0125, .45, TABLE+.56), .001))
    scene.add('plaster', rounded_box((.02, 5., 3.), (WALL-.024, .45, FLOOR+1.5), .001))


def add_shelf(scene):
    """An oak shelf on steel brackets screwed to the wall, and the lamp strip below it."""
    scene.add('oak', rounded_box((.24, 2.3, .028), (WALL+.122, .55, SHELF+.014), .003))
    for y in (-.35, .55, 1.45):
        scene.add('black', rounded_box((.20, .022, .005), (WALL+.102, y, SHELF-.0025), .001),
                  rounded_box((.005, .022, .15), (WALL+.0025, y, SHELF-.075), .001))
    scene.add('spun', rounded_box((.035, 1.9, .016), (WALL+.20, .60, SHELF-.008), .003))


def revolve(profile, sections=72, crease=40.):
    return lathe([(r, z) for r, z in profile], sections, crease)


def pan(length, width, depth):
    """A gastronorm pan: rounded steel walls with a flat rolled rim."""
    wall, rim = .0015, .012
    parts = [rounded_box((length, wall, depth), (0, s*width/2, depth/2), .0007) for s in (-1, 1)]
    parts += [rounded_box((wall, width, depth), (s*length/2, 0, depth/2), .0007) for s in (-1, 1)]
    parts += [rounded_box((length+2*rim, rim, .003), (0, s*(width+rim)/2, depth), .0014) for s in (-1, 1)]
    parts += [rounded_box((rim, width+2*rim, .003), (s*(length+rim)/2, 0, depth), .0014) for s in (-1, 1)]
    return parts+[rounded_box((length, width, .002), (0, 0, .001), .0008)]


def bulb(radius, seed):
    """A garlic bulb: cloves around a dry neck."""
    rng = np.random.default_rng(seed)
    a, t = np.meshgrid(np.linspace(0, 2*np.pi, 97), np.linspace(0, 1, 40))
    body = np.sin(np.pi*np.minimum(t*1.18, 1)**.8)**.62*(1-t)**.18
    neck = .16*(1-textures.step(.80, 1., t)*.4)
    r = radius*np.maximum(body*(1+.055*np.abs(np.sin(3.5*a+rng.uniform(0, 3)))), neck*(t > .5))
    v = np.dstack((r*np.cos(a), r*np.sin(a), radius*1.75*t)).reshape(-1, 3)
    i = (np.arange(39)[:, None]*97+np.arange(96)).ravel()
    return creased(v, np.r_[np.c_[i, i+1, i+98], np.c_[i, i+98, i+97]], 60.)


def cloth(length, width, seed):
    """A tea towel folded in quarters: one sheet that turns back on itself, with both long folds along x."""
    rng = np.random.default_rng(seed)
    half, levels, thick = width/2, (.0014, .0050, .0092, .0132), .0011

    def turn_back(y, low, high, side):
        a = np.linspace(-np.pi/2, np.pi/2, 14)
        return np.c_[y+side*np.cos(a)*(high-low)/2*1.25, (low+high)/2+np.sin(a)*(high-low)/2]

    def lay(y0, y1, z):
        return np.c_[np.linspace(y0, y1, 40)[1:-1], np.full(38, z)]

    low, inner, upper, top = levels
    line = np.concatenate([lay(half-.004, -half+.006, inner), turn_back(-half+.006, inner, upper, -1),
                           lay(-half+.006, half-.003, upper), turn_back(half-.003, upper, top, 1),
                           lay(half-.003, -half+.004, top), turn_back(-half+.004, low, top, -1)[::-1],
                           lay(-half+.004, half, low)])
    along = np.gradient(line, axis=0)
    across = np.c_[-along[:, 1], along[:, 0]]/np.linalg.norm(along, axis=1)[:, None]*thick
    loop = np.concatenate([line+across, (line-across)[::-1]])
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    run = np.r_[run, run[::-1]]

    # Slack in the sheet: broad swells that grow with height, and ends that do not quite line up.
    m, n = len(loop), 90
    x = np.linspace(-1, 1, n)[:, None]
    y, z = loop[:, 0][None], loop[:, 1][None]
    phase = rng.uniform(0, 2*np.pi, 8)
    rise = z/top
    swell = (.55*np.sin(2.6*x+phase[0]+14*y)+.45*np.sin(5.3*x+phase[1]-31*y))*np.cos(20*y+phase[2])
    height = z*(1.12+.30*swell)+.0009*rise*np.sin(13*x+phase[3]+60*y)
    shift = .0030*np.sin(2.2*x+phase[4])+.0012*rise*np.sin(6.1*x+phase[5])
    ends = x*length/2+.0030*np.sin(9*run/width+phase[6])*x
    v = np.dstack(np.broadcast_arrays(ends, y+shift, height)).reshape(-1, 3)
    uv = np.dstack(np.broadcast_arrays(x*length/2, run[None])).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(n-1), np.arange(m), indexing='ij')
    a, b, c, d = i*m+j, i*m+(j+1) % m, (i+1)*m+(j+1) % m, (i+1)*m+j
    f = np.concatenate([np.dstack((a, b, c)), np.dstack((a, c, d))]).reshape(-1, 3)
    k = np.arange(m//2-1)
    rim = np.concatenate([np.c_[k, m-1-k, m-2-k], np.c_[k, m-2-k, k+1]])
    f = np.concatenate([f, rim, rim[:, ::-1]+(n-1)*m])
    part = creased(v, f, 50.)
    return part._replace(uv=uv[f].reshape(-1, 2))


def add_props(scene):
    """Things in use along the back of the table, all outside the volume swept by the arm and the knife."""
    def put(finish, x, y, *parts, z=0., angle=0.):
        scene.add(finish, *(part.moved((x, y, TABLE+z), turn(z=angle)) for part in parts))

    put('steel', -.66, .30, *pan(.265, .325, .065), angle=-22)
    put('paper', -.66, .30, *(rounded_box((.225, .285, .0012), (0, 0, .004+.0016*k), .0005, 1).moved(
        (.004*np.sin(5*k), .003*np.cos(3*k), 0), turn(z=1.5*np.sin(7*k))) for k in range(9)), angle=-22)

    # A counter roll of butcher paper on its steel stand.
    roll = revolve([(.019, -.20), (.052, -.20), (.052, .20), (.019, .20)], 96)
    put('paper', -.74, .98, roll.moved((0, 0, .072), turn(x=90)))
    axle = revolve([(0, -.235), (.008, -.235), (.008, .235), (0, .235)], 32)
    put('black', -.74, .98, axle.moved((0, 0, .072), turn(x=90)),
        *(rounded_box((.09, .006, .090), (0, s*.228, .045), .002) for s in (-1, 1)),
        rounded_box((.012, .46, .006), (.066, 0, .060), .002))

    mill = [(0, 0), (.029, 0), (.030, .006), (.027, .020), (.0185, .055), (.0170, .085), (.0230, .112), (.0245, .128),
            (.0215, .136), (.0215, .139), (.0250, .150), (.0240, .170), (.0140, .183), (0, .186)]
    put('walnut', -.52, .60, revolve(mill))
    put('spun', -.52, .60, revolve([(0, .186), (.006, .187), (.0075, .193), (.005, .199), (0, .200)], 40))

    bowl = [(0, 0), (.030, 0), (.032, .006), (.052, .024), (.066, .048), (.0675, .050), (.0655, .050), (.050, .026),
            (.030, .009), (0, .008)]
    rim = np.linspace(0, 2*np.pi, 96, endpoint=False)
    put('enamel', -.36, .47, revolve(bowl, 96, 50))
    put('rim', -.36, .47, tube(np.c_[.0668*np.cos(rim), .0668*np.sin(rim), np.full(96, .050)], .0014, 10, True))
    put('salt', -.36, .47, revolve([(.058, .030), (.050, .036), (.030, .041), (.012, .040), (0, .043)], 60, 60))

    for k, (x, y) in enumerate(((-.275, .535), (-.335, .590), (-.240, .590))):
        put('garlic', x, y, bulb(.0235+.0015*k, k), angle=70*k)

    bottle = [(0, 0), (.033, 0), (.0345, .003), (.0345, .150), (.030, .176), (.0135, .205), (.0125, .250), (.0145, .252),
              (.0145, .262), (0, .262)]
    put('oil', -.76, .60, revolve(bottle, 72, 45))
    put('black', -.76, .60, revolve([(0, .262), (.0135, .262), (.0135, .285), (.004, .288), (0, .288)], 40))

    # Butcher's twine: jute wound between the flanges of a dark wooden spool.
    flange = [(0, 0), (.034, 0), (.036, .0015), (.036, .0065), (.034, .008), (0, .008)]
    put('walnut', -.58, .78, revolve(flange), revolve([(0, .008), (.012, .008), (.012, .074), (0, .074)], 40),
        revolve([(r, z+.074) for r, z in flange]))
    turns, sections = 17, 40
    a = np.linspace(0, 2*np.pi*turns, turns*sections)
    barrel = .0290+.0022*np.sin(np.pi*a/a[-1])+.0006*np.sin(.37*a)
    put('string', -.58, .78, tube(np.c_[barrel*np.cos(a), barrel*np.sin(a), .0100+.0620*a/a[-1]], .0021, 8),
        revolve([(0, .009), (.0275, .009), (.0275, .073), (0, .073)], 48))

    put('cloth', -.08, .40, *[cloth(.21, .15, 5)], angle=-17)
    scene.add('socket', rounded_box((.010, .086, .086), (WALL+.005, .16, TABLE+.235), .004, 3))
    scene.add('black', *(rounded_box((.004, .006, .018), (WALL+.0105, .16+s*.010, TABLE+.235), .001) for s in (-1, 1)))


def add_window(scene, centre, aim, pane, bar, rows):
    """A sash window of three columns. ``rows`` holds the brightness of each row of panes, from the sill up."""
    pose = look_at(centre, aim)
    for row, level in enumerate(rows):
        for column in range(3):
            at = pose[:3, :3] @ ((column-1)*(pane[0]+bar), (row-(len(rows)-1)/2)*(pane[1]+bar), 0)+centre
            scene.light(f'window_{row}{column}', pane, at, at-pose[:3, 2], level, DAY)


def add_lights(scene):
    """Daylight from a sash window at the camera's right, the shelf strip, and a warm pendant behind the board.

    The lowest panes carry frosted film. The knife and the table mirror that part of the window, so it has to stay
    dim enough for the ground steel to show a gradient; the clear panes above it light the meat. The raised knife
    mirrors a dim glazed door beside the window, lighter towards the street and below what the table reflects.
    """
    add_window(scene, (.86, 1.56, 1.02), (0., 0., 1.02), (.34, .38), .05, (1900., 13000., 16000.))
    for k, level in enumerate((140., 260., 420., 600., 700.)):
        y = .77+.20*k
        scene.light(f'door_{k}', (.2366, 1.15), (2.10-.63*y, y, -.22), (2.10-.63*y-1., y-.63, -.22), level, DAY)
    scene.light('strip', (1.8, .03), (WALL+.20, .60, SHELF-.018), (WALL+.45, .50, 0.), 24000., WARM)
    scene.light('pendant', .13, (-.42, .62, 1.05), (.02, 0., .06), 22000., WARM)
    scene.light('bounce', (1.6, 1.2), (.35, -1.75, 1.10), (0., 0., .1), 900., (1., .98, .96))


def build(folder, maps, frames, fps):
    """The whole station; the action and the camera are added by the caller."""
    scene = Set(folder, frames, fps)
    define_finishes(scene, maps)
    for add in (add_room, add_table, add_wall, add_shelf, add_props, add_lights):
        add(scene)
    return scene
