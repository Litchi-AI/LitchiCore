"""The noodle shop around the bench: every static object, material and light. Distances are metres.

The simulated floor plane z = 0.12 is the top of a wooden dough bench. The cooking line, its hood and a
tiled wall stand behind the arms, a shop window is on the left and the dining side is behind the camera.
"""

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation
import trimesh

from litchisim.render.ovrtx.film import area_light, new_stage, omni_surface, write_mesh
from litchisim.render.ovrtx.solids import Part, grid_faces, height_field, lathe, merge, rounded_box, tube, unit

from . import textures

TOP = .12               # bench
GROUND = TOP-.82
LINE, LINE_TOP = 1.02, .06      # front edge and worktop of the cooking line
WALL = 1.72
WARM, NEUTRAL, DAY = (1., .70, .42), (1., .90, .78), (.86, .93, 1.)


def turn(x=0., y=0., z=0.):
    """Rotation matrix for degrees about the fixed x, y and z axes, in that order."""
    return Rotation.from_euler('xyz', (x, y, z), degrees=True).as_matrix()


class Shop:
    """The stage being written, with its lights and named finishes."""

    def __init__(self, folder, frames, fps):
        self.stage = new_stage(folder/'stage.usdc', frames=frames, fps=fps)
        self.lighting = new_stage(folder/'lights.usda')
        self.finishes = {}
        self.parts = 0

    def look(self, name, color, rough, specular=.5, normal=None, tile=1., **extra):
        """Define a finish. Colour and roughness are values or maps; one map tile covers ``tile`` metres."""
        inputs = dict(diffuse_reflection_weight=1., specular_reflection_weight=specular, **extra)
        for key, value in (('diffuse_reflection_color', color), ('specular_reflection_roughness', rough),
                           ('geometry_normal', normal)):
            if value is not None:
                inputs[f'{key}_image' if isinstance(value, Path) else key] = value
        self.finishes[name] = omni_surface(self.stage, f'/World/Looks/{name}', **inputs), tile

    def add(self, finish, *parts, parent='/World/Shop'):
        """Place solids that share a finish."""
        material, tile = self.finishes[finish]
        self.parts += 1
        return write_mesh(self.stage, f'{parent}/{finish}_{self.parts}', *merge(parts), material, tile=tile)

    def light(self, name, size, position, aim, intensity, color):
        area_light(self.lighting, f'/World/Lights/{name}', size, position, aim, intensity, color)

    def save(self):
        self.stage.Save()
        self.lighting.Save()


def define_finishes(shop, folder, table):
    look = shop.look
    steel, shell = textures.steel_maps(folder), textures.shell_maps(folder)
    look('steel', **steel, specular=1., tile=.8, metalness=1.)
    look('pot', (.40, .405, .40), .30, 1., steel['normal'], .8, metalness=1.)
    look('copper', (.40, .155, .07), .30, 1., metalness=1.)
    look('bench', **table, specular=.6)
    look('flour', **textures.flour_maps(folder), rough=.95, specular=.15, tile=.12)
    look('loaf', **textures.loaf_maps(folder), specular=.45, tile=.25, enable_diffuse_transmission=True,
         subsurface_weight=.25, subsurface_scale=.004, subsurface_scattering_color=(.95, .84, .62),
         subsurface_transmission_color=(1., .92, .74))
    look('steamer', **textures.steamer_maps(folder), rough=.55, specular=.4, tile=(.2, .062))
    for name, maps in textures.stick_maps(folder).items():
        look(name, **maps, tile=.4)
    tiles = textures.wall_maps(folder)
    for k, color in enumerate(((.50, .53, .51), (.47, .505, .49), (.54, .56, .535), (.44, .475, .465))):
        look(f'tile{k}', color, **tiles, specular=.8, tile=1.2)
    look('grout', (.075, .08, .08), .85, .2)
    look('bowl', **textures.bowl_maps(folder), rough=.10, specular=.9)
    look('china', (.80, .80, .775), .12, .9)
    look('melamine', (.52, .145, .035), .22, .8)
    look('oil', (.60, .30, .035), .04, 1.)
    look('rubber', (.018, .018, .02), .5, .4)
    look('dark', (.03, .032, .035), .30, .6)
    look('floor', (.16, .14, .125), .35, .6)
    look('plaster', (.30, .275, .24), .8, .2)
    look('ivory', (.72, .70, .63), .35)
    look('shell', (.60, .60, .585), **shell, specular=.7, tile=.3)
    look('trim', (.40, .41, .43), shell['rough'], .7, tile=.3)
    look('joint', (.028, .029, .031), .42)
    look('plate', **textures.plate_maps(folder), specular=1., metalness=1.)
    look('silicone', (.70, .715, .70), .55, .35)
    shop.finishes['lamp'] = omni_surface(
        shop.stage, '/World/Looks/lamp', diffuse_reflection_weight=0., specular_reflection_weight=0.,
        emission_weight=1., emission_intensity=2600., emission_color=WARM), 1.


def bowl(radius, height):
    """Outside and inside of a footed bowl; the outside carries one turn of its print."""
    foot, a = .45*radius, np.linspace(0, 1, 14)[1:]
    side = np.c_[1.02*foot+(radius-1.02*foot)*a**.62, height*(.09+.91*a**1.25)]
    inner = np.vstack(([radius-.0012, height+.002], side[::-1]+(-.004, .0024), [0, .09*height+.004]))
    outer = lathe([(foot, 0), (foot, .07*height), (1.02*foot, .09*height), *side], 72, 60)
    print_uv = np.c_[outer.uv[:, 0]/outer.uv[:, 0].max(), outer.v[:, 2]/height]
    return outer._replace(uv=print_uv), lathe(inner, 72, 60)


def vessel(radius, height, lip=.008):
    """A spun steel pot with a rolled lip."""
    a = np.linspace(-np.pi/2, 0, 6)
    return lathe([(0, 0), *np.c_[radius-.02+.02*np.cos(a), .02+.02*np.sin(a)], (radius, height-lip),
                  (radius+lip*.8, height-lip*.6), (radius+lip*.8, height), (radius-.004, height),
                  (radius-.004, .024), (radius-.024, .004), (0, .004)], 128)


def disk(radius, z=0.):
    return lathe([(radius, z), (0, z)], 64)


def add_bench(shop, flour):
    """A scrubbed bench top and flour deep enough to cast its own shadow."""
    (x0, x1), (y0, y1) = textures.BENCH_X, textures.BENCH_Y
    top = rounded_box((x1-x0, y1-y0, .04), (0, 0, TOP-.02), .006, 3)
    # Image rows run away from the camera.
    shop.add('bench', top._replace(uv=np.c_[(top.v[:, 0]-x0)/(x1-x0), (y1-top.v[:, 1])/(y1-y0)]))

    # The pots reflect the legs and the shelf.
    leg = lathe([(.019, GROUND), (.019, TOP-.04)], 24)
    shop.add('steel', rounded_box((x1-x0-.08, y1-y0-.10, .02), (0, 0, GROUND+.20), .004),
             *(leg.moved((x, y, 0)) for x in (x0+.06, x1-.06) for y in (y0+.06, y1-.06)))

    xx, yy = textures.bench_grid()
    rough = textures.fbm(xx.shape, (26, 40), np.random.default_rng(4), octaves=6, gain=.6)
    px, py, a, b = textures.PILE
    heap = .034*np.clip(1-np.hypot((xx-px)/a, (yy-py)/b)-.55*(rough-.5), 0, 1)**1.25*(.82+.36*rough)
    body = gaussian_filter(heap+1.6*np.minimum(flour, 8e-4), 1.1)[::3, ::3]
    part = height_field(xx[0, ::3], yy[::3, 0], TOP+body-2.2e-4)
    above = (part.v[part.f][:, :, 2] > TOP-1e-5).any(axis=1)
    used, f = np.unique(part.f[above], return_inverse=True)
    shop.add('flour', Part(part.v[used], f.reshape(-1, 3), part.n[used], part.uv[used]))


def loaf(length, radius, seed):
    """A rested dough log: lumpy, with blunt ends, a sagging belly and the dents left by two hands."""
    ball = trimesh.creation.icosphere(subdivisions=5)
    rng = np.random.default_rng(seed)
    lump = 1.
    for frequency, height in ((1.6, .066), (3.4, .0297), (7.5, .00858)):
        waves = unit(rng.normal(size=(7, 3)))*frequency
        lump = lump+height*np.sin(ball.vertices @ waves.T+rng.uniform(0, 2*np.pi, 7)).mean(axis=1)
    x, y, z = (ball.vertices*lump[:, None]).T
    x = np.sign(x)*abs(x)**.62
    belly = np.sqrt(np.maximum(1-abs(x)**3.2, 0))/np.maximum(np.hypot(y, z), 1e-6)
    y, z = y*belly, z*belly
    z = np.where(z < 0, .7*np.tanh(1.5*z), z)
    rng = np.random.default_rng(seed)
    dents = sum(d*np.exp(-((x-c)/.16)**2) for c, d in zip(rng.uniform(-.6, .6, 3), rng.uniform(.03, .09, 3)))
    v = np.c_[length*x, 1.12*radius*y*(1-dents), radius*z*(1-dents)]
    n = trimesh.Trimesh(v, ball.faces, process=False).vertex_normals
    return Part(v, ball.faces, n, np.c_[np.arctan2(y, z)*radius, v[:, 0]])


def basin_flour(radius, rng):
    """A low, uneven mound with a scoop dug out of one side."""
    r, a = np.meshgrid(np.linspace(0, 1, 130), np.linspace(0, 2*np.pi, 361))
    x, y = r*np.cos(a), r*np.sin(a)
    crumbs = map_coordinates(textures.fbm((512, 512), (5, 5), rng, octaves=7, gain=.62),
                             ((y+1)*255, (x+1)*255), order=1, mode='nearest')
    z = .062+.016*(1-r*r)+.018*(crumbs-.5)-.030*np.exp(-((x+.35)/.34)**2-((y+.30)/.26)**2)
    v, f = np.dstack((radius*x, radius*y, z)).reshape(-1, 3), grid_faces(*r.shape)
    return Part(v, f, trimesh.Trimesh(v, f, process=False).vertex_normals, v[:, :2])


def add_props(shop):
    """Things in use on the bench, all outside the volume swept by the arms and the dough."""
    rng = np.random.default_rng(8)
    logs = ((-.66, -.30, 0, .115, .036, 12), (-.64, -.218, 0, .112, .035, -6), (-.69, -.382, 0, .108, .035, 20),
            (-.655, -.258, .047, .108, .034, 4), (-.69, -.335, .046, .104, .033, 24), (-.675, -.292, .090, .098, .032, -10))
    for k, (x, y, z, length, radius, angle) in enumerate(logs):
        shop.add('loaf', loaf(length, radius, 100+k).moved((x, y, TOP+.72*radius+z), turn(y=rng.normal(0, 2), z=angle)))
    basin, saucer = (.735, .02, TOP), (.56, -.06, TOP)
    shop.add('pot', vessel(.135, .085).moved(basin))
    shop.add('flour', basin_flour(.131, rng).moved(basin))
    shop.add('melamine', *(part.moved(saucer) for part in bowl(.058, .046)))
    shop.add('oil', disk(.049, .026).moved(saucer))
    brush = tube([(.535, -.075, TOP+.018), (.60, -.02, TOP+.060), (.66, .03, TOP+.098)], [.006, .0055, .0065])
    pin = lathe([(0, -.215), (.010, -.215), (.0125, -.205), (.0125, -.150), (.021, -.142), (.022, 0),
                 (.021, .142), (.0125, .150), (.0125, .205), (.010, .215), (0, .215)], 40, 50)
    cutter = rounded_box((.150, .100, .0012), (0, -.050, .0115), .0005, 1)
    grip = lathe([(0, -.076), (.009, -.076), (.0115, -.070), (.0125, 0), (.0115, .070), (.009, .076), (0, .076)], 32, 50)
    shop.add('steel', cutter.moved((.33, -.20, TOP), turn(x=-5.5, z=31)))
    shop.add('wood', brush, pin.moved((-.60, .04, TOP+.022), turn(y=90, z=62)),
             grip.moved((.33, -.20, TOP+.0125), turn(y=90, z=31)))


def add_pots(shop):
    """The big noodle boiler and three lidded stock pots."""
    for x, y, r, h in ((.10, 1.36, .30, .34), (-.62, 1.40, .17, .30), (.68, 1.42, .155, .24), (-1.28, 1.42, .16, .34)):
        shop.add('pot', vessel(r, h, .012).moved((x, y, LINE_TOP)))
        if r == .30:
            shop.add('dark', disk(r-.005, h*.80).moved((x, y, LINE_TOP)))       # broth
        else:
            lid = lathe([(r+.012, 0), (r+.012, .006), (r*.9, .016), (r*.3, .034), (.02, .037), (.012, .048),
                         (.022, .062), (.020, .070), (0, .072)], 96, 30)
            shop.add('pot', lid.moved((x, y, LINE_TOP+h)))
        ear = np.array([(0, -.05, -.02), (.045, -.042, 0), (.045, .042, 0), (0, .05, -.02)])*(1, 1, h)
        shop.add('steel', *(tube((ear+(r, 0, 0))*(side, 1, 1)+(x, y, LINE_TOP+h*.72), .007, 10) for side in (-1, 1)))


def add_bowls(shop):
    """Stacks of bowls, clear of the stretch behind the dough, which has to read against darker steel."""
    china, plastic = (bowl(.098, .078), .027, ('bowl', 'china')), (bowl(.105, .080), .028, ('melamine', 'melamine'))
    for x, count, seed, (parts, pitch, finishes) in ((-.80, 7, 1, china), (-1.02, 5, 2, china), (.80, 8, 3, china),
                                                     (1.02, 6, 5, china), (-1.25, 6, 7, plastic)):
        rng = np.random.default_rng(seed)
        for k in range(count):
            at = x+rng.normal(0, .0016), 1.15+rng.normal(0, .0016), LINE_TOP+k*pitch
            spin = turn(rng.normal(0, .5), rng.normal(0, .5), rng.uniform(0, 360))
            for finish, part in zip(finishes, parts):
                shop.add(finish, part.moved(at, spin))


def add_steamers(shop):
    """Two stacks of bamboo steamers and a tin of chopsticks."""
    r, tier = .165, .066
    wall = lathe([(r, 0), (r, .014), (r+.003, .015), (r+.003, .024), (r, .025), (r, .062), (r-.006, .062),
                  (r-.006, .010), (0, .010)], 80, 30)
    lid = lathe([(r+.004, 0), (r+.004, .022), (r-.004, .030), (r*.5, .044), (0, .048)], 80, 30)
    lid = lid._replace(uv=lid.uv[:, ::-1])                      # bent bamboo: the grain runs around it
    for x, count in ((-1.62, 5), (-1.98, 3)):
        for k in range(count):
            part = wall._replace(uv=np.c_[wall.uv[:, 0]+.07*k, wall.v[:, 2]])
            shop.add('steamer', part.moved((x+.004*(-1)**k, 1.36, LINE_TOP+k*tier)))
        shop.add('bamboo', lid.moved((x, 1.36, LINE_TOP+count*tier)))
    tin = np.array([-1.46, 1.13, LINE_TOP])
    shop.add('pot', vessel(.042, .12).moved(tin))
    rng = np.random.default_rng(2)
    sticks = []
    for a, r, t in rng.uniform((0, 0, 0), (6.28, .03, 6.28), (26, 3)):
        foot = tin+(r*np.cos(a), r*np.sin(a), .01)
        sticks.append(tube([foot, foot+(.030*np.cos(t), .030*np.sin(t), .235)], [.0024, .0036], 8))
    shop.add('bamboo', *sticks)


def skimmer():
    """A wire skimmer and its bamboo handle, hanging from the origin."""
    length, radius = .42, .095
    a = np.linspace(0, 2*np.pi, 49)[:-1]
    wires = [tube(np.c_[radius*r*np.cos(a), radius*r*np.sin(a), np.full(48, .042*r*r-.042)],
                  .0028 if r == 1 else .0013, 6, closed=True) for r in np.linspace(.14, 1, 8)]
    r = np.linspace(.05, 1, 10)
    wires += [tube(np.c_[radius*r*np.cos(a), radius*r*np.sin(a), .042*r*r-.0412], .0011, 6)
              for a in np.arange(16)*np.pi/8]
    handle = tube([(0, 0, -length-.02), (0, 0, -length*.5), (.002, 0, 0)], [.009, .010, .0085], 14)
    return [('steel', merge(wires).moved((0, 0, -length-radius), turn(x=90))), ('bamboo', handle)]


def ladle():
    """A ladle hanging from the origin."""
    length, radius = .36, .045
    arc = np.linspace(0, np.pi/2, 10)
    arc = np.c_[np.sin(arc), -.8*np.cos(arc)]
    cup = lathe(np.vstack((radius*arc, (radius-.002)*arc[::-1])), 48, 60)
    stem = tube([(0, 0, -length), (0, .002, -length*.5), (0, 0, 0)], .0042, 10)
    return [('steel', merge((cup.moved((0, -radius, -length)), stem)))]


def add_rail(shop):
    """Skimmers and ladles on a rail along the wall."""
    y, z = WALL-.06, .86
    shop.add('steel', tube([(-1.5, y, z), (1.5, y, z)], .008, 14),
             *(tube([(x, WALL, z), (x, y, z)], .006, 10) for x in (-1.45, -.5, .5)))
    hook = tube([(0, -.018, -.004), (0, 0, .010), (0, .010, -.002)], .0016, 6)
    for x, tool, lean in ((-.50, skimmer, (0, 2, 8)), (-.27, ladle, (0, -2, 4)), (-.16, ladle, (0, 1.5, -9)),
                          (.36, skimmer, (0, -2.5, -5)), (.60, ladle, (0, 1, 6)), (.72, ladle, (0, -2, 0)),
                          (.95, skimmer, (0, 3, 4)), (-.82, skimmer, (0, -1, 2)), (-1.05, ladle, (0, 2, 3))):
        for finish, part in tool():
            shop.add(finish, part.moved((x, y-.018, z), turn(*lean)))
        shop.add('steel', hook.moved((x, y, z)))


def add_cooking_line(shop):
    x0, x1, doors = -2.30, 2.0, 7
    middle, width = (x0+x1)/2, (x1-x0)/doors
    shop.add('steel', rounded_box((x1-x0, WALL-LINE, .045), (0, (LINE+WALL)/2, LINE_TOP-.0225), .006, 3))
    shop.add('steel', rounded_box((x1-x0, .04, .10), (0, WALL-.03, LINE_TOP+.05), .004))
    for x in x0+(np.arange(doors)+.5)*width:
        shop.add('steel', rounded_box((width-.006, .022, .60), (x, LINE+.03, LINE_TOP-.36), .004),
                 rounded_box((.16, .018, .012), (x, LINE+.012, LINE_TOP-.10), .005))


def add_walls(shop):
    """Glazed 100 mm tiles set by hand, each a little off its neighbours, and the rest of the room."""
    rng = np.random.default_rng(12)
    shop.add('grout', rounded_box((5.2, .05, 3.2), (0, WALL+.030, .7)))
    pitch = .1035
    tile = rounded_box((.1, .008, .1), radius=.0022, steps=1)
    groups = [[], [], [], []]
    for j in range(16):
        for i in range(-23, 20):
            tilt = turn(x=rng.normal(0, .22), z=rng.normal(0, .22))
            at = i*pitch+rng.normal(0, 3e-4), WALL+.001+rng.normal(0, 2.5e-4), LINE_TOP+.10+(j+.5)*pitch+rng.normal(0, 3e-4)
            part, tone = tile.moved(at, tilt), rng.choice(4, p=(.5, .25, .15, .10))
            groups[tone].append(part._replace(uv=part.v[:, [0, 2]]+rng.uniform(0, 1.2, 2)))
    for k, parts in enumerate(groups):
        shop.add(f'tile{k}', *parts)
    shop.add('ivory', rounded_box((.148, .012, .086), (-1.02, WALL-.010, .555), .006, 3),       # socket and conduit
             tube([(-1.02, WALL-.012, .60), (-1.02, WALL-.012, 1.6)], .009))
    shop.add('rubber', *(rounded_box((w, .002, h), (x+dx, WALL-.0165, .555+dz), .0004, 1) for x in (-1.052, -.988)
                         for dx, dz, w, h in ((-.008, -.010, .0022, .011), (.008, -.010, .0022, .011), (0, .012, .008, .003))))
    for finish, size, centre in (
            ('floor', (6, 6.5, .04), (0, -1.1, GROUND-.02)),
            ('plaster', (6, 6.5, .04), (0, -1.1, 1.98)), ('plaster', (6, .05, 3), (0, -4.2, .65)),
            ('plaster', (.05, 6.5, 3), (2.55, -1.1, .65)), ('plaster', (.05, 1.3, 2.7), (-2.35, 1.40, .65)),
            ('plaster', (.05, 6.5, .86), (-2.35, -1.1, -.27)), ('plaster', (.05, 6.5, .36), (-2.35, -1.1, 1.80)),
            ('rubber', (.02, 3.1, 1.46), (-2.40, -.80, .89)),           # black outside the window; add_lights lights it
            ('steel', (.62, .70, 1.95), (2.12, 1.28, GROUND+.975))):    # a fridge that shows in the pots
        shop.add(finish, rounded_box(size, centre))


def add_hood(shop):
    """A canopy hood over the line; only its light and its reflection in the pots reach the picture."""
    lip, rise, front, depth = 1.16, .30, LINE-.10, .52
    face = rounded_box((3.9, np.hypot(depth, rise), .012), radius=.003)
    shop.add('steel', rounded_box((3.9, .02, .16), (0, front, lip+.08), .004),
             rounded_box((3.9, WALL-front, .012), (0, (WALL+front)/2, lip+.14), .003),
             face.moved((0, front+depth/2, lip+.16+rise/2), turn(x=np.degrees(np.arctan2(rise, depth)))))
    for k, x in enumerate((-1.35, -.45, .45, 1.35)):
        shop.light(f'Hood{k}', .05, (x, 1.22, lip+.12), (x, 1.24, 0), 34000., NEUTRAL)


def add_pendants(shop):
    """Copper lamps over the pass."""
    a = np.linspace(-np.pi/2, np.pi/2, 17)
    globe = lathe(np.c_[.026*np.cos(a), .030+.030*np.sin(a)], 48)
    shade = lathe([(.016, .115), (.030, .105), (.050, .080), (.098, .012), (.104, 0), (.101, 0), (.094, .012),
                   (.047, .077), (.016, .112)], 72, 35)
    for k, (x, z) in enumerate(((-.82, .80), (.02, .82), (.86, .80))):
        at = x, .94, z
        shop.add('copper', shade.moved(at))
        shop.add('lamp', globe.moved(at))
        shop.add('rubber', tube([(x, .94, z+.11), (x, .94, 1.98)], .0028, 8))
        shop.light(f'Pendant{k}', .035, (x, .94, z-.004), (x, .94, 0), 60000., WARM)


def add_lights(shop):
    """A lamp over the bench is the key, a warm one behind it rims the strands; the window only fills."""
    shop.light('Key', (.70, .35), (-.60, -.80, 1.78), (0, 0, .42), 46000, (1., .94, .86))
    # A black flag off camera keeps the key from washing out the tiles.
    shop.add('rubber', rounded_box((1.7, .01, .50), (-.45, -.40, 1.80)))
    shop.light('Rim', (.60, .14), (.35, .98, 1.50), (0, 0, .45), 36000, (1., .83, .63))
    shop.light('Window', (1.9, 1.4), (-2.20, -.75, 1.02), (0, 0, .42), 1900, DAY)
    shop.light('Dining', (2.4, 1.2), (1.1, -3.6, 1.3), (0, 0, .4), 190, (1., .86, .70))


def build(folder, maps, frames, fps) -> Shop:
    """Author the whole set; its textures go to ``maps``."""
    maps.mkdir(parents=True, exist_ok=True)
    shop = Shop(folder, frames, fps)
    table, flour = textures.table_maps(maps)
    define_finishes(shop, maps, table)
    add_bench(shop, flour)
    for part in (add_props, add_cooking_line, add_pots, add_bowls, add_steamers, add_rail, add_walls, add_hood,
                 add_pendants, add_lights):
        part(shop)
    return shop
