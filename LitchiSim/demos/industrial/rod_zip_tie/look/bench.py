"""The assembly cell around the harness fixture: static objects, finishes and lights. Distances are metres.

The deck, the rear panel, the guard on the left and their posts keep the places they have in ``station.py``.
Everything else is dressing. It exists only in the film and stays clear of the robot's path.
"""

import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import area_light, new_stage, omni_surface, write_mesh
from litchisim.render.ovrtx.solids import Part, creased, lathe, merge, rounded_box, tube, unit

from . import textures

GROUND = -.86                       # hall floor; the deck is z = 0
REAR, SIDE = .407, -.866            # faces of the rear panel and of the guard
DECK_X, DECK_Y = (-.855, .855), (-1.287, .412)
WARM, NEUTRAL, DAY = (1., .86, .70), (1., .95, .89), (.80, .90, 1.)


def turn(x=0., y=0., z=0.):
    """Rotation matrix for degrees about the fixed x, y and z axes, in that order."""
    return Rotation.from_euler('xyz', (x, y, z), degrees=True).as_matrix()


class Set:
    """The stage being written, with its lights and named finishes."""

    def __init__(self, folder, frames, fps):
        self.folder = folder
        self.stage = new_stage(folder/'stage.usdc', frames=frames, fps=fps)
        self.lighting = new_stage(folder/'lights.usda', frames=frames, fps=fps)
        self.finishes, self.parts = {}, 0

    def look(self, name, color, rough=.5, specular=.5, normal=None, tile=1., **extra):
        """Define a finish. Colour and roughness are values or maps; one map tile covers ``tile`` metres.

        Maps are referenced relative to the layer, so an output directory can be moved as a whole.
        """
        inputs = dict(diffuse_reflection_weight=1., specular_reflection_weight=specular) | extra
        for key, value in (('diffuse_reflection_color', color), ('specular_reflection_roughness', rough),
                           ('geometry_normal', normal)):
            if isinstance(value, Path):
                inputs[f'{key}_image'] = Path(os.path.relpath(value, self.folder))
            elif value is not None:
                inputs[key] = value
        self.finishes[name] = omni_surface(self.stage, f'/World/Looks/{name}', **inputs), tile

    def add(self, finish, *parts, parent='/World/Bench'):
        """Place solids that share a finish."""
        material, tile = self.finishes[finish]
        self.parts += 1
        return write_mesh(self.stage, f'{parent}/{finish}_{self.parts}', *merge(parts), material, tile=tile)

    def light(self, name, size, position, aim, lux, color):
        """A rectangle that delivers ``lux`` (scene units) at ``aim`` when it faces it squarely."""
        distance = np.linalg.norm(np.subtract(position, aim))
        area_light(self.lighting, f'/World/Lights/{name}', size, position, aim, lux*distance**2/np.prod(size), color)

    def save(self):
        self.stage.Save()
        self.lighting.Save()


def define_finishes(bench, maps):
    look = bench.look
    machined, coat, shell, pad, nylon, jacket = (maps[name] for name in ('machined', 'coat', 'shell', 'pad', 'nylon', 'jacket'))
    look('deck', **maps['deck'], specular=.7, tile=.6, metalness=.75)
    look('extrusion', (.52, .54, .55), machined['rough'], .9, machined['normal'], .12, metalness=.85)
    for name, color, metal in (('brass', (.62, .36, .115), 1.), ('copper', (.72, .30, .16), 1.), ('steel', (.55, .56, .56), 1.),
                               ('blackened', (.055, .056, .058), .6), ('coupler', (.020, .130, .235), .35)):
        look(name, color, machined['rough'], .8 if metal < 1 else 1., machined['normal'], .12, metalness=metal)
    look('shell', **shell, specular=.65, tile=.3)
    look('hand', shell['color'], shell['rough'], .55, shell['normal'], .11, diffuse_reflection_weight=.80)
    for name in ('graphite', 'teal'):
        look(name, maps['paint'][name], maps['paint']['rough'], .6, maps['paint']['normal'], .12)
    look('joint', (.020, .022, .025), .40, .5)
    look('pad', (.050, .235, .290), pad['rough'], .4, pad['normal'], .03)
    # Nylon scatters light within about a millimetre, so thin edges glow and shadows in the teeth stay warm.
    look('nylon', (.64, .305, .026), nylon['rough'], .8, nylon['normal'], .03, subsurface_weight=.35,
         subsurface_scale=.0009, subsurface_scattering_color=(.76, .39, .03), subsurface_transmission_color=(1., .58, .06))
    look('pawl', (.54, .215, .013), nylon['rough'], .55, nylon['normal'], .03)
    for k in range(5):
        look(f'lead{k}', jacket[f'color{k}'], jacket['rough'], .5, jacket['normal'], textures.JACKET)
    look('rubber', (.017, .017, .018), .52, .35)
    look('panel', (.075, .105, .108), coat['rough'], .45, coat['normal'], .25)
    look('cavity', (.006, .007, .008), .8, .1)
    look('duct', (.28, .29, .285), coat['rough'], .4, coat['normal'], .25)
    look('bin', (.026, .062, .135), .38, .45)
    look('grip', (.018, .060, .140), .44, .4)
    look('red', (.36, .030, .020), .36, .5)
    look('white', (.62, .61, .57), .40, .5)
    look('paper', maps['drawing']['color'], .22, .5)
    look('board', **maps['board'], specular=.2, tile=.4)
    look('tape', (.42, .30, .17), .25, .5)
    look('floor', **maps['floor'], specular=.6, tile=3.)
    look('wall', (.42, .43, .42), .7, .2)
    look('upright', (.030, .070, .145), .4, .5)
    look('line', (.55, .33, .03), .5, .3)
    bench.finishes['sky'] = omni_surface(
        bench.stage, '/World/Looks/sky', diffuse_reflection_weight=0., specular_reflection_weight=0.,
        emission_weight=1., emission_intensity=1700., emission_color=DAY), 1.
    bench.finishes['lamp'] = omni_surface(
        bench.stage, '/World/Looks/lamp', diffuse_reflection_weight=0., specular_reflection_weight=0.,
        emission_weight=1., emission_intensity=9000., emission_color=NEUTRAL), 1.


def prism(outline, length):
    """Sweep a closed (x, y) outline along z. The ends are fans, so they need a centre that sees every corner."""
    p, n = np.asarray(outline, float), len(outline)
    v = np.vstack([np.c_[p, np.zeros(n)], np.c_[p, np.full(n, length)], [[*p.mean(0), 0], [*p.mean(0), length]]])
    a, b = np.arange(n), np.roll(np.arange(n), -1)
    f = np.vstack([np.c_[a, b, b+n], np.c_[a, b+n, a+n], np.c_[b, a, np.full(n, 2*n)], np.c_[a+n, b+n, np.full(n, 2*n+1)]])
    return creased(v, f, 30.)


def extrusion(length, w, d):
    """An aluminium T-slot profile along z with a groove in every face."""
    x, y, g, r = w/2, d/2, .003, .0045
    quarter = [(x-r, g), (x, g), (x, y-.0012), (x-.0012, y), (g, y), (g, y-r)]
    other = [(-g, y-r), (-g, y), (-x+.0012, y), (-x, y-.0012), (-x, g), (-x+r, g)]
    return prism([*quarter, *other, *((-a, -b) for a, b in quarter), *((-a, -b) for a, b in other)], length)


def perforated(x0, x1, z0, z1, pitch=.038, hole=.010):
    """A tool panel with square holes, facing -y at y = 0."""
    nx, nz = round((x1-x0)/pitch), round((z1-z0)/pitch)
    ticks = np.array([0, .5-hole/pitch/2, .5+hole/pitch/2])
    xs = np.r_[(np.arange(nx)[:, None]+ticks).ravel(), nx]/nx*(x1-x0)+x0
    zs = np.r_[(np.arange(nz)[:, None]+ticks).ravel(), nz]/nz*(z1-z0)+z0
    xx, zz = np.meshgrid(xs, zs)
    i, j = np.meshgrid(np.arange(len(zs)-1), np.arange(len(xs)-1), indexing='ij')
    solid = ~((i % 3 == 1) & (j % 3 == 1))
    a = (i*len(xs)+j)[solid]
    f = np.vstack([np.c_[a, a+1, a+len(xs)+1], np.c_[a, a+len(xs)+1, a+len(xs)]])
    v = np.c_[xx.ravel(), np.zeros(xx.size), zz.ravel()]
    front = Part(v, f, np.tile([0., -1., 0.], (len(v), 1)), v[:, [0, 2]])
    a = (i*len(xs)+j)[~solid]
    ring = np.stack([a, a+1, a+len(xs)+1, a+len(xs)], 1)
    walls = []
    for k, normal in enumerate(((0, 0, 1), (-1, 0, 0), (0, 0, -1), (1, 0, 0))):
        p, q = v[ring[:, k]], v[ring[:, (k+1) % 4]]
        corners = np.stack([p, q, q+(0, .002, 0), p+(0, .002, 0)], 1).reshape(-1, 3)
        base = 4*np.arange(len(a))[:, None]
        faces = np.vstack([base+[0, 1, 2], base+[0, 2, 3]])
        walls.append(Part(corners, faces, np.tile(np.array(normal, float), (len(corners), 1)), corners[:, [0, 2]]))
    return merge([front, *walls])


def disk(radius, z=0.):
    return lathe([(radius, z), (0, z)], 48)


def add_deck(bench):
    """The T-slot deck keeps the slat pitch, gap and height of the fixture station."""
    slats = []
    for k in range(-51, 17):
        slat = rounded_box((1.71, .0238, .0060), (0, .025*k, -.0030), .0007, 2)
        slats.append(slat._replace(uv=slat.uv+[(k*.217) % .6, 0]))
    bench.add('deck', *slats)
    bench.add('cavity', rounded_box((1.70, 1.70, .004), (0, -.4375, -.0085), .001, 1))
    bench.add('graphite', rounded_box((1.74, 1.72, .058), (0, -.444, -.041), .003))
    leg = extrusion(-GROUND-.07, .045, .045)
    bench.add('extrusion', *(leg.moved((x, y, GROUND)) for x in (-.82, .82) for y in (-1.25, .36)))


def add_frame(bench):
    """Rear tool panel, guard rail on the hall side and the posts that carry them."""
    bench.add('panel', perforated(-.875, 1.405, .050, .962).moved((0, REAR, 0)))
    bench.add('cavity', rounded_box((2.28, .010, .97), (.265, REAR+.018, .485), .001, 1))
    bench.add('extrusion', *(extrusion(1.02, .021, .018).moved((x, .400, -.055)) for x in (-.63, -.23, .17, .57, .97)),
              *(extrusion(1.02, .017, .019).moved((-.856, y, -.055)) for y in (-1.18, -.78, -.38, .02, .38)),
              *(extrusion(1.62, .019, .030).moved((-.866, .41, z), turn(x=90)) for z in (.018, .955)),
              extrusion(2.28, .018, .030).moved((-.875, .398, .955), turn(y=90) @ turn(z=90)))
    # Slotted wiring duct along the foot of the panel.
    bench.add('duct', rounded_box((1.70, .003, .046), (0, .396, .024), .0008, 1),
              rounded_box((1.70, .036, .003), (0, .378, .0475), .0008, 1),
              *(rounded_box((.0062, .0022, .044), (x, .361, .024), .0006, 1) for x in np.arange(-.845, .85, .0105)))
    bench.add('cavity', rounded_box((1.69, .004, .042), (0, .372, .022), .0008, 1))
    # The wiring diagram, held by two magnets.
    sheet = rounded_box((.297, .0006, .210), (0, 0, 0), .0002, 1)
    sheet = sheet._replace(uv=np.c_[sheet.v[:, 0]/.297+.5, sheet.v[:, 2]/.210+.5])
    bench.add('paper', sheet.moved((-.035, REAR-.0012, .300), turn(y=.8)))
    bench.add('red', *(lathe([(0, 0), (.009, 0), (.009, .005), (.008, .006), (0, .006)], 32).moved(
        (x, REAR-.0015, .392), turn(x=90)) for x in (-.150, .078)))


def parts_bin(w=.105, d=.165, h=.078):
    """An open-front stacking bin with its mouth towards -y."""
    t, lip = .0024, .034
    side = [(-d/2, 0), (d/2, 0), (d/2, h), (-d/2+.055, h), (-d/2, lip)]
    wall = prism(side, t).moved(rotation=np.array([[0., 0, 1], [1, 0, 0], [0, 1, 0]]))
    return merge([wall.moved((-w/2, 0, 0)), wall.moved((w/2-t, 0, 0)), rounded_box((w, d, t), (0, 0, t/2), .0008, 1),
                  rounded_box((w, t, h), (0, d/2-t/2, h/2), .0008, 1), rounded_box((w, t, lip), (0, -d/2+t/2, lip/2), .0008, 1),
                  rounded_box((w+.004, .006, .005), (0, d/2, h-.002), .002)])


def heap(rng, part, count, w=.092, d=.145, low=.008, high=.030):
    """Small parts tipped into a bin, higher towards the back."""
    for _ in range(count):
        x, y = rng.uniform(-w/2, w/2), rng.uniform(-d/2, d/2)
        z = low+(high-low)*rng.uniform(0, max(.1, .55+.9*y/d+.2*np.cos(9*x/w)))
        yield part.moved((x, y, z), Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix())


def add_bins(bench):
    """Consumables of the station in a row on the deck, in front of the wiring duct."""
    rng = np.random.default_rng(4)
    ferrule = lathe([(.0022, 0), (.0034, 0), (.0034, .010), (.0050, .011), (.0050, .014), (.0024, .014), (.0022, 0)], 18)
    boot = lathe([(.0032, 0), (.0058, 0), (.0058, .009), (.0042, .013), (.0032, .013), (.0032, 0)], 18)
    sleeve = tube([(0, 0, 0), (0, 0, .013)], .0031, 12)
    plug = rounded_box((.016, .010, .008), radius=.0010, steps=1)
    goods = ('rubber', boot, 70), ('brass', ferrule, 110), ('red', sleeve, 110), ('white', plug, 80), ('brass', ferrule, 90)
    for k, (finish, part, count) in enumerate(goods):
        at, yaw = np.array([-.770+.116*k, .262+rng.normal(0, .003), .0]), turn(z=rng.normal(0, 1.2))
        bench.add('bin', parts_bin().moved(at, yaw))
        bench.add(finish, *(p.moved(at, yaw) for p in heap(rng, part, count)))
        bench.add('white', rounded_box((.052, .0008, .018), (0, -.0835, .017), .0003, 1).moved(at, yaw))


def spool(width=.052):
    """A cable reel along z: black flanges and close turns of cable. Returns (flanges, winding)."""
    flange = [(.012, 0), (.060, 0), (.0615, .0012), (.060, .0025), (.012, .0025)]
    a = np.linspace(-np.pi/2, np.pi/2, 7)
    turns = np.vstack([np.c_[.046+.0026*np.cos(a), .0026*np.sin(a)+z] for z in np.arange(.0055, width-.004, .0052)])
    return merge([lathe(flange, 72), lathe(flange, 72).moved((0, 0, width-.0025))]), lathe(turns, 72, 50)


def add_reels(bench):
    """Reels of the five cables on a rod across the rear posts."""
    along = turn(y=90)
    z, y = .275, .318
    flanges, winding = spool()
    for k, x in enumerate((-.600, -.538, -.474, -.412, -.349)):
        bench.add('rubber', flanges.moved((x, y, z), along))
        bench.add(f'lead{k}', winding.moved((x, y, z), along))
    bench.add('steel', tube([(-.640, y, z), (-.215, y, z)], .0055, 24))
    bench.add('blackened', *(rounded_box((.004, .100, .030), (x, .350, z), .0015) for x in (-.630, -.230)),
              *(rounded_box((.028, .004, .060), (x, .389, z), .0015) for x in (-.630, -.230)))


def pliers(length=.150):
    """Side cutters lying in the x-y plane, jaws towards +y. Returns (steel, grips)."""
    jaw = [(.0052, 0), (.0050, .010), (.0030, .022), (.0009, .030)]
    steel, grips = [disk(.0085, .0052), lathe([(0, -.005), (.0085, -.005), (.0085, .0052)], 40)], []
    for s in (-1, 1):
        steel.append(tube([(s*x*.55, y, 0) for x, y in jaw], [.0056, .0060, .0046, .0016], 14))
        arm = np.array([(s*.002, .004, 0), (-s*.006, -.018, 0), (-s*.0135, -.045, 0), (-s*.0165, -.080, 0), (-s*.0125, -length+.030, 0)])
        steel.append(tube(arm[:3], [.0052, .0044, .0036], 14))
        grips.append(tube(np.vstack([arm[1:2]*.35+arm[2:3]*.65, arm[2:], arm[-1:]+(0, -.003, 0)]), [.0046, .0058, .0064, .0056, .0030], 18))
    return merge(steel), merge(grips)


def loose_tie(length, bow):
    """A spare tie at rest on the deck: flat strip, tapered tip and a small head."""
    s = np.linspace(0, 1, 40)
    path = np.c_[length*(s-.5), bow*np.sin(np.pi*s), np.full(40, .0008)]
    d = np.gradient(path, axis=0)
    side = np.c_[-d[:, 1], d[:, 0], 0*s]/np.linalg.norm(d, axis=1)[:, None]
    half = .0023*np.where(s > .93, 1-.5*(s-.93)/.07, 1)[:, None]
    ring = np.stack([path-side*half-(0, 0, .0006), path+side*half-(0, 0, .0006), path+side*half+(0, 0, .0006), path-side*half+(0, 0, .0006)], 1)
    i, j = np.meshgrid(np.arange(39), np.arange(4), indexing='ij')
    a, b = (4*i+j).ravel(), (4*i+(j+1) % 4).ravel()
    strip = creased(ring.reshape(-1, 3), np.vstack([np.c_[a, b+4, b], np.c_[a, a+4, b+4]]), 40.)
    return merge([strip, rounded_box((.0075, .0082, .0056), (path[0, 0]-.002, path[0, 1], .0029), .0013)])


def coil(radius, wire, turns, seed):
    """Cable hung in loose loops on a hook, in the x-z plane with its top at the origin."""
    rng, parts = np.random.default_rng(seed), []
    a = np.linspace(0, 2*np.pi, 97)[:-1]
    for k in range(turns):
        r, e = radius*rng.uniform(.93, 1.04), rng.uniform(1.05, 1.16)
        p = np.c_[r*np.sin(a)+rng.normal(0, .003), -.006-wire*1.6*(k % 4)+.003*np.sin(a+rng.uniform(0, 6)), r*e*(np.cos(a)-1)]
        parts.append(tube(p, wire, 12, closed=True))
    return merge(parts)


def add_tools(bench):
    """Hand tools on the panel and on the deck, and the things a harness station collects."""
    hook = tube([(0, 0, 0), (0, -.034, 0), (0, -.040, .004), (0, -.041, .011)], .0021, 10)
    hooks = [hook.moved((x, REAR, z)) for x, z in ((.235, .420), (.330, .420), (.420, .420), (.510, .420), (-.290, .440), (-.735, .455))]
    bench.add('steel', *hooks)
    bench.add('lead4', coil(.060, .0030, 9, 1).moved((-.735, REAR-.012, .452)))
    bench.add('lead2', coil(.052, .0026, 8, 2).moved((-.290, REAR-.012, .437)))
    steel, grips = pliers()
    hang = turn(x=90)
    bench.add('steel', steel.moved((.330, REAR-.020, .420), hang @ turn(z=2)))
    bench.add('grip', grips.moved((.330, REAR-.020, .420), hang @ turn(z=2)))
    tape = lathe([(.020, 0), (.034, 0), (.034, .018), (.020, .018), (.020, 0)], 72)
    bench.add('rubber', *(tape.moved((x, REAR-.006, .392), turn(x=90)) for x in (.235, .420)))
    # On the deck: side cutters, spare ties and a short tray, between the fixture and the bins.
    bench.add('steel', steel.moved((-.075, .172, .0052), turn(z=68)))
    bench.add('grip', grips.moved((-.075, .172, .0052), turn(z=68)))
    rng = np.random.default_rng(6)
    for finish, count, x, y in (('rubber', 7, -.300, .150), ('white', 4, .145, .185)):
        bench.add(finish, *(loose_tie(rng.uniform(.125, .150), rng.uniform(-.006, .006)).moved(
            (x+rng.normal(0, .010), y+rng.normal(0, .009), .0014*k), turn(z=rng.normal(12, 13))) for k in range(count)))
    # Ends cut from earlier ties and a few strands of copper, all lower than 2 mm.
    for finish, count in (('rubber', 6), ('white', 4)):
        bench.add(finish, *(rounded_box((rng.uniform(.010, .034), .0046, .0011), (0, 0, .0006), .0003, 1).moved(
            (rng.uniform(-.19, .19), rng.uniform(-.30, .10), 0), turn(z=rng.uniform(0, 180))) for _ in range(count)))
    strands = []
    for _ in range(14):
        x, y, angle, length = rng.uniform(-.19, .19), rng.uniform(-.26, .11), rng.uniform(0, np.pi), rng.uniform(.006, .016)
        along = np.array([np.cos(angle), np.sin(angle), 0])
        strands.append(tube([(x, y, .0004), np.add((x, y, .0009), along*length/2), np.add((x+.001, y, .0004), along*length)], .00022, 6))
    bench.add('copper', *strands)


def add_robot_supply(bench):
    """Mains and signal cable of the arm, over the edge of the deck behind its foot."""
    for k, (y, r) in enumerate(((-.500, .0060), (-.525, .0045))):
        bench.add('rubber', tube([(-.560, y+.02, .040), (-.600, y, .034), (-.650, y-.010, r+.004), (-.700, y-.012, r), (-.780, y-.02, r),
                                  (-.838, y-.024, r+.001)], r, 14))
    bench.add('graphite', rounded_box((.040, .075, .036), (-.838, -.532, .019), .004))


def add_hall(bench):
    """The hall behind the guard: floor, racks with stores, columns and a window wall, always out of focus."""
    rng = np.random.default_rng(12)
    bench.add('floor', rounded_box((16., 14., .1), (-3., 1., GROUND-.05), .01, 1))
    bench.add('wall', rounded_box((.2, 14., 1.3), (-7.1, 1., GROUND+.65), .01, 1), rounded_box((.2, 14., 1.6), (-7.1, 1., 2.6), .01, 1),
              rounded_box((16., .2, 4.3), (-3., 7.6, 1.25), .01, 1), *(rounded_box((.25, .25, 4.3), (-7., y, 1.25), .01, 1) for y in (-3.4, -.6, 2.2, 5.)))
    bench.add('sky', rounded_box((.04, 14., 1.5), (-7.2, 1., 1.15), .005, 1))
    bench.add('line', rounded_box((.09, 9., .002), (-2.1, 1.5, GROUND+.001), .0005, 1), rounded_box((.09, 9., .002), (-3.5, 1.5, GROUND+.001), .0005, 1))
    for x, y, length in ((-4.6, 1.7, 2.6), (-4.6, 4.5, 2.6), (-4.6, -1.3, 2.6)):
        bench.add('upright', *(rounded_box((.07, .07, 2.4), (x+dx, y+dy, GROUND+1.2), .004, 1) for dx in (-.4, .4) for dy in (-length/2, length/2)))
        for level in (.12, .82, 1.50):
            bench.add('line' if level > 1 else 'duct', rounded_box((.86, length, .06), (x, y, GROUND+level), .004, 1))
            at = -length/2+.10
            while at < length/2-.35:
                w, h, d = rng.uniform(.28, .46), rng.uniform(.22, .46), rng.uniform(.45, .7)
                finish = rng.choice(['board', 'board', 'board', 'bin', 'white'])
                front, middle = x+rng.uniform(-.05, .05), np.array([0, y+at+w/2, GROUND+level+.03+h/2])
                bench.add(finish, rounded_box((d, w, h), middle+(front, 0, 0), .006, 1))
                if finish == 'board':           # tape over the flap and a label
                    bench.add('tape', rounded_box((d+.002, .05, h+.002), middle+(front, 0, 0), .001, 1))
                    bench.add('white', rounded_box((.002, .10, .07), middle+(front+d/2+.001, w*.24, h*.16), .0005, 1))
                at += w+rng.uniform(.02, .10)
    # A trolley and a stack of cartons beside the aisle.
    bench.add('upright', rounded_box((.55, .85, .05), (-2.75, .70, GROUND+.62), .01), rounded_box((.55, .85, .05), (-2.75, .70, GROUND+.18), .01),
              *(rounded_box((.03, .03, .80), (-2.75+dx, .70+dy, GROUND+.45), .004, 1) for dx in (-.25, .25) for dy in (-.4, .4)))
    bench.add('board', *(rounded_box((.40, .36, .28), (-2.75+dx, .70+dy, GROUND+.785+dz), .005, 1) for dx, dy, dz in ((0, -.2, 0), (.02, .19, 0), (0, -.18, .285))))


def add_lights(bench):
    """The lamp on the rear rail rakes the tail from behind, a shaded task lamp the front strand; daylight from the hall fills."""
    work = np.array([0, -.03, .138])
    lamp, foot = np.array([.445, .335, .345]), REAR-.335
    bench.light('Bench', (.56, .030), lamp, work, 6200., NEUTRAL)
    bench.add('blackened', rounded_box((.64, .050, .020), lamp+(0, .010, .022), .004),
              *(rounded_box((.020, foot, .012), lamp+(x, foot/2, .034), .002, 1) for x in (-.25, .25)))
    toward = unit(np.array([-.86, .16, -.48]))
    lamp = work-.90*toward
    bench.light('Task', (.13, .09), lamp, work, 3400., WARM)
    side = unit(np.cross([0, 0, 1], toward))
    shade = lathe([(.026, -.030), (.100, .010), (.104, .012), (.108, .300), (.105, .300), (.101, .014), (.026, -.026)], 64, 30)
    bench.add('blackened', shade.moved(lamp-.004*toward, np.column_stack([side, np.cross(toward, side), toward])))
    # Its stand is clamped to the right edge of the deck.
    neck, foot = lamp-.03*toward, np.array([.835, lamp[1]+.10, 0])
    bench.add('steel', tube([foot, foot+(0, 0, .45), foot+(0, 0, .74), neck+(.02, .03, .10), neck], .008, 16))
    bench.add('blackened', rounded_box((.060, .070, .034), foot+(0, 0, .017), .004))
    bench.light('Day', (2.2, 1.5), (-2.30, -1.75, 1.35), (0, -.15, .20), 800., DAY)
    bench.light('Ceiling', (2.4, 1.2), (.7, -1.6, 2.3), (0, -.10, .1), 300., NEUTRAL)
    bench.light('Hall', (5., 6.), (-4.2, 1.5, 3.2), (-4.2, 1.5, GROUND), 4200., NEUTRAL)


def build(folder, maps, frames, fps) -> Set:
    """Author the whole set into ``folder`` with the maps that ``textures.write`` returned."""
    bench = Set(folder, frames, fps)
    define_finishes(bench, maps)
    for part in (add_deck, add_frame, add_bins, add_reels, add_tools, add_robot_supply, add_hall, add_lights):
        part(bench)
    return bench
