"""Render-only summer kitchen around the lychee task: oak table, window light, fruit and crockery.

Everything is authored in real metres with the table top at z = 0, x to the robot's right and y
away from the robot, which works with the windows behind it, some 0.6 m above the table; ``PLACE`` maps the set into
the workcell. Nothing here is simulated.
"""
from __future__ import annotations

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import area_light, look_at, matrix, write_mesh
from litchisim.render.ovrtx.solids import Part, creased, grid_faces, lathe, merge, rounded_box, tube

from .display_surface import vertex_normals
from .materials import ROOMS
from .skin import wave_noise

SKY = ROOMS / 'hdri/residential_garden_2k.hdr'      # what the windows show and the room reflects; any lat-long map works
PLACE = np.array([[0., 1., 0., .50], [-1., 0., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])
FLOOR, CEILING, WORKTOP = -.74, 1.86, .16
LEFT, RIGHT, FRONT, BACK = -2.15, 2.6, -2.8, 2.35

# Openings in the walls: from, to, sill, head.
SINK_WINDOW = -1.35, -.25, .42, 1.50
SIDE_WINDOW = -1.75, .25, .22, 1.66
MORNING_WINDOW = -2.0, -.70, .22, 1.72
FRONT_WINDOW = -2.0, -.45, .22, 1.72
DOOR_GLASS = .62, 1.02, -.10, 1.50
FRUIT = 0., .14, .62                                   # where the robot peels


def rotation(x=0., y=0., z=0.):
    return Rotation.from_euler('xyz', [x, y, z], degrees=True).as_matrix()


def spline(points, count=20):
    points = np.asarray(points, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return CubicSpline(t / t[-1], points)(np.linspace(0, 1, count))


def turned(profile, sections, crease=40.):
    """A lathed part with area-weighted normals, which keep a long wall flat beside a small bevel."""
    part = lathe(profile, sections)
    return creased(part.v, part.f, crease)


def sheet(points, uv=None):
    """A smooth surface through a (rows, columns, 3) grid, facing rows x columns."""
    v, f = points.reshape(-1, 3), grid_faces(*points.shape[:2])[:, ::-1]
    return Part(v, f, vertex_normals(v, f), uv)


def leaflet(length, width, *, droop, fold, seed, rows=64, columns=41):
    """Lychee leaflet along +x from its stalk: lanceolate, folded on the midrib, with a curled tip."""
    s, t = np.meshgrid(np.linspace(0, 1, rows), np.linspace(-1, 1, columns), indexing='ij')
    outline = np.sin(np.pi * s ** .82) ** .85 * (1 - .25 * s)
    y = np.maximum(outline / outline.max(), .012) * t * width / 2
    wave = .0018 * np.sin(9 * np.pi * s + seed) * t ** 2 + .0012 * np.sin(3.1 * np.pi * s + 2 * seed)
    z = fold * np.abs(y) - droop * length * s ** 2 / 2 + wave - .0004 * np.exp(-(9 * t) ** 2)
    return sheet(np.dstack([s * length, y, z]), np.dstack([s, (t + 1) / 2]).reshape(-1, 2))


class Kitchen:
    def __init__(self, stage, looks):
        self.stage, self.looks, self.count = stage, looks, 0
        UsdGeom.Xform.Define(stage, '/World/Kitchen').AddTransformOp().Set(matrix(PLACE))

    def build(self, fruit):
        """Author the set; ``fruit`` is a whole lychee of unit radius."""
        self._table()
        self._room()
        self._cabinets()
        self._crockery()
        self._plants()
        self._furniture()
        self._cloth()
        self._bowl(fruit)
        self._branch(fruit)

    def add(self, part, material, tile=1.):
        self.count += 1
        write_mesh(self.stage, f'/World/Kitchen/part_{self.count:03d}', *part, material, tile=tile)

    def _lychee(self, fruit, radius, centre, crown, spin, look):
        """A whole fruit with its crown turned to ``crown`` and the stub of its stalk."""
        z = np.asarray(crown, float) / np.linalg.norm(crown)
        x = np.cross(z, [.48, .60, .64])
        x /= np.linalg.norm(x)
        turn = np.stack([x, np.cross(z, x), z], 1) @ rotation(z=spin)
        self.add(fruit._replace(v=fruit.v * radius).moved(centre, turn), look)
        stub = turned([(0, -1.10), (.085, -1.10), (.105, -1.07), (.10, -1.01), (.16, -.985), (.20, -.93), (0, -.93)], 20)
        self.add(stub._replace(v=stub.v * radius).moved(centre, turn), self.looks.bark)

    def _bowl(self, fruit):
        """A glass bowl of the same fruit, below and beyond the hands."""
        base, inner, rim, thick = np.array([-.01, .66, 0.]), .150, .072, .0042
        dip = np.linspace(0, np.arccos(1 - rim / inner), 28)                    # angle of the inside from its lowest point
        inside = np.c_[inner * np.sin(dip), .006 + inner * (1 - np.cos(dip))]
        outside = np.c_[(inner + thick) * np.sin(dip), .006 - thick + (inner + thick) - (inner + thick) * np.cos(dip)]
        lip = (inside[-1] + outside[-1]) / 2 + [0, .0022]
        foot = [(0, .0004), (.044, .0004), (.047, .0012), (.0475, .0035)]
        outside = outside[outside[:, 0] > .050]
        self.add(turned([*foot, *outside, lip, *inside[::-1]], 160, 50.).moved(base), self.looks.glass)
        rng = np.random.default_rng(14)
        size = rng.uniform(.0162, .0183, 23)
        at = np.c_[rng.normal(0, .035, (23, 2)), np.linspace(.04, .20, 23)]
        hollow = np.array([0, 0, .006 + inner])
        for _ in range(3000):                                                   # let the fruit sink into a stable heap
            at[:, 2] -= .00012
            for _ in range(3):
                apart = at[:, None] - at[None]
                distance = np.linalg.norm(apart, axis=2) + np.eye(23)
                push = np.clip(.985 * (size[:, None] + size[None]) - distance, 0, None) * (1 - np.eye(23))
                at += .25 * (apart / distance[..., None] * push[..., None]).sum(1)
                out = at - hollow
                reach = np.linalg.norm(out, axis=1)
                over = np.clip(reach - (inner - size), 0, None) * (at[:, 2] < rim + .01)
                at -= out / reach[:, None] * over[:, None]
        for i in range(23):
            self._lychee(fruit, size[i], base + at[i], rng.normal(size=3) + [0, -.3, .3], rng.uniform(0, 360),
                         self.looks.rinds[i % 3])

    def _table(self):
        size, centre = np.array([2.05, 1.62, .034]), np.array([-.04, .01, -.017])
        top = rounded_box(size, centre, .0045, 5)
        u, v = ((top.v - centre) / size + .5)[:, :2].T
        edge = np.arange(len(u)) < len(u) * 2 / 3                   # only the last two of the six faces look up and down
        self.add(top._replace(uv=np.c_[u, np.where(edge, top.v[:, 2], v)]), self.looks.table)
        for y in (-.72, .74):
            self.add(rounded_box((1.78, .024, .09), (-.04, y, -.08)), self.looks.oak)
            for x in (-.96, .88):
                self.add(rounded_box((.07, .07, .70), (x, y, -.385), .004), self.looks.oak)

    def _room(self):
        looks = self.looks
        size, centre = (RIGHT - LEFT, BACK - FRONT, .02), ((LEFT + RIGHT) / 2, (FRONT + BACK) / 2)
        self.add(rounded_box(size, (*centre, FLOOR - .01), .001), looks.floor, tile=2.)
        self.add(rounded_box(size, (*centre, CEILING + .01), .001), looks.trim)
        self._wall(1, BACK, (LEFT, RIGHT), SINK_WINDOW, (-.822, -.778, .42, 1.50), (-1.35, -.25, .98, 1.01))
        self._wall(0, LEFT, (FRONT, BACK), SIDE_WINDOW, (-.775, -.725, .22, 1.66))
        self._wall(0, RIGHT, (FRONT, BACK), MORNING_WINDOW, (-1.0, -.95, .22, 1.72), (-2.0, -.70, 1.04, 1.075))
        self._wall(1, FRONT, (LEFT, .1), FRONT_WINDOW, (-1.255, -1.195, .22, 1.72), (-2.0, -.45, 1.10, 1.135))
        self._wall(1, FRONT, (.1, RIGHT), DOOR_GLASS)
        self.add(rounded_box((1.22, .17, .025), (-.80, BACK - .02, .408), .004), looks.trim)                    # window sill
        self.add(rounded_box((.085, .010, .085), (.30, BACK - .012, .32), .006), looks.trim)                    # socket
        # Sheer cotton pulled to both sides of the side window.
        u, z = np.meshgrid(np.linspace(0, 1, 160), np.linspace(1.76, -.55, 50), indexing='ij')
        for y, width, seed in ((-1.84, .44, 1), (.36, .44, 2)):
            fold = (.030 * np.sin(2 * np.pi * 6.5 * u + seed + .5 * np.sin(2.1 * z))
                    + .012 * np.sin(2 * np.pi * 15 * u + 2 * seed))
            gather = 1 + .10 * np.cos(np.pi * (z - .4))
            self.add(sheet(np.dstack([LEFT + .05 + fold, y + (u - .5) * width * gather, z])), looks.sheer)
        self.add(tube([(LEFT + .05, -2.16, 1.78), (LEFT + .05, .68, 1.78)], .009), looks.brass)

    def _wall(self, axis, at, ends, opening, *bars):
        """Plaster wall whose inside lies on the plane ``axis`` = ``at``, with one opening; ``bars`` make it a window."""
        a, b, sill, head = opening
        outward = np.sign(at)

        def slab(low, high, bottom, top, depth, thickness, radius):
            size, centre = [high - low, thickness, top - bottom], [(low + high) / 2, at + outward * depth, (bottom + top) / 2]
            if axis == 0:
                size[:2], centre[:2] = size[1::-1], centre[1::-1]
            return rounded_box(size, centre, radius)

        for span in ((ends[0], a, FLOOR, CEILING), (b, ends[1], FLOOR, CEILING), (a, b, FLOOR, sill), (a, b, head, CEILING)):
            self.add(slab(*span, .06, .12, .001), self.looks.plaster, tile=2.)
        if bars:
            frame = (a, a + .05, sill, head), (b - .05, b, sill, head), (a, b, sill, sill + .05), (a, b, head - .05, head)
            for span in (*frame, *bars):
                self.add(slab(*span, .05, .06, .004), self.looks.trim)

    def _cabinets(self):
        """The run under the sink window: doors, worktop, splashback tiles and a shelf."""
        looks = self.looks
        for i, x in enumerate(np.arange(LEFT + .32, RIGHT - .2, .60)):
            # The carcass stands a hair above the stone, so the worktop shows its paint inside a stone edge.
            self.add(rounded_box((.594, .55, .802), (x, BACK - .28, FLOOR + .50)), looks.paint)
            self.add(rounded_box((.584, .02, .775), (x, BACK - .565, FLOOR + .50), .003), looks.paint)
            for dx, dz, width, height in ((0, .33, .584, .07), (0, -.33, .584, .07), (-.257, 0, .07, .66), (.257, 0, .07, .66)):
                self.add(rounded_box((width, .012, height), (x + dx, BACK - .58, FLOOR + .50 + dz), .003), looks.paint)
            handle = x + (.17 if i % 2 else -.17), BACK - .605, FLOOR + .80
            self.add(rounded_box((.13, .012, .012), handle, .005), looks.brass)
        self.add(rounded_box((RIGHT - LEFT, .62, .038), ((LEFT + RIGHT) / 2, BACK - .31, WORKTOP - .019), .004), looks.stone)
        rng = np.random.default_rng(12)
        tiles = []
        for row in range(7):
            z = WORKTOP + .036 + row * .072
            for x in np.arange(LEFT + .075 + (row % 2) * .075, RIGHT, .150):
                if not (SINK_WINDOW[0] - .08 < x < SINK_WINDOW[1] + .08 and z > SINK_WINDOW[2] - .06):
                    tiles.append(rounded_box((.147, .008, .069), (x, BACK - .004 + rng.uniform(-.0006, .0006), z)))
        self.add(merge(tiles), looks.tile)
        self.add(rounded_box((1.35, .20, .030), (.98, BACK - .10, .86), .003), looks.oak)                  # shelf above the tiles

    def _crockery(self):
        """On the worktop: a jar of wooden spoons, a steel pot, two boards and a bowl of lemons."""
        looks = self.looks
        jar = [(0, 0), (.055, 0), (.055, .1472), (.0495, .16), (0, .16)]
        pot = [(0, 0), (.09, 0), (.09, .184), (.081, .20), (.0855, .20), (.0855, .218), (0, .22)]
        self.add(turned(jar, 48).moved((.22, BACK - .22, WORKTOP)), looks.terracotta)
        self.add(turned(pot, 48).moved((.62, BACK - .28, WORKTOP)), looks.steel)
        for dx, lean in ((-.02, -.018), (.015, .015), (0., .036), (-.01, -.039)):
            spoon = spline([(0, 0, .08), (lean / 2, .01, .2), (lean, .012, .33)])
            self.add(tube(spoon + [.22 + dx, BACK - .22, WORKTOP], .006), looks.walnut)
        self.add(rounded_box((.30, .02, .40), (1.45, BACK - .06, WORKTOP + .20), .01), looks.walnut)
        self.add(rounded_box((.23, .02, .30), (1.62, BACK - .085, WORKTOP + .15), .01), looks.oak)
        centre = np.array([-.02, BACK - .42, WORKTOP])
        bowl = [(0, .001), (.0675, 0), (.075, .004), (.12, .03825), (.15, .085), (.146, .085), (.1155, .0408), (.063, .010),
                (0, .009)]
        self.add(lathe(bowl, 64).moved(centre), looks.blue_glaze)
        rng = np.random.default_rng(4)
        ring = np.linspace(0, np.pi, 24)
        lemon = lathe(np.c_[.031 * np.sin(ring) ** .9, -.042 * np.cos(ring) - .004 * np.cos(ring) ** 15], 32)
        for i in range(7):
            at = (.055 * np.cos(1.05 * i), .055 * np.sin(1.05 * i), .065) if i < 6 else (0, 0, .10)
            self.add(lemon.moved(centre + at, rotation(*rng.uniform(0, 360, 3))), looks.lemon)

    def _plants(self):
        pots, blue = self.looks.terracotta, self.looks.blue_glaze
        self._plant((-.30, BACK - .30, WORKTOP), .46, 60, .12, .062, blue, 9)
        self._plant((1.12, BACK - .24, WORKTOP), .34, 46, .075, .034, pots, 10)
        self._plant((2.12, -2.32, FLOOR), 1.75, 54, .27, .085, pots, 5)
        self._plant((-.42, BACK - .07, .425), .19, 34, .055, .030, pots, 6)
        self._plant((-1.10, BACK - .07, .425), .23, 40, .065, .034, pots, 7)

    def _plant(self, base, height, count, leaf, width, pot, seed):
        rng = np.random.default_rng(seed)
        r = .12 * height ** .7
        profile = [(0, 0), (.72 * r, 0), (r, 1.7 * r), (1.06 * r, 1.7 * r), (1.06 * r, 1.95 * r), (.95 * r, 1.95 * r),
                   (.93 * r, 1.6 * r), (0, 1.6 * r)]
        self.add(turned(profile, 64).moved(base), pot)
        soil = np.asarray(base, float) + [0, 0, 1.5 * r]
        leaves = []
        for i in range(count):
            tip = soil + [0, 0, .1 * r] + np.r_[rng.normal(0, .10 * height, 2), rng.uniform(.25, .95) * (height - 1.6 * r)]
            if i % 3 == 0:
                bend = (soil + tip) / 2 + np.r_[rng.normal(0, .03 * height, 2), 0]
                self.add(tube(spline([soil, bend, tip]), .0028 + .0018 * height, 8), self.looks.bark)
            blade = leaflet(leaf * rng.uniform(.7, 1.15), width * rng.uniform(.8, 1.2), droop=rng.uniform(.5, 1.3), fold=.3,
                            seed=i, rows=24, columns=11)
            leaves.append(blade.moved(tip, rotation(x=rng.normal(0, 22), y=rng.uniform(-50, 5), z=rng.uniform(0, 360))))
        self.add(merge(leaves), self.looks.leaf)

    def _furniture(self):
        """Two chairs tucked under the far side of the table and a glass of water."""
        looks = self.looks
        for x, turn in ((-.52, 4), (.46, -7)):
            for size, at in (((.42, .40, .03), (0, 0, 0)),
                             ((.035, .035, .44), (-.18, -.17, -.22)), ((.035, .035, .44), (.18, -.17, -.22)),
                             ((.035, .035, .92), (-.18, .18, .02)), ((.035, .035, .92), (.18, .18, .02)),
                             ((.36, .018, .07), (0, .18, .43)), ((.36, .018, .05), (0, .18, .27)),
                             ((.36, .018, .05), (0, .18, .13))):
                self.add(rounded_box(size, at, .004).moved((x, 1.10, -.30), rotation(z=turn)), looks.walnut)
        at = (.30, .64, 0.)
        tumbler = [(0, 0), (.027, 0), (.029, .002), (.035, .112), (.0347, .1145), (.0335, .1145), (.033, .112), (.0272, .009),
                   (.024, .007), (0, .007)]
        water = [(0, .0072), (.0238, .0072), (.02715, .0093), (.0314, .079), (.0322, .0805), (.0306, .0795), (0, .0792)]
        self.add(turned(tumbler, 128, 50.).moved(at), looks.glass)
        self.add(turned(water, 128, 50.).moved(at), looks.water)

    def _cloth(self):
        """Folded linen napkin, pushed aside: two layers with soft creases."""
        rows, columns = 260, 200
        x, y = np.meshgrid(np.linspace(-.20, .20, rows), np.linspace(-.135, .135, columns), indexing='ij')
        flat = np.dstack([x, y, 0 * x]).reshape(-1, 3)

        def noise(wavelength, seed, channels=1):
            return wave_noise(flat, wavelength, seed, channels).reshape(rows, columns, channels)

        rng = np.random.default_rng(31)
        ridge = np.zeros_like(x)
        for angle, offset, height, width in ((24, .03, .0085, .012), (-38, -.05, .0055, .010), (61, .07, .0050, .009),
                                             (8, -.085, .0065, .014), (-12, .10, .0045, .009)):
            c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            across = x * s - y * c + offset + .010 * noise(.16, angle + 100)[..., 0]
            fade = .45 + .55 * np.exp(-((x * c + y * s - rng.uniform(-.08, .08)) / .10) ** 2)
            ridge = np.maximum(ridge, height * np.exp(-(across / width) ** 2) * fade)
        z = .0022 + ridge + .0011 * (1 + noise(.055, 3)[..., 0])
        hem = np.clip(np.minimum(.20 - np.abs(x), .135 - np.abs(y)) / .012, 0, 1)
        z = np.where(hem < 1, np.maximum(z * hem ** .5, .0012), z)
        wobble = .006 * noise(.13, 5, 2)
        plane = np.dstack([x, y])
        for stretch, shake, turn, at, height in ((1., 1., -24, (.50, .46), z),
                                                 (1.03, .6, -21, (.506, .466), np.minimum(.25 * z, .002))):
            spread = (plane * stretch + wobble * shake) @ rotation(z=turn)[:2, :2].T + at
            self.add(sheet(np.dstack([spread, height]), plane.reshape(-1, 2)), self.looks.linen, tile=.052)

    def _branch(self, fruit):
        """A cut branch with fruit and leaves, lying to the left."""
        branch = spline([(-.87, -.13, .034), (-.73, -.07, .036), (-.60, -.02, .032), (-.49, .02, .036), (-.405, .05, .030)], 60)
        self.add(tube(branch, np.linspace(.0040, .0022, 60)), self.looks.bark)
        rng = np.random.default_rng(17)
        for i, (node, x, y) in enumerate(((17, -.76, -.175), (24, -.695, .035), (32, -.635, -.105), (40, -.57, .065),
                                          (47, -.535, -.055), (57, -.455, .115))):
            radius = .0192 + .0012 * rng.uniform(-1, 1)
            centre = np.array([x, y, radius * .97])
            aim = branch[node] - centre + [0, 0, .012]
            aim /= np.linalg.norm(aim)
            neck = centre + aim * radius * .98
            stalk = spline([branch[node], (branch[node] + neck) / 2 + [0, 0, .008], neck + aim * .006, neck])
            self.add(tube(stalk, .0015), self.looks.bark)
            self._lychee(fruit, radius, centre, -aim, 70. * i, self.looks.rinds[i % 3])
        for i, (node, z, y, x, size) in enumerate(((7, 150, -14, 18, 1.1), (11, -70, -6, -20, 1.0), (21, 110, -10, 12, 1.05),
                                                   (29, -40, -20, 8, .9), (36, 100, -12, -14, 1.0), (54, 35, -14, 10, .95),
                                                   (59, -55, -10, -8, 1.0))):
            leaf = leaflet(.105 * size, .033 * size, droop=.5, fold=.28, seed=i).moved(branch[node], rotation(x, y, z))
            leaf.v[:, 2] = np.maximum(leaf.v[:, 2], .0012)                  # resting on the table
            self.add(leaf, self.looks.leaf)

    @staticmethod
    def light(lights, sun, card=None):
        """Sky and a low sun of ``sun`` degrees across, with a soft rectangle in every opening.

        ``card``: (width, height), place and intensity of a soft light that only shines on the flesh, for close-ups.
        """
        sky = UsdLux.DomeLight.Define(lights, '/World/Lights/Sky')
        sky.CreateIntensityAttr(3840.)
        sky.CreateTextureFileAttr(str(SKY))
        sky.CreateTextureFormatAttr('latlong')
        sky.GetPrim().CreateAttribute('visibleInPrimaryRay', Sdf.ValueTypeNames.Bool).Set(True)
        sky.AddRotateZOp().Set(60.)
        disc = UsdLux.DistantLight.Define(lights, '/World/Lights/Sun')
        disc.CreateIntensityAttr(2200.)
        disc.CreateAngleAttr(float(sun))
        disc.CreateColorAttr(Gf.Vec3f(1., .945, .85))
        disc.GetPrim().CreateAttribute('visibleInPrimaryRay', Sdf.ValueTypeNames.Bool).Set(False)
        disc.AddTransformOp().Set(matrix(PLACE @ look_at((.85, -.45, .28), (0., 0., 0.))))

        def panel(name, size, eye, target, intensity, color):
            eye, target = (PLACE[:3, :3] @ p + PLACE[:3, 3] for p in (eye, target))
            return area_light(lights, f'/World/Lights/{name}', size, eye, target, intensity, color)

        panel('Window', (2.0, 1.44), (LEFT - .13, -.75, .94), (0, -.75, .59), 6080., (1., .985, .95))
        panel('Sink', (1.10, 1.08), (-.80, BACK + .14, .96), (-.80, 0, .66), 1920., (.96, .98, 1.))
        panel('Ceiling', (2.4, 2.0), (.1, -.1, 1.82), (.1, 0., 0.), 320., (1., .98, .95))
        # Bright sky seen through two panes and a narrow door glass: these are the crisp reflections in the wet flesh.
        for name, x, z, size, intensity in (
                ('LowerLeftPane', -1.50, .74, (.32, .50), 24000.), ('UpperLeftPane', -1.50, 1.26, (.32, .44), 24000.),
                ('LowerRightPane', -1.14, .74, (.32, .50), 24000.), ('UpperRightPane', -1.14, 1.26, (.32, .44), 24000.),
                ('DoorGlass', .82, .90, (.22, .95), 16000.)):
            panel(name, size, (x, FRONT - .14, z), (x, 0, z), intensity, (1., .985, .955))
        if card:
            size, at, intensity = card
            only = UsdLux.LightAPI(panel('Card', size, at, FRUIT, intensity, (.96, .985, 1.))).GetLightLinkCollectionAPI()
            only.CreateIncludeRootAttr(False)
            only.IncludePath('/World/Fruit/Aril')
