"""Daylight fruit prep counter around the recorded cut. Render only, in metres, with the worktop at z = 0.

The robot stands at the origin of an island. A sage cabinet run with a stone worktop, hand-made tiles and an oak shelf
turns the corner behind it, and a paned window beyond the board (+y) rakes the fruit.
"""
from __future__ import annotations

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import area_light, film_camera, look_at, matrix, new_stage, write_mesh
from litchisim.render.ovrtx.solids import Part, crease_normals, creased, grid_faces, lathe, merge, rounded_box, smoothstep, tube
from litchisim.render.ovrtx.usd import set_mdl_surface

from .finishes import ROOMS, Finishes, atlas_uv, noise, relief

FLOOR, WALL_X, WALL_Y = -.88, -1.52, -1.47
DISH = (.29, .422, 0.)
WINDOW_WALL, WINDOW, SUN = 2.05, (.62, .55, 1.30, 1.50), (.36, .80, .50)    # wall y; left, sill, width, height; direction


def turn(x=0., y=0., z=0.):
    return Rotation.from_euler('xyz', [x, y, z], degrees=True).as_matrix()


def turned(profile, sections=96, crease=40.):
    part = lathe(profile, sections)
    return creased(part.v, part.f, crease)


class Set:
    def __init__(self, stage, finish):
        self.stage, self.finish, self.count = stage, finish, 0
        self._looks()

    def _looks(self):
        f = self.finish
        shape = (2048, 2048)
        cloud, fine = noise(61, shape, (90, 120)), noise(62, shape, (2.2, 2.2))
        bands = noise(63, shape, (50, 420))
        stone = (1 + .16 * cloud + .10 * bands + .035 * fine)[..., None] * np.float32([.092, .089, .078])
        scuffs = smoothstep(noise(67, shape, (1.2, 26)) - 2.6) + smoothstep(noise(68, shape, (30, 1.2)) - 2.8)
        f.stone = f.surface(
            'Stone', diffuse_reflection_color_image=f.save('stone_color', stone + .05 * scuffs[..., None]),
            specular_reflection_weight=1., round_edges_radius=.004,
            geometry_normal_image=f.save('stone_normal', relief(5e-6 * fine + 4e-6 * noise(65, shape, (14, 14)), .9 / 2048)),
            specular_reflection_roughness_image=f.save('stone_rough', .25 + .045 * noise(66, shape, (45, 60)) + .015 * fine + .12 * scuffs))
        f.quartz = f.handled('Quartz', (.52, .50, .455), .30, .03, specular_reflection_ior=1.5)
        f.sage = f.handled('Sage', (.195, .225, .180), .45, .04, 3e-6)
        f.dark = f.handled('Plinth', (.045, .050, .042), .6, .04)
        f.plaster = f.photographed('Plaster', 'painted_plaster_wall', (1.35, 1.27, 1.12), .3)
        f.oak = f.photographed('Oak', 'oak_veneer_01', (.72, .70, .64), .5)
        f.walnut = f.photographed('Walnut', 'walnut_veneer', (.62, .50, .42), .6)
        f.floor = f.photographed('Floor', 'wood_floor', (.95, .90, .84), .6)
        f.steel = f.handled('Stainless', (.60, .59, .57), .24, .05, 1e-6, metalness=1.)
        f.water = UsdShade.Material.Define(self.stage, '/World/Finish/Water')
        set_mdl_surface(f.water, '/World/Finish/Water/Surface', 'OmniGlass.mdl', 'OmniGlass',
                        dict(glass_color=(.99, 1., 1.), glass_ior=1.333))
        f.brass = f.handled('Brass', (.62, .44, .22), .30, .06, metalness=1.)
        f.iron = f.handled('Iron', (.030, .029, .027), .5, .06, 5e-6)
        f.cream = f.handled('Cream', (.66, .61, .51), .24, .05, 5e-6, coat_weight=.6, coat_roughness=.06)
        f.glaze = f.handled('Glaze', (.050, .085, .080), .22, .05, 5e-6, coat_weight=.8, coat_roughness=.05)
        f.grout = f.handled('Grout', (.42, .40, .35), .8, .03)
        f.tiles = [f.handled(f'Tile{i}', c, .16, .04, 1.4e-5, coat_weight=.5, coat_roughness=.05)
                   for i, c in enumerate([(.60, .57, .49), (.53, .51, .44), (.64, .62, .55)])]
        weave_y, weave_x = np.meshgrid(np.arange(1024) * 2 * np.pi / 8, np.arange(1024) * 2 * np.pi / 8, indexing='ij')
        slub = noise(71, (1024, 1024), (2, 60)) + noise(72, (1024, 1024), (60, 2))
        weave = np.sin(weave_x) * np.sin(weave_y) * .5 + .12 * slub
        f.linen = f.surface(
            'Linen', diffuse_reflection_color_image=f.save('linen_color', (1 + .10 * weave + .05 * slub)[..., None] * [.60, .55, .455]),
            geometry_normal_image=f.save('linen_normal', relief(2.5e-5 * weave, .05 / 1024)), diffuse_reflection_roughness=.6,
            specular_reflection_weight=.15, specular_reflection_roughness=.8)

    def add(self, part, material, tile=.25, *, at=(0., 0., 0.), rotation=None, grain=False):
        """Write a part; ``grain`` runs the wood along the long side of a box."""
        if grain:
            part = part._replace(uv=np.c_[-part.uv[:, 1], part.uv[:, 0]])
        self.count += 1
        write_mesh(self.stage, f'/World/Set/part_{self.count:03d}', *part.moved(at, rotation), material, tile=tile)

    def room(self):
        f = self.finish
        self.add(rounded_box((4.6, 4.6, .02), (.75, .80, FLOOR - .01)), f.floor, 2., grain=True)
        self.add(rounded_box((.10, 4.6, 2.9), (WALL_X - .05, .80, FLOOR + 1.45)), f.plaster, 2.)
        self.add(rounded_box((4.6, .10, 2.9), (.75, WALL_Y - .05, FLOOR + 1.45)), f.plaster, 2.)
        # The window wall stays behind the camera: it frames the sun and shows in the steel.
        left, sill, width, height = WINDOW
        top, right, y = FLOOR + 2.9, left + width, WINDOW_WALL + .05
        for x0, x1, z0, z1 in ((WALL_X, left, FLOOR, top), (right, 3.05, FLOOR, top), (left, right, FLOOR, sill), (left, right, sill + height, top)):
            self.add(rounded_box((x1 - x0, .10, z1 - z0), ((x0 + x1) / 2, y, (z0 + z1) / 2)), f.plaster, 2.)
        bars = [rounded_box((.045, .05, height), (left + width / 2, y, sill + height / 2), .004)]
        bars += [rounded_box((width, .045, .035), (left + width / 2, y, sill + height * k / 3), .004) for k in (1, 2)]
        self.add(merge(bars), f.oak, .9)
        self.run(2.55, (WALL_X, WALL_Y), np.eye(3), 7)
        self.run(2.55, (WALL_X, WALL_Y + 2.55 + .62), turn(z=-90), 8)
        # Island carcass under the recorded slab, with drawer fronts towards the window and the cook.
        self.add(rounded_box((.90, 1.04, .66), (.0025, .031, -.445)), f.dark)
        self.add(rounded_box((.84, .98, .10), (.0025, .031, FLOOR + .05)), f.dark)
        fronts, pulls = [], []
        for z, height in ((-.205, .19), (-.42, .23), (-.66, .23)):
            for y in (-.232, .294):
                fronts.append(rounded_box((.020, .520, height), (.464, y, z), .003))
                pulls.append(tube([(.474, y - .07, z + .04), (.500, y - .07, z + .04), (.500, y + .07, z + .04), (.474, y + .07, z + .04)], .0045))
            fronts.append(rounded_box((.88, .020, height), (.0025, .562, z), .003))
        self.add(merge(fronts), f.sage)
        self.add(merge(pulls), f.brass)

    def run(self, length, corner, rotation, seed):
        """Base cabinets, worktop, splashback and shelf along a wall; local y points into the room."""
        f, rng = self.finish, np.random.default_rng(seed)

        def add(part, material, tile=.25, grain=False):
            if grain:
                part = part._replace(uv=np.c_[-part.uv[:, 1], part.uv[:, 0]])
            self.add(part, material, tile, at=(*corner, 0), rotation=rotation)

        add(rounded_box((length, .50, .72), (length / 2, .25, -.40)), f.dark)
        add(rounded_box((length, .44, .12), (length / 2, .22, FLOOR + .06)), f.dark)
        panels, pulls = [], []
        width = .425
        for i in range(round(length / width)):
            x = (i + .5) * width
            panels.append(rounded_box((width - .004, .020, .150), (x, .512, -.112), .003))
            panels.append(rounded_box((width - .004, .014, .545), (x, .509, -.464), .002))
            for dx, dz, w, h in ((0, .2425, width - .004, .06), (0, -.2425, width - .004, .06),
                                 (-.1805, 0, .06, .425), (.1805, 0, .06, .425)):
                panels.append(rounded_box((w, .010, h), (x + dx, .521, -.464 + dz), .002))
            pulls.append(tube([(x - .055, .522, -.112), (x - .055, .548, -.112), (x + .055, .548, -.112), (x + .055, .522, -.112)], .0045))
            pulls.append(lathe([(0, 0), (.006, 0), (.006, .012), (.014, .016), (.014, .024), (0, .026)], 32)
                         .moved((x + (.18 if i % 2 else -.18), .526, -.27), turn(x=-90)))
        add(merge(panels), f.sage)
        add(merge(pulls), f.brass)
        add(rounded_box((length, .560, .030), (length / 2, .280, -.015), .003), f.quartz, .8)
        add(rounded_box((length, .006, .74), (length / 2, .003, .37), .0005), f.grout)
        glazes = [[], [], []]
        for row in range(7):
            for x in np.arange(.053, length, .106):
                lean = turn(rng.normal(0, .5), 0, rng.normal(0, .5))
                tile = rounded_box((.1025, .010, .1025), radius=.0028).moved((x, .010 + rng.normal(0, .0004), .055 + .106 * row), lean)
                glazes[rng.integers(3)].append(tile._replace(uv=tile.uv + rng.uniform(0, 1, 2)))
        for tiles, glaze in zip(glazes, f.tiles):
            add(merge(tiles), glaze)
        add(rounded_box((length - .5, .200, .028), (length / 2 + .2, .116, .440), .003), f.oak, .9, grain=True)
        for x in np.linspace(.55, length - .15, 4):
            add(merge([rounded_box((.022, .005, .150), (x, .0175, .352), .001), rounded_box((.022, .180, .005), (x, .105, .4235), .001)]), f.iron)

    def crockery(self):
        """Working stock on the wall run and the shelf, everything standing on its own foot."""
        f = self.finish
        bowl = [(0, 0), (.42, 0), (.45, .04), (.80, .38), (1., .96), (1., 1.), (.965, 1.), (.77, .44), (.40, .11), (0, .10)]
        plate = [(0, 0), (.55, 0), (.58, .15), (1., .85), (1., 1.), (.97, 1.), (.56, .32), (0, .30)]
        jar = [(0, 0), (.92, 0), (1., .03), (1., .80), (.84, .90), (.84, 1.), (.78, 1.), (.78, .90), (.93, .79), (.93, .06), (0, .05)]
        pot = [(0, 0), (.95, 0), (1., .03), (1., .985), (1.03, 1.), (.97, 1.), (.97, .05), (0, .05)]

        def shaped(profile, radius, height):
            return turned(np.asarray(profile) * [radius, height])

        back, left = WALL_Y + .27, WALL_X + .27
        for i in range(6):
            self.add(shaped(plate, .125, .018), f.cream, at=(-.62 + .002 * (i % 3), back, .0105 * i))
        self.add(shaped(pot, .115, .150), f.steel, at=(-.98, back - .02, 0))
        self.add(shaped(pot, .085, .110), f.steel, at=(.52, back, 0))
        for i in range(3):
            self.add(shaped(bowl, .098, .066), f.glaze if i == 0 else f.cream, at=(left, -.62, .021 * i))
        crock = np.array([left + .02, -.20, 0])
        self.add(shaped(jar, .062, .155), f.cream, at=crock)
        for dx, dy, lean in ((-.020, .012, -9), (.018, .016, 8), (.004, -.022, 4)):
            spoon = tube([(0, 0, .012), (0, 0, .15), (0, 0, .25)], [.0045, .0050, .0060])
            head = turned([(0, -.032), (.018, -.020), (.023, 0), (.018, .022), (0, .032)], 32)
            head = head._replace(v=head.v * [1, .28, 1] + [0, 0, .278])
            for part in (spoon, head):
                self.add(part, f.oak, at=crock + [dx, dy, 0], rotation=turn(lean * .6, lean, 25 * lean))
        self.add(rounded_box((.022, .30, .42), radius=.008), f.walnut, .6, at=(WALL_X + .072, .25, .2115), rotation=turn(y=7))
        for x, y, kind, radius, height, look in (
                (-.86, .115, bowl, .080, .055, f.cream), (-.86, .115, bowl, .078, .054, f.cream), (-.58, .115, jar, .052, .125, f.glaze),
                (-.42, .115, jar, .046, .100, f.cream), (-.10, .115, plate, .092, .016, f.cream), (.16, .115, jar, .055, .135, f.cream),
                (.40, .115, bowl, .085, .060, f.glaze)):
            self.add(shaped(kind, radius, height), look, at=(x, WALL_Y + y, .4545))
        for y, kind, radius, height, look in ((-.75, jar, .052, .125, f.cream), (-.52, bowl, .085, .060, f.glaze), (-.15, jar, .046, .10, f.glaze),
                                              (.10, bowl, .080, .055, f.cream), (.42, jar, .055, .135, f.cream)):
            self.add(shaped(kind, radius, height), look, at=(WALL_X + .115, y, .4545))

    def island(self, specimen):
        """The dish of the original set, a steel bowl of rinsed fruit and a linen cloth, all clear of the sweep."""
        f = self.finish
        inner = np.array([[0, .17], [.45, .17], [.72, .32], [.88, .61], [.94, .97]])
        dish = np.vstack([[[0, 0], [.52, 0], [.55, .03], [.74, .16], [.92, .52], [1., .97], [.985, 1.], [.955, 1.]], inner[::-1]])
        self.add(turned(dish * [.108, .043], 160), f.cream, at=DISH)
        radius, height = .112, .072
        hollow = np.array([[0, .05], [.50, .05], [.75, .22], [.92, .62], [.985, .97]])
        steel = np.vstack([[[0, 0], [.52, 0], [.77, .17], [.945, .60], [1., .96], [1.025, .975], [1.025, 1.], [1., 1.]], hollow[::-1]])
        centre = np.array([-.305, -.365, 0.])
        self.add(turned(steel * [radius, height], 160), f.steel, at=centre)
        for i, (x, y, pose, size) in enumerate((((.046, .010), 0, (95, 0, 70), 1.0), ((-.026, .044), 0, (80, 14, 195), .97),
                                                ((-.030, -.042), 0, (98, 8, 318), 1.03), ((.010, .002), .048, (70, 30, 20), .95))):
            self.specimen(specimen, i, centre, x, y, pose, size, lambda r: height * np.interp(r / radius, *hollow.T))
        self.cloth((.158, -.385), 12.)
        # Drops shaken off the rinsed fruit, around both bowls only.
        rng, drops = np.random.default_rng(23), []
        for at, foot, count in ((np.array(DISH), .070, 26), (centre, .070, 34)):
            for _ in range(count):
                size, angle = rng.gamma(4., .00065), rng.uniform(0, 2 * np.pi)
                place = at + (foot + rng.uniform(.045, .075)) * np.array([np.cos(angle), np.sin(angle), 0])
                arc = np.linspace(0, 1, 9)
                dome = turned(np.vstack([[[0, 0]], np.c_[np.cos(arc * np.pi / 2), .42 * np.sin(arc * np.pi / 2)]]) * size, 32, 60.)
                drops.append(dome._replace(v=dome.v * [1, rng.uniform(.75, 1), 1]).moved(place + [0, 0, .00005], turn(z=rng.uniform(0, 180))))
        self.add(merge(drops), f.water)

    def specimen(self, mesh, index, centre, xy, lift, pose, size, floor):
        """One whole scanned fruit resting on the inner profile ``floor(radius)`` of a bowl."""
        points, faces, normals, uv = mesh
        rotation = turn(*pose)
        v = size * points @ rotation.T + [*xy, 0]
        v[:, 2] += np.max(floor(np.linalg.norm(v[:, :2], axis=1)) - v[:, 2]) + lift
        write_mesh(self.stage, f'/World/Set/Fruit{index}', v + centre, faces, normals @ rotation.T, uv,
                   UsdShade.Material.Get(self.stage, '/World/Finish/Fruit'))

    def cloth(self, at, angle):
        """A linen cloth folded in three, with soft rolled folds and creases."""
        rows, columns = 260, 220
        length, width = .205, .125
        for k, (shrink, thick) in enumerate(((1., .0045), (.985, .0045), (.965, .0050))):
            u, v = np.meshgrid(*(np.sin(np.linspace(-np.pi / 2, np.pi / 2, k)) for k in (rows, columns)), indexing='ij')
            edge = (1 - np.abs(u) ** 40) * (1 - np.abs(v) ** 26)
            lump = noise(81 + k, (rows, columns), (24, 20))
            crease = np.exp(-((u * .35 + v * .8 + .2 * lump - .3 * k + .2) / .05) ** 2)
            z = .0045 * k + (thick + .0006 * lump + .0016 * crease) * np.clip(edge, 0, 1) ** .5
            x = u * length / 2 * shrink * (1 + .012 * noise(91 + k, (rows, columns), (60, 60)))
            y = v * width / 2 * shrink * (1 + .02 * noise(95 + k, (rows, columns), (50, 50))) + .002 * k
            points, faces = np.dstack([x, y, z]).reshape(-1, 3), grid_faces(rows, columns)[:, ::-1]
            normals = crease_normals(points, faces, 80.).reshape(-1, 3)
            part = Part(points[faces].reshape(-1, 3), np.arange(faces.size).reshape(-1, 3), normals,
                        np.dstack([x, y]).reshape(-1, 2)[faces].reshape(-1, 2))
            self.add(part, self.finish.linen, .05, at=(*at, .0002), rotation=turn(z=90 + angle))


def _lights(stage, sky):
    """Morning sun and sky through the paned window beyond the board, plus the open room behind the camera."""
    left, sill, width, height = WINDOW
    y = WINDOW_WALL - .02
    for i in range(2):
        for j in range(3):
            eye = np.array([left + width * (i + .5) / 2, y, sill + height * (j + .5) / 3])
            area_light(stage, f'/World/Daylight/Pane{i}{j}', (width / 2 - .05, height / 3 - .05), eye, eye + [-.15, -1, -.25],
                       2700., (1., .955, .89))
    sun = UsdLux.DistantLight.Define(stage, '/World/Daylight/Sun')
    sun.CreateIntensityAttr(1650.)
    sun.CreateAngleAttr(1.6)
    sun.CreateColorAttr(Gf.Vec3f(1., .87, .68))
    sun.AddTransformOp().Set(matrix(look_at(SUN, (0., 0., 0.))))
    area_light(stage, '/World/Daylight/Rim', (.9, .5), (-.75, -1.05, 1.35), (.38, -.02, .08), 900., (.86, .93, 1.))
    area_light(stage, '/World/Daylight/Room', (1.2, .9), (1.55, -1.15, .75), (.42, 0., .07), 1100., (1., .985, .96))
    _reflectors(stage)
    dome = UsdLux.DomeLight.Define(stage, '/World/Daylight/Sky')
    dome.CreateIntensityAttr(280.)
    dome.CreateTextureFileAttr('./' + sky.as_posix())
    dome.CreateTextureFormatAttr('latlong')
    dome.AddRotateZOp().Set(150.)


# Bearings from the fruit in degrees: right of the lens, over the board, past the end of the island, behind the left hand.
GLINTS = ((-47, 14), (-47, 22), (-34, 11), (-24, 4), (-165, 50), (-165, 62), (-190, 56), (-145, 66), (-150, 77), (-112, 14),
          (-90, 8), (-72, 8), (-162, 12))
SPILLS = ((.405, -.052), (.418, -.032), (.428, -.050), (.441, -.018), (.436, -.074), (.412, -.086), (.455, .002), (.470, -.026))


def _reflectors(stage):
    """Cards of a food photographer: small bright panes that glint in the wet flesh, and a cool sheet for the blade."""
    fruit = np.array([.42, .01, .07])
    # Wide cards would wash the flesh out before it glints. The panes light the board too, because OVRTX forgets the
    # light links of a mesh once its topology changes.
    for i, (azimuth, elevation) in enumerate(GLINTS):
        toward = Rotation.from_euler('yz', [-elevation, azimuth], degrees=True).apply([1., 0., 0.])
        size, intensity = ((.085, .115), 16000.) if elevation > 45 else ((.055, .085), 22000.)      # high: for the lying slice
        pane = area_light(stage, f'/World/Daylight/Glint{i}', size, fruit + .70 * toward, fruit, intensity, (.95, .98, 1.))
        snoot = UsdLux.ShapingAPI.Apply(pane.GetPrim())                         # keeps most of the light off the worktop
        snoot.CreateShapingConeAngleAttr(24.)
        snoot.CreateShapingConeSoftnessAttr(0.)                                 # any softness dims the glints themselves
    # A standing face mirrors the board at its foot, so slivers of light lie there.
    for i, (x, y) in enumerate(SPILLS):
        area_light(stage, f'/World/Daylight/Spill{i}', (.007, .018), (x, y, .0385), (x, y, 1.), 20000., (.95, .98, 1.), up=(.7, -.7, 0.))
    # The blade is seen from above and mirrors the board in front of it. A card lying there shows as cool steel instead.
    for name, width, x, intensity, color in (('Steel', .34, .63, 280., (.86, .93, 1.)), ('SteelStrip', .05, .60, 600., (.90, .95, 1.))):
        sheet = area_light(stage, f'/World/Daylight/{name}', (width, .40), (x, -.16, .038), (x, -.16, 1.), intensity, color, up=(0., 1., 0.))
        only = UsdLux.LightAPI(sheet).GetLightLinkCollectionAPI()
        only.CreateIncludeRootAttr(False)
        only.IncludePath('/World/knife')


# Keys of each shot: sample at 25 fps, eye, aim, focus, focal length (mm), f-number. The last shot rises when the hand opens.
SHOTS = (
    ((0, (1.38, .51, .61), (.24, -.055, .140), (.40, -.05, .09), 33., 5.6),
     (67, (1.27, .465, .555), (.24, -.055, .140), (.40, -.05, .09), 33., 5.6)),
    ((68, (1.00, .30, .37), (.405, -.135, .115), (.40, -.02, .09), 40., 8.),
     (130, (.965, .285, .352), (.405, -.135, .115), (.40, -.02, .09), 40., 8.)),
    ((131, (.840, .262, .255), (.428, -.002, .068), (.420, -.002, .066), 62., 13.),
     (182, (.822, .262, .262), (.428, -.002, .068), (.420, -.002, .066), 62., 13.),
     (206, (.690, .272, .360), (.410, .010, .062), (.405, .012, .066), 60., 13.),
     (209, (.686, .273, .363), (.409, .010, .062), (.402, .013, .066), 60., 13.)),
)


def _lenses(stage, frames, fps):
    """Pick up from the cradle, carry to the board, then stay on the contact until both cut faces show."""
    begin = [min(frames, round(shot[0][0] * fps / 25)) for shot in SHOTS] + [frames]
    rows = []
    for shot, first, last in zip(SHOTS, begin, begin[1:]):
        times = [key[0] for key in shot]
        path = PchipInterpolator(times, [np.hstack(key[1:]) for key in shot])
        rows.extend(path(np.clip(np.arange(first, last) * 25 / fps, times[0], times[-1])))
    eye, aim, focus, lens, stop = np.split(np.array(rows), (3, 6, 9, 10), 1)
    film_camera(stage, '/World/CutCamera', eye, aim, focus, lens[:, 0], stop[:, 0])


def _recorded(finish, base, flesh):
    """Finishes for the simulated meshes; their geometry stays in the capture."""
    def mesh(name):
        return UsdGeom.Mesh.Get(base, f'/World/{name}/Geometry')

    rack = finish.handled('Rack', (.60, .59, .57), .27, .05, metalness=1., round_edges_radius=.0008)
    finish.robot(base)
    finish.knife(mesh('knife'))
    finish.board(mesh('cutting_board'))
    finish.fruit(mesh('wax_apple_dynamic'), flesh)
    for prim in base.GetPrimAtPath('/World').GetChildren():
        name = prim.GetName()
        if name == 'table_support':
            finish.solid(mesh(name), [finish.stone], tile=.9)
        elif name.startswith('knife_rack'):
            finish.solid(mesh(name), [rack])


def counter(folder, source, frames, fps, flesh):
    """Write stronger presentation opinions only, leaving the take immutable."""
    from .appearance import surface_shading

    path = folder / 'wax_set.usdc'
    stage = new_stage(path, frames=frames, fps=fps)
    base = Usd.Stage.Open(str(source))
    finish = Finishes(stage, folder)
    scene = Set(stage, finish)
    _recorded(finish, base, flesh)
    scene.room()
    scene.crockery()
    fruit = UsdGeom.Mesh.Get(base, '/World/wax_apple_dynamic/Geometry')
    points = np.asarray(fruit.GetPointsAttr().Get(0), float)
    points -= (points.min(0) + points.max(0)) / 2
    faces = np.asarray(fruit.GetFaceVertexIndicesAttr().Get(0)).reshape(-1, 3)
    normals = surface_shading(points, faces, np.asarray(fruit.GetDisplayColorPrimvar().Get(0)), flesh)
    scene.island((points, faces, normals.reshape(-1, 3, 3), atlas_uv(points, faces, np.zeros(len(faces), bool), np.eye(3))))
    _lights(stage, finish.copy(ROOMS / 'hdri/residential_garden_2k.hdr'))
    _lenses(stage, frames, fps)
    stage.GetRootLayer().Save()
    return path
