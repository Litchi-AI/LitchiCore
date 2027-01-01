"""Deterministic procedural maps. Every map is drawn here; there are no photo textures.

Pork and board are solid materials: each texel is evaluated at its rest position in metres, so fibres, fat and
growth rings continue around every edge and stay fixed to the tissue as it deforms.
"""

from pathlib import Path

import numpy as np
from scipy.fft import fftfreq, irfft2, rfft2, rfftfreq
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from litchisim.render.finish import encoded, linear, normal_map, save_map
from litchisim.render.ovrtx.solids import smoothstep

SURFACES = ('top', 'front', 'back', 'near', 'far')      # +z (and -z), -y, +y, +x, -x


TILT = Rotation.from_euler('xyz', (31, 47, 23), degrees=True).as_matrix().astype(np.float32)   # hides lattice axes


def srgb(*color):
    return linear(np.array(color)/255)


def step(a, b, x):
    return smoothstep((x-a)/(b-a))


def mix(a, b, w):
    w = np.asarray(w, np.float32)
    return a+(b-a)*(w[..., None] if np.ndim(a) and np.shape(a)[-1] == 3 and w.ndim else w)


def noise(p, cell, seed, octaves=1, gain=.5):
    """Smooth solid noise with unit deviation; ``cell`` is the feature size along each axis in metres."""
    total = np.zeros(p.shape[:-1], np.float32)
    for k in range(octaves):
        lattice = np.random.default_rng((seed, k)).standard_normal((64, 64, 64)).astype(np.float32)
        at = np.moveaxis(p, -1, 0)/np.reshape(np.broadcast_to(cell, 3), (3,)+(1,)*(p.ndim-1))*2**k+7.3*k
        whole = np.floor(at)
        total += gain**k*map_coordinates(lattice, whole+smoothstep(at-whole), order=1, mode='grid-wrap')
    return total/.62/np.sqrt(sum(gain**(2*k) for k in range(octaves)))


def lines(field, pitch, width):
    """Coverage of the zero lines of ``field`` (at least 0) drawn ``width`` metres wide wherever they cross a chart."""
    slope = np.hypot(*np.gradient(gaussian_filter(field, 1.5), pitch))
    return 1-step(.35, 1.0, field/np.maximum(slope*width, 1e-4))


def bundles(yz, size, seed):
    """Fibre bundles across the grain: distance to the nearest wall in units of ``size`` and a tint per bundle."""
    rng = np.random.default_rng(seed)
    y, z = np.meshgrid(np.arange(-.075, .075, size), np.arange(-.005, .105, size), indexing='ij')
    centres = np.c_[y.ravel(), z.ravel()]+rng.uniform(-.42, .42, (y.size, 2))*size
    d, i = cKDTree(centres).query(yz.reshape(-1, 2), k=2, workers=-1)
    wall, tint = (d[:, 1]-d[:, 0])/size, rng.normal(size=y.size)[i[:, 0]]
    return wall.reshape(yz.shape[:-1]).astype(np.float32), tint.reshape(yz.shape[:-1])


class Atlas:
    """Planar charts of a block-shaped solid. ``charts`` maps a surface to its projection axes and texel origin."""

    def __init__(self, low, high, pitch, surfaces=SURFACES):
        self.low, self.pitch, self.charts = np.asarray(low)-4*pitch, pitch, {}
        size = np.ceil((np.asarray(high)+4*pitch-self.low)/pitch).astype(int)
        row = 0
        for name in surfaces:
            a, b = {'top': (0, 1), 'front': (0, 2), 'back': (0, 2)}.get(name, (1, 2))
            self.charts[name] = a, b, row, (size[b], size[a])
            row += size[b]
        self.shape = row, max(shape[1] for *_, shape in self.charts.values())

    def surface_of(self, normals):
        """Name of the chart that each outward normal projects to."""
        axis = np.abs(normals).argmax(-1)
        positive = np.take_along_axis(normals, axis[..., None], -1)[..., 0] > 0
        return np.where(axis == 2, 'top', np.where(axis == 1, np.where(positive, 'back', 'front'),
                                                   np.where(positive, 'near', 'far')))

    def uv(self, points, names):
        """Texture coordinates of ``points`` (faces, 3, 3) on the chart of each face."""
        out = np.empty((*points.shape[:2], 2))
        for name, (a, b, row, shape) in self.charts.items():
            pick = names == name
            out[pick, :, 0] = (points[pick][..., a]-self.low[a])/self.pitch/self.shape[1]
            up = (points[pick][..., b]-self.low[b])/self.pitch
            out[pick, :, 1] = 1-(row+shape[0]-up)/self.shape[0]
        return out

    def texels(self, name):
        """Rest coordinates (rows, columns) along both chart axes; rows run from high to low."""
        a, b, _, (rows, columns) = self.charts[name]
        return np.meshgrid(self.low[a]+(np.arange(columns)+.5)*self.pitch,
                           self.low[b]+(rows-np.arange(rows)-.5)*self.pitch)

    def paint(self, folder, name, draw):
        """Evaluate ``draw(surface, first, second)`` -> linear colour, roughness and height (m) on every chart."""
        color = np.zeros((*self.shape, 3), np.float32)
        rough, normal = np.full(self.shape, .5, np.float32), np.full((*self.shape, 3), (.5, .5, 1), np.float32)
        for surface, (_, _, row, (rows, columns)) in self.charts.items():
            at = slice(row, row+rows), slice(0, columns)
            color[at], rough[at], height = draw(surface, *self.texels(surface))
            normal[at] = normal_map(height, self.pitch)
        return save(folder, name, color=color, rough=rough, normal=normal)


def save(folder, name, **maps):
    """Write the maps of one finish. Paths are relative to a stage folder beside ``folder``, so a take can move."""
    return {kind: Path('..')/folder.name/save_map(folder/f'{name}_{kind}.png', encoded(x) if kind == 'color' else x).name
            for kind, x in maps.items()}


def spread(points, values, x, y):
    """Interpolate vertex ``values`` over a chart, extended past its outline."""
    rows, columns = np.linspace(0, x.shape[0]-1, 90), np.linspace(0, x.shape[1]-1, 160)
    gx, gy = np.meshgrid(x[0, columns.astype(int)], y[rows.astype(int), 0])
    inside = LinearNDInterpolator(points, values)(gx, gy)
    outside = NearestNDInterpolator(points, values)(gx, gy)
    grid = np.where(np.isnan(inside), outside, inside)
    at = np.meshgrid(np.arange(x.shape[0])/(x.shape[0]-1)*89, np.arange(x.shape[1])/(x.shape[1]-1)*159, indexing='ij')
    return np.stack([map_coordinates(grid[..., k], at, order=1) for k in range(grid.shape[-1])], -1).astype(np.float32)


LEAN, DEEP, PALE = srgb(224, 156, 147), srgb(180, 98, 95), srgb(234, 192, 183)
FAT, BLUSH, SINEW = srgb(240, 230, 216), srgb(233, 196, 181), srgb(230, 202, 194)


def pork(p, depth, side, skin, pitch):
    """Colour, roughness and height of a loin whose fibres run along x.

    ``depth`` is the distance below the fat side, ``side`` runs from -1 to 1 across the loin, and ``skin`` is 1 on
    the outside of the muscle, where torn membrane remains, and 0 on cut faces.
    """
    sway = np.stack([noise(p, (.045, .022, .022), s, 2) for s in (1, 2)], -1)*.0022
    yz = p[..., 1:]+sway+np.stack([noise(p, (.012, .0012, .0012), s, 2) for s in (3, 4)], -1)*.00026
    if skin:
        # Along the grain the bundles are spindles: cells drawn out 30 times along x, 1-2 mm across, in larger strands.
        across = p[..., 2]+.6*sway[..., 0]+.0005*noise(p, (.040, .0045, .0045), 29, 2)
        wall, tint = bundles(np.stack([p[..., 0]/30, across], -1), .00150, 5)
        group_wall, group = bundles(np.stack([p[..., 0]/24, across+.3*sway[..., 1]], -1), .0062, 6)
    else:
        wall, tint = bundles(yz, .00115, 5)
        group_wall, group = bundles(yz+sway, .0080, 6)
    fibre = noise(p, (.022, .00030, .00030), 7, 2)
    strand = noise(p, (.050, .0010, .0010), 28, 2)
    cloud = noise(p, (.030, .012, .012), 8, 4)

    shade = .40+.11*tint+.10*group+.13*fibre+.12*strand+.17*cloud
    if skin:
        shade = .20+.19*tint+.08*group+.08*fibre+.11*cloud+.44*step(.30, .02, wall)
    lean = mix(LEAN, DEEP, np.clip(shade, 0, 1))
    sheath = .30*lines(wall, pitch, .00016)
    if skin:                                            # moist membrane shows as pale threads in some of the grooves
        sheath = .75*lines(wall, pitch, .00030)*step(.1, .7, noise(p, (.018, .0030, .0030), 30))
    lean = mix(lean, PALE, sheath*step(-.4, 1.4, noise(p, (.030, .005, .005), 9, 2)))
    # Marbling follows the walls of the large bundles and breaks up along them.
    width = .00034*np.exp(.45*noise(p, (.020, .004, .004), 10, 2))
    vein = lines(group_wall, pitch, width)*step(.35, 1.9, noise(p, (.034, .007, .007), 11, 3)+.25*side)
    # One curved seam of fat separates the eye from the smaller rib muscle.
    bend = p[..., 1]-.029-.007*np.sin(75*(p[..., 2]-.035))-.0016*noise(p, (.05, .012, .012), 12, 3)
    seam = 1-step(.0003, .0009, np.abs(bend)/(.35+1.2*step(.046, .010, depth)))
    vein = np.maximum(.75*vein, seam*step(.050, .038, depth))

    cap = .0072+.0011*noise(p, (.030, .017, .017), 13, 2)+.0032*step(.45, .95, side)-.0022*step(-.55, -.95, side)
    cap += .00026*noise(p @ TILT, .0055, 14)
    fat = step(-.00045, .00045, cap-depth)
    silver = np.exp(-((depth-cap-.0004)/.00035)**2)*np.clip(.45+.2*cloud, 0, 1)
    lobes, _ = bundles((p[..., [1, 0]]*(1, .55)+(0, .05) if skin else yz)+2*sway, .0040, 15)
    lobe = step(0, .4, lobes)
    fine = noise(p @ TILT, .0016, 28, 3)
    vessel = lines(np.abs(noise(p @ TILT, (.030, .012, .016), 20, 2)), pitch, .00028)
    vessel = vessel*step(.9, 1.8, noise(p @ TILT, .016, 21))
    thin = step(.2, 1.9, noise(p @ TILT, .022, 16, 4)-.8*side)
    grease = mix(FAT, BLUSH, np.clip(.10+.50*thin+.10*(1-lobe)+.05*fine, 0, 1))
    grease = mix(grease, srgb(196, 104, 92), .24*vessel*skin)
    torn = skin*step(.7, 1.9, noise(p, (.028, .0040, .0040), 17, 4)+.30*tint)*(1-fat)

    color = mix(mix(lean, SINEW, np.clip(.50*torn+.7*silver, 0, .8)), grease, np.maximum(fat, vein))
    wet = step(-.8, 1.2, noise(p @ TILT, .009, 18, 3))
    rough = mix(.29-.15*wet, .36-.15*wet, np.maximum(fat, vein))-.03*torn
    cord = 1.5e-4*np.sqrt(np.clip(wall, 0, 1)) if skin else 2.4e-5*step(0, .5, wall)
    muscle = cord+(.5e-5+.5e-5*skin)*fibre+1.3e-5*strand+8e-5*step(0, .35, group_wall)
    fatty = 2.2e-5*lobe+1.7e-4*noise(p @ TILT, .010, 19, 3, .35)+.8e-5*fine+6e-5
    return color, np.clip(rough, .12, .7), muscle*(1-.5*torn)*(1-fat)+fatty*fat+3e-5*vein*(1-fat)


def pork_maps(folder, mesh, cells, height):
    """Maps of the loin and the texture coordinates of its exterior and slicing faces."""
    rest = mesh.points.astype(float)
    ring = (cells[1]+1)*(cells[2]+1)
    row = np.arange(len(rest)) % ring
    traits = np.c_[rest, (1-row % (cells[2]+1)/cells[2])*height, row//(cells[2]+1)*2/cells[1]-1]
    atlas = Atlas(rest.min(0), rest.max(0), 7e-5, (*SURFACES[:4], 'cut'))
    corners = rest[mesh.exterior]
    names = atlas.surface_of(np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]))
    names[names == 'far'] = 'near'                      # the far end is never seen

    def draw(surface, first, second):
        a, b, *_ = atlas.charts[surface]
        faces = mesh.interface if surface == 'cut' else mesh.exterior[names == surface]
        if surface == 'top':
            faces = faces[rest[faces, 2].mean(1) > .05]
        elif surface == 'near':
            faces = faces[rest[faces, 0].mean(1) > 0]
        used = np.unique(faces)
        field = spread(rest[used][:, [a, b]], traits[used], first, second)
        return pork(field[..., :3], field[..., 3], field[..., 4], float(surface in ('front', 'back', 'top')), atlas.pitch)

    maps = atlas.paint(folder, 'pork', draw)
    return maps, atlas.uv(corners, names), atlas.uv(rest[mesh.interface], np.full(len(mesh.interface), 'cut'))


def board_maps(folder, size, top, thickness=.025):
    """An edge-glued beech board. Growth rings are solid, so the sides show long grain and the ends show rings."""
    half = np.asarray(size)/2
    atlas = Atlas((*-half, top-thickness), (*half, top), 1.1e-4)
    rng = np.random.default_rng(21)
    edges = np.r_[-1, np.cumsum(rng.uniform(.034, .050, 12))-half[1]-.012]
    tree = np.c_[rng.uniform(-.05, .05, 12), rng.uniform(.03, .11, 12)*rng.choice((-1, 1), 12),
                 rng.normal(0, .035, 12), rng.normal(0, .05, 12), rng.uniform(.0021, .0034, 12), rng.normal(0, 1, 12)]
    cuts = [(rng.normal(.05, .075), rng.normal(0, .085), rng.normal(np.pi/2, .16), rng.gamma(4, .016), rng.uniform(.25, 1))
            for _ in range(330)]

    def draw(surface, first, second):
        xyz = {'top': (first, second, np.full_like(first, top)), 'front': (first, np.full_like(first, -half[1]), second),
               'back': (first, np.full_like(first, half[1]), second), 'near': (np.full_like(first, half[0]), first, second),
               'far': (np.full_like(first, -half[0]), first, second)}[surface]
        p = np.stack(xyz, -1).astype(np.float32)
        x, y, z = np.moveaxis(p, -1, 0)
        plank = np.clip(np.searchsorted(edges, y)-1, 0, 11)
        oy, oz, ty, tz, ring, tone = np.moveaxis(tree[plank], -1, 0)
        wave = noise(p, (.16, .02, .02), 22, 3)
        r = np.hypot(y-edges[plank]-.02-oy+ty*x+.0011*wave, z-oz+tz*x+.0014*noise(p, (.2, .03, .03), 23, 2))/ring
        late = (r % 1)**2.2*(1-step(.86, 1, r % 1))
        fibre = noise(p, (.020, .00035, .00035), 24, 2)
        fleck = step(1.9, 2.9, noise(p, (.0026, .00033, .00033), 25))        # beech rays
        joint = np.exp(-((y-edges[plank])/.00022)**2)*(plank > 0)
        color = mix(srgb(205, 171, 133), srgb(166, 126, 90), np.clip(.55*late+.22+.17*tone+.07*fibre+.08*wave, 0, 1))
        color = mix(color, srgb(120, 78, 50), np.clip(.42*fleck+.75*joint, 0, 1))
        height = 1.2e-5*late+6e-6*fibre-2e-5*fleck-1.2e-4*joint
        rough = .50+.05*fibre+.06*late
        edge = np.minimum(half[0]-abs(x), half[1]-abs(y))
        grime = np.clip(.16*step(.4, 1.6, noise(p @ TILT, .04, 26, 5))+.34*np.exp(-np.maximum(edge, 0)/.007)
                        + (surface != 'top')*.12, 0, .6)
        if surface == 'top':
            mark = np.zeros(x.shape, np.float32)
            for cx, cy, angle, length, deep in cuts:
                s = np.arange(-length/2, length/2, 4e-5)
                column = ((cx+s*np.cos(angle)+s*s*.25-atlas.low[0])/atlas.pitch).astype(int)
                line = x.shape[0]-1-((cy+s*np.sin(angle)-atlas.low[1])/atlas.pitch).astype(int)
                keep = (column >= 0) & (column < x.shape[1]) & (line >= 0) & (line < x.shape[0])
                mark[line[keep], column[keep]] = deep*np.sqrt(np.clip(1-(2*s[keep]/length)**2, 0, 1))
            mark = gaussian_filter(mark, .7)*1.6
            color = mix(color, srgb(226, 200, 166), .6*np.clip(mark, 0, 1))
            height = height-1.4e-4*mark
            # Damp wood, faintly stained by juice, around the place where meat is worked.
            damp = step(1.25, .55, np.hypot((x-.01)/.150, y/.100)+.10*noise(p @ TILT, .04, 27, 4))
            color, rough = color*(1-damp[..., None]*(.15, .25, .27)), rough-.19*damp
        return color*(1-grime)[..., None], np.clip(rough, .2, .8), height

    return atlas.paint(folder, 'board', draw), atlas


def streaks(shape, sigma, rng):
    """Tileable noise smeared by ``sigma`` pixels (rows, columns), with unit deviation."""
    spectrum = rfft2(rng.standard_normal(shape).astype(np.float32), workers=-1)
    y, x = fftfreq(shape[0])[:, None]*sigma[0], rfftfreq(shape[1])*sigma[1]
    x = irfft2(spectrum*np.exp(-2*np.pi**2*(x*x+y*y)).astype(np.float32), shape, workers=-1)
    return x/x.std()


def blade_maps(folder, length, height, bevel):
    """A satin blade ground along its length, a finer bevel, and a thin film left by wiping it."""
    rng = np.random.default_rng(31)
    shape = 1024, 4096
    up = (1-(np.arange(shape[0])+.5)/shape[0])[:, None]*height
    ground = .55*streaks(shape, (.6, 260), rng)+.45*streaks(shape, (1.6, 700), rng)
    hair = step(2.6, 3.6, streaks(shape, (.5, 60), rng))
    film = step(-.2, 1.7, .7*streaks(shape, (46, 210), rng)+.5*streaks(shape, (9, 120), rng))*step(.050, .012, up)
    grind = .6*streaks(shape, (7, 420), rng)+.5*streaks(shape, (18, 900), rng)
    honed = step(bevel+.0002, bevel-.0002, up)
    rough = mix(.160+.018*ground+.05*film+.05*hair, np.float32(.21), honed)
    tone = mix(.46+.016*ground-.03*film, .22+.05*grind, honed)
    color = tone[..., None]*np.array([1., .985, .96])
    plain = np.maximum(honed, step(height-.0008, height-.0004, up))
    relief = (7e-8*ground-3e-7*hair)*(1-plain)              # relief there would comb the mirrored edges
    return save(folder, 'blade', color=np.clip(color, 0, 1), rough=np.clip(rough, .08, .6),
                normal=normal_map(relief, height/shape[0]))


def steel_maps(folder):
    """A brushed prep table: one direction of grain, scratches from pans and dried water. Tile .6 m."""
    rng = np.random.default_rng(41)
    shape = 4096, 4096
    brush = .6*streaks(shape, (190, .7), rng)+.4*streaks(shape, (50, .6), rng)
    cloud = .6*streaks(shape, (240, 240), rng)+.4*streaks(shape, (60, 60), rng)
    scratch = np.zeros(shape, np.float32)
    for _ in range(520):
        s = np.arange(0, rng.gamma(2, 160))
        angle, turn = rng.uniform(0, 2*np.pi), rng.normal(0, .0006)
        at = rng.uniform(0, 4096, 2)[:, None]+np.array([np.sin(angle+turn*s), np.cos(angle+turn*s)])*s
        scratch[tuple(at.astype(int) % 4096)] = rng.uniform(.2, 1)
    scratch = gaussian_filter(scratch, .6, mode='wrap')*1.7
    ring = np.abs(streaks(shape, (34, 34), rng))
    dried = step(.06, .01, ring)*step(.8, 1.7, streaks(shape, (160, 160), rng))
    rough = .27+.020*brush+.016*cloud+.06*dried+.08*scratch
    color = (.52+.012*brush-.007*cloud+.03*scratch+.02*dried)[..., None]*np.array([1., .99, .97])
    return save(folder, 'steel', color=np.clip(color, 0, 1), rough=np.clip(rough, .12, .7),
                normal=normal_map(4e-7*brush-4e-6*scratch, .6/4096, wrap=True))


def shell_maps(folder):
    """Painted robot covers: faint orange peel, handling marks and hairlines. Tile .3 m."""
    rng = np.random.default_rng(51)
    shape = 1024, 1024
    cloud = .6*streaks(shape, (70, 70), rng)+.4*streaks(shape, (18, 18), rng)
    hair = step(3.0, 4.0, streaks(shape, (.6, 24), rng))+step(3.0, 4.0, streaks(shape, (30, .6), rng))
    tone = .56-.014*cloud-.05*hair
    return save(folder, 'shell', color=tone[..., None]*np.array([1., .992, .965]),
                rough=np.clip(.36+.045*cloud+.12*hair, .15, .7),
                normal=normal_map(2.2e-6*streaks(shape, (3, 3), rng), .3/1024, wrap=True))


def handle_maps(folder):
    """Oiled dark walnut with the grain along v. Tile: one turn by the handle length."""
    rng = np.random.default_rng(61)
    shape = 2048, 1024
    grain = .6*streaks(shape, (190, 5), rng)+.4*streaks(shape, (60, 1.2), rng)
    pore = step(1.9, 2.8, streaks(shape, (14, .8), rng))
    worn = step(-.5, 1.5, streaks(shape, (70, 90), rng))
    color = mix(srgb(86, 56, 40), srgb(46, 29, 22), np.clip(.5+.25*grain, 0, 1))*(1-.5*pore)[..., None]
    return save(folder, 'handle', color=color, rough=.42-.10*worn+.12*pore,
                normal=normal_map(1.2e-5*grain-4e-5*pore, .069/1024, wrap=True))


def cloth_maps(folder):
    """A plain linen weave with one woven stripe. Tile .20 m."""
    rng = np.random.default_rng(71)
    n = 2048
    t = np.arange(n)/n*2*np.pi*120
    warp, weft = np.sin(t)[None], np.sin(t)[:, None]
    slub = .5*streaks((n, n), (1.2, 60), rng)+.5*streaks((n, n), (60, 1.2), rng)
    weave = np.where((warp > 0) ^ (weft > 0), np.abs(warp), np.abs(weft))+.2*slub
    color = np.broadcast_to(srgb(214, 206, 190), (n, n, 3))*(.80+.16*weave+.03*slub)[..., None]
    u = (np.arange(n)+.5)/n
    band = np.maximum(step(.018, .015, abs(u-.30)), step(.006, .004, abs(u-.345)))[None]
    color = mix(color, color*srgb(96, 124, 160)*1.6, np.broadcast_to(.85*band, (n, n)))
    return save(folder, 'cloth', color=np.clip(color, 0, 1), normal=normal_map(6e-5*weave, .20/n, wrap=True))
