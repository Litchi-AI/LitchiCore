"""Deterministic procedural maps for the noodle shop. Every map is drawn here; there are no photo textures."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from litchisim.render.finish import encoded, normal_map, save_map
from litchisim.render.ovrtx.solids import smoothstep

BENCH_X, BENCH_Y = (-.98, .98), (-.62, .62)
BENCH_SHAPE = 2592, 4096
PIXEL = (BENCH_X[1]-BENCH_X[0])/BENCH_SHAPE[1]
PILE = .60, -.31, .100, .070        # centre and radii of the flour pile on the bench


def save(folder, name, **maps):
    """Write the maps of one finish and return their paths. Colours come in linear light."""
    return {kind: save_map(folder/f'{name}_{kind}.png', encoded(x) if kind == 'color' else x) for kind, x in maps.items()}


def bench_grid():
    """Coordinates of every bench pixel."""
    y, x = np.mgrid[0:BENCH_SHAPE[0], 0:BENCH_SHAPE[1]].astype(np.float32)
    return BENCH_X[0]+(x+.5)*PIXEL, BENCH_Y[0]+(y+.5)*PIXEL


def streaks(shape, sigma, rng):
    """Tileable noise smeared by ``sigma`` pixels (rows, columns), with unit deviation."""
    x = gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma, mode='wrap')
    return x/x.std()


def fbm(shape, cells, rng, octaves=5, gain=.5, wrap=False):
    """Smooth value noise in [0, 1]; ``cells`` is the coarsest grid (rows, columns)."""
    total, scale, weight = np.zeros(shape, np.float32), 0., 1.
    for octave in range(octaves):
        rows, cols = (max(1, round(c*2**octave)) for c in cells)
        if min(shape[0]/rows, shape[1]/cols) < 1.5:
            break
        grid = rng.random((rows, cols), dtype=np.float32)
        padded = np.pad(grid, 3, mode='wrap' if wrap else 'reflect' if min(rows, cols) > 3 else 'edge')
        y = (np.arange(shape[0])+.5)/shape[0]*rows+2.5
        x = (np.arange(shape[1])+.5)/shape[1]*cols+2.5
        total += weight*resample_rows(spline(padded, np.arange(rows+6), x), y)
        scale += weight
        weight *= gain
    total /= scale
    low, high = np.percentile(total, (1, 99))
    return np.clip((total-low)/(high-low), 0, 1)


def spline(values, y, x):
    return map_coordinates(values, np.meshgrid(y, x, indexing='ij'), order=3, mode='nearest')


def resample_rows(values, y):
    """Interpolate between rows. Large maps use Catmull-Rom, which is much cheaper than a 2-D spline."""
    if len(y)*values.shape[1] < 2e6:
        return spline(values, y, np.arange(values.shape[1]))
    i = np.clip(np.floor(y).astype(int), 1, len(values)-3)
    t = (y-i)[:, None].astype(np.float32)
    a, b, c, d = values[i-1], values[i], values[i+1], values[i+2]
    return .5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t*t*t)


def step(a, b, x):
    return smoothstep((x-a)/(b-a))


def mix(a, b, w):
    return a*(1-w)+b*w


def thrown_flour(rng):
    """Flour depth (m) after a few thrown handfuls, each a fan of grains that thins away from the hand."""
    h, w = BENCH_SHAPE
    depth = np.zeros((h, w), np.float32)

    def splat(x, y, grams):
        i, j = ((y-BENCH_Y[0])/PIXEL).astype(int), ((x-BENCH_X[0])/PIXEL).astype(int)
        keep = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        np.add.at(depth, (i[keep], j[keep]), grams[keep].astype(np.float32))

    for px, py, heading, spread, reach, count in (
            (-.56, -.36, 14, 22, .50, 520000), (.50, -.34, 160, 26, .46, 520000),
            (.06, -.54, 84, 34, .34, 480000), (-.34, .10, -30, 30, .38, 300000),
            (.60, -.02, 196, 26, .40, 300000), (-.16, .02, 48, 44, .34, 330000), (.20, .06, 128, 40, .30, 260000)):
        streams = rng.normal(0, np.deg2rad(spread)*.6, 46)
        a = np.deg2rad(heading)+streams[rng.integers(46, size=count)]+rng.normal(0, .08, count)
        r = reach*rng.beta(1.4, 2.3, count)*1.6
        splat(px+r*np.cos(a)+rng.normal(0, .016, count), py+r*np.sin(a)+rng.normal(0, .016, count), rng.gamma(.6, 1., count))
    n = 9000  # clumps the size of rice grains
    splat(rng.normal(0, .46, n), rng.normal(-.18, .22, n), rng.gamma(1.1, 18., n))
    return 1.2e-5*(.5*depth+.5*gaussian_filter(depth, 1.1))


def hand_marks(depth, xx, yy, noise, fine, rng):
    """Work the flour in place: broad wipes of the palm, then four fingers drawn through it."""
    streak = fbm((900, 640), (300, 4), rng, octaves=2, gain=.6)
    flat = depth.ravel()

    def arc(cx, cy, radius, a0, a1, width):
        """Pixels of a circular stroke, their place along it (0..1) and their distance from its centre line."""
        r, a = np.hypot(xx-cx, yy-cy), np.rad2deg(np.arctan2(yy-cy, xx-cx))
        box = np.flatnonzero((a > a0) & (a < a1) & (abs(r-radius) < width))
        return box, (a.ravel()[box]-a0)/(a1-a0), r.ravel()[box]-radius+.010*(noise.ravel()[box]-.5)

    # Wipes thin the flour in fine streaks and shove part of it to the far edge.
    for cx, cy, radius, a0, a1, width, keep in (
            (-.20, -1.06, .74, 58, 112, .085, .16), (.46, -.96, .66, 84, 142, .075, .20), (-.58, .34, .60, -78, -34, .080, .22)):
        box, u, d = arc(cx, cy, radius, a0, a1, width*1.5)
        lines = map_coordinates(streak, ((d/width+1.5)*290, u*620), order=1, mode='nearest')
        along = step(0, .22, u+.25*(lines-.5))*(1-step(.70, 1, u+.35*(lines-.5)))
        band = step(-1.1, -.75, d/width+.2*(lines-.5))*(1-step(.80, 1.1, d/width+.2*(lines-.5)))
        before = flat[box].copy()
        flat[box] *= 1-along*band*(1-keep)*(.35+.65*step(.2, .7, lines))
        flat[box] += along*np.exp(-((d/width-1.10)/.14)**2)*gaussian_filter(depth, 14).ravel()[box]*1.1*fine.ravel()[box]
        flat[box] = np.maximum(flat[box], .04*before)
    soft = gaussian_filter(depth, 5).ravel()
    for cx, cy, radius, a0, a1 in ((-.02, -.86, .56, 70, 112), (-.60, -.80, .52, 32, 74), (.44, -.02, .30, 196, 262),
                                   (.10, .46, .62, -118, -84), (.70, -.74, .44, 118, 166)):
        for finger in range(4):
            jitter = rng.uniform(-1, 1, 3)
            offset = (finger-1.5)*.0195+.002*jitter[0]
            box, u, d = arc(cx, cy, radius+offset, a0+(a1-a0)*(.10+.07*jitter[1]), a1-(a1-a0)*(.12+.10*jitter[2]), .014)
            press = step(0, .16, u)*(1-step(.62, 1, u))*(.65+.35*noise.ravel()[box])
            track = np.exp(-(d/.0068)**4)
            bank = np.exp(-((abs(d)-.0092)/.0020)**2)*(.3+1.1*fine.ravel()[box])
            flat[box] = flat[box]*(1-.90*press*track)+soft[box]*press*bank*.75


def bench_flour(rng, xx, yy):
    """Flour depth (m) on the bench and the noise that shaped it."""
    depth = thrown_flour(rng)
    noise = fbm(BENCH_SHAPE, (7, 11), rng, octaves=7, gain=.60)
    fine = fbm(BENCH_SHAPE, (150, 240), rng, octaves=4, gain=.7)
    grain = np.exp(.75*gaussian_filter(rng.standard_normal(BENCH_SHAPE).astype(np.float32), .7)/.40)
    # A film spread by the palms where dough is rolled, worn through to the wood in patches.
    film = np.exp(-((xx+.02)/.62)**4-((yy+.12)/.36)**4)
    depth += film*step(.42, .80, .80*noise+.20*fine)*1.5e-4*(.5+.5*grain)
    # A loose skirt around the pile that the cook takes flour from.
    skirt = np.hypot((xx-PILE[0])/PILE[2], (yy-PILE[1])/PILE[3])+.9*(noise-.5)
    depth += 4e-4*np.clip(1.55-skirt, 0, 1)**2*(.4+.6*grain)
    hand_marks(depth, xx, yy, noise, fine, rng)
    return np.maximum(depth, 0), noise


def planks(rng, xx, yy):
    """Edge-glued boards: growth rings cut by the board face, fibres, pores and knife marks.

    Returns linear colour, height (m) and a pore mask that holds on to flour.
    """
    h, w = xx.shape
    light, dark = np.array([.23, .135, .070], np.float32), np.array([.110, .057, .028], np.float32)
    tone, shade, seam = (np.zeros((h, w), np.float32) for _ in range(3))
    wave = fbm((h, w), (3, 5), rng, octaves=4, gain=.45)-.5
    edges = [0]
    while edges[-1] < h:
        edges.append(edges[-1]+int(rng.uniform(.082, .122)/PIXEL))
    for top, bottom in zip(edges[:-1], edges[1:]):
        rows = slice(top, min(bottom, h))
        x, y = xx[rows], yy[rows]
        y = y-y.mean()
        tree_y = y-rng.uniform(-.05, .05)-rng.normal(0, .018)*x+.012*wave[rows]
        tree_z = rng.uniform(.012, .09)+rng.normal(0, .030)*x+.016*np.roll(wave, 700, 1)[rows]
        rings = np.hypot(tree_y, tree_z)/rng.uniform(.0026, .0044)
        phase = rings-np.floor(rings)
        tone[rows] = phase**1.7*(1-step(.80, 1, phase))*rng.uniform(.5, .95)
        shade[rows] = rng.normal(0, .26)
        seam[rows] = np.exp(-((np.arange(x.shape[0])[:, None]-.5)/1.0)**2)
    fibre = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), (.55, 38))
    fibre /= fibre.std()
    pores = np.zeros((h, w), np.float32)
    n = 90000
    i, j = rng.integers(0, h, n), rng.integers(0, w-24, n)
    for k in range(20):
        keep = rng.gamma(3., 3., n) > k
        pores[i[keep], j[keep]+k] = 1
    pores = gaussian_filter(pores, (.45, 1.0))*(.4+.6*tone)
    cuts = np.zeros((h, w), np.float32)
    for _ in range(420):
        x, y, a = rng.normal(.50*w, .22*w), rng.normal(.36*h, .20*h), rng.normal(np.pi/2, .55)
        s = np.arange(0, rng.gamma(3., 55.), .5)
        u, v = x+s*np.cos(a), y+s*np.sin(a)+rng.normal(0, 3e-4)*s*s
        keep = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        cuts[v[keep].astype(int), u[keep].astype(int)] = rng.uniform(.3, 1)
    cuts = gaussian_filter(cuts, .55)*1.5
    stain = fbm((h, w), (4, 7), rng, octaves=5)
    blotch = fbm((h, w), (9, 14), rng, octaves=6, gain=.6)
    marks = stains(rng, xx, yy, blotch)
    scrub = step(.35, .8, fbm((h, w), (3, 5), rng, octaves=5))
    grey = np.clip(.62*tone+.16+.5*shade+.05*fibre+.22*(stain-.5), 0, 1)[..., None]
    color = mix(light, dark, grey)*(1-.55*np.clip(pores, 0, 1)-.75*seam)[..., None]
    color = mix(color, color.mean(2, keepdims=True)*np.array([1.16, .98, .80], np.float32), .25)
    color = color*(1-.16*step(.55, .95, stain))[..., None]+.06*cuts[..., None]
    color = mix(color*(1-.62*marks)[..., None], np.array([.32, .255, .185]), (.20*scrub*(1-marks))[..., None])
    height = 2.2e-5*tone+4e-6*fibre-5e-5*np.clip(pores, 0, 1)-2e-4*seam-6e-5*cuts
    return np.clip(color, 0, 1), height, np.clip(pores+cuts+.7*seam, 0, 1), stain


def stains(rng, xx, yy, blotch):
    """Rings left by wet pots and oil drips soaked into the grain."""
    marks = .34*step(.55, 1.0, gaussian_filter(blotch, 5))
    for cx, cy, r in ((-.10, .16, .105), (.27, .05, .075), (-.45, -.08, .090), (.10, -.36, .062), (.66, .20, .12),
                      (-.74, .24, .10)):
        d = np.hypot(xx-cx, yy-cy)-r+.004*(blotch-.5)
        marks = np.maximum(marks, np.exp(-(d/.0032)**2)*step(.30, .62, np.roll(blotch, 900, 1)))
        marks = np.maximum(marks, .22*step(0, .004, -d))
    for _ in range(60):
        cx, cy, r = rng.uniform(-.9, .9), rng.uniform(-.6, .5), rng.gamma(2., .0022)
        i, j = int((cy-yy[0, 0])/PIXEL), int((cx-xx[0, 0])/PIXEL)
        k = int(r*2.2/PIXEL)+2
        box = slice(max(0, i-k), i+k), slice(max(0, j-k), j+k)
        marks[box] = np.maximum(marks[box], .8*step(1.25, .75, np.hypot((xx[box]-cx)/1.5, yy[box]-cy)/r))
    return marks


def table_maps(folder):
    """A scrubbed wooden dough board under flour, and the flour depth (m) for raised heaps."""
    rng = np.random.default_rng(11)
    xx, yy = bench_grid()
    depth, noise = bench_flour(rng, xx, yy)
    wood, height, hollow, stain = planks(rng, xx, yy)
    # Wiped areas keep flour in the pores, cuts and seams.
    near = step(1e-6, 2.5e-5, gaussian_filter(depth, 12))
    cover = 1-np.exp(-(depth+near*hollow*3.5e-5)/3.0e-5)
    flour = np.array([.86, .835, .78])*(.93+.07*noise[..., None])
    relief = gaussian_filter(depth, .7)*1.1+height*(1-cover)
    return save(folder, 'table', color=mix(wood, flour, cover[..., None]), normal=normal_map(relief, PIXEL),
                rough=mix(.50+.16*stain-.10*hollow, .95, np.sqrt(cover))), depth


def steel_maps(folder):
    """Kitchen steel: fine grain along u, wiped smears and fingerprint-sized blotches. One tile is 0.8 m."""
    rng = np.random.default_rng(3)
    shape = 2048, 2048
    brush = streaks(shape, (.5, 60), rng)
    smear = fbm(shape, (4, 4), rng, wrap=True)
    wipe = step(.48, .54, gaussian_filter(rng.random(shape).astype(np.float32), (9, 70), mode='wrap'))
    return save(folder, 'steel', color=np.array([.58, .585, .58])*(1+.03*brush[..., None])*(1-.12*smear[..., None]),
                rough=.24+.03*brush+.12*step(.4, .9, smear)+.07*wipe, normal=normal_map(brush*2.2e-7, .8/2048))


def plate_maps(folder):
    """Satin grip plates with a thin line of flour caught along the rim. One tile is one plate, centred on it."""
    rng = np.random.default_rng(15)
    shape = 1024, 1024
    brush = streaks(shape, (.5, 60), rng)
    cloud, fine = fbm(shape, (7, 7), rng, octaves=6, gain=.62, wrap=True), fbm(shape, (120, 120), rng, octaves=2, wrap=True)
    rim = abs((np.arange(1024)+.5)/1024-.5)                     # distance from the border, which lies half a tile away
    rim = np.minimum(rim[:, None], rim[None])
    dust = np.clip(np.exp(-rim/.030)*step(.35, 1., cloud)*(.2+.8*fine), 0, .4)
    color = mix(np.array([.50, .505, .50])*(1+.025*brush)[..., None], np.array([.84, .81, .74]), dust[..., None])
    return save(folder, 'plate', color=color, rough=.34+.04*cloud+.25*dust)


def dough_maps(folder):
    """Dough skin in material coordinates: u runs along the whole strand, v around it."""
    rng = np.random.default_rng(21)
    shape = 256, 8192
    # Patches of dry flour and bare moist stretches, round on the short log and drawn out into streaks by the
    # pulls, over fine grooves along the strand.
    broad = fbm(shape, (2, 30), rng, octaves=3, wrap=True)
    patch = fbm(shape, (8, 36), rng, octaves=4, wrap=True)
    groove = fbm(shape, (40, 24), rng, octaves=2, wrap=True)
    grain = streaks(shape, (.8, 5), rng)
    dust = np.clip(step(.25, .85, .55*patch+.30*broad+.15*groove)+.05*grain, 0, 1)
    moist, dry = np.array([.865, .700, .455]), np.array([.925, .850, .715])
    height = .25*patch+.20*dust+.08*grain+.30*groove
    return save(folder, 'dough', color=mix(moist, dry, (.25+.75*dust)[..., None])*(1+.012*grain[..., None]),
                rough=.46+.36*dust, normal=normal_map(gaussian_filter(height, (1.2, 2)), 60.))


def loaf_maps(folder):
    """Rested dough on the bench: oiled in places, floured in others. One tile is 0.25 m."""
    rng = np.random.default_rng(31)
    shape = 1024, 1024
    broad, fine = fbm(shape, (3, 3), rng, wrap=True), fbm(shape, (24, 24), rng, wrap=True)
    dust = step(.45, .85, .6*broad+.4*fine)
    return save(folder, 'loaf', color=mix(np.array([.86, .715, .495]), np.array([.92, .865, .765]), dust[..., None]),
                rough=.30+.5*dust, normal=normal_map((broad+.25*fine)*1.2e-3, .25/1024))


def stick_maps(folder):
    """Turned wood, with flour left in its grain, and split bamboo. Grain runs along v; one tile is 0.4 m."""
    rng = np.random.default_rng(35)
    shape = 1024, 1024
    grain = np.clip(.5+.16*streaks(shape, (45, .8), rng)+.24*streaks(shape, (220, 9), rng), 0, 1)
    worn, dust = fbm(shape, (4, 4), rng, wrap=True), fbm(shape, (9, 9), rng, wrap=True)
    white = .55*step(.55, .95, dust)*(.5+.5*grain)
    shared = save(folder, 'stick', rough=.38+.18*worn+.3*white, normal=normal_map(grain*9e-5, .4/1024))
    wood, bamboo = (mix(np.array(dark), np.array(light), grain[..., None])*(1-.22*worn[..., None])
                    for dark, light in (((.27, .145, .065), (.50, .335, .19)), ((.34, .215, .095), (.56, .42, .235))))
    wood = mix(wood, np.array([.84, .81, .74]), white[..., None])
    return dict(wood=shared | save(folder, 'wood', color=wood), bamboo=shared | save(folder, 'bamboo', color=bamboo))


def steamer_maps(folder):
    """One bamboo steamer tier, 66 mm by 200 mm: bent bands, dark joints and rattan stitches. v runs up."""
    rng = np.random.default_rng(37)
    h, w = shape = 330, 1000
    v, u = np.mgrid[0:h, 0:w]/np.array([h, w])[:, None, None]
    grain = streaks(shape, (.9, 40), rng)
    tone, seam = np.zeros(shape), np.zeros(shape)
    for low, high in ((0, .24), (.24, .40), (.40, .72), (.72, 1.)):
        tone[(v >= low) & (v < high)] = rng.uniform(.25, .75)
        seam = np.maximum(seam, np.exp(-((v-low)/.012)**2))
    stitch = sum(abs(u-at) < .011 for at in (.13, .17, .61, .65))*(v > .18)*(v < .80)*(np.sin(v*115) > -.2)
    worn = fbm(shape, (2, 5), rng, wrap=True)
    shade = np.clip(tone+.22*grain-.35*worn+.15, 0, 1)[..., None]
    color = mix(np.array([.215, .125, .052]), np.array([.50, .35, .18]), shade)*(1-.8*seam)[..., None]
    color = mix(color, np.array([.46, .30, .13]), .8*stitch[..., None])
    height = -8e-4*seam+9e-4*gaussian_filter(stitch.astype(float), 1.5)+1.9e-6*grain
    return save(folder, 'steamer', color=color[::-1], normal=normal_map(height[::-1], 2e-4))


def flour_maps(folder):
    """Loose flour: grains, crumbs and small clumps. One tile is 0.12 m."""
    rng = np.random.default_rng(39)
    shape = 1024, 1024
    crumb = fbm(shape, (26, 26), rng, octaves=5, gain=.75, wrap=True)
    height = 9e-4*crumb**2+6e-5*streaks(shape, 1.1, rng)
    return save(folder, 'flour', color=np.array([.86, .835, .78])*(.80+.24*step(.1, .7, crumb))[..., None],
                normal=normal_map(height, .12/1024))


def bowl_maps(folder):
    """Blue line-work of an ordinary noodle bowl: rim bands, a key fret and a loose scroll. u wraps once."""
    rng = np.random.default_rng(41)
    h, w = shape = 512, 4096
    v, u = np.mgrid[0:h, 0:w]/np.array([h, w])[:, None, None]

    def line(distance, half):
        return 1-step(half*.7, half*1.3, abs(distance))

    bands = [line(v-at, half) for at, half in ((.93, .012), (.885, .005), (.70, .005), (.20, .010), (.15, .004))]
    cell, t = np.modf(u*48)[0], (v-.725)/.135
    fret = ((abs(t-.1) < .07) & (cell < .86)) | ((abs(cell-.06) < .05) & (t > .1) & (t < .95)) | \
        ((abs(t-.9) < .07) & (cell > .03) & (cell < .70)) | ((abs(cell-.66) < .05) & (t > .35) & (t < .95)) | \
        ((abs(t-.38) < .07) & (cell > .28) & (cell < .70))
    wave = 1-step(.010, .017, abs(v-.44-.11*np.sin(u*2*np.pi*12)))
    turn = u*12
    x, y = (turn-np.floor(turn)-np.where(turn % 1 < .5, .25, .75))/12*9.5, v-.44
    r = np.hypot(x, y)
    flower = np.maximum(1-step(.006, .012, abs(r-.055-.012*np.cos(3*np.arctan2(y, x)))), 1-step(.016, .022, r))
    ink = np.max([*bands, fret & (t > 0) & (t < 1), wave, flower], axis=0)
    ink = gaussian_filter(ink.astype(np.float32), (.8, 1.4))*(.78+.22*fbm(shape, (8, 60), rng))
    color = mix(np.array([.86, .865, .84]), np.array([.035, .085, .30]), ink[..., None])
    return save(folder, 'bowl', color=color[::-1])


def wall_maps(folder):
    """Grease film and drips on the glazed tiles. One tile of the map is 1.2 m."""
    rng = np.random.default_rng(51)
    shape = 1024, 1024
    film, spots = fbm(shape, (3, 3), rng, wrap=True), fbm(shape, (40, 40), rng, octaves=3, wrap=True)
    drip = step(.52, .58, gaussian_filter(rng.random(shape).astype(np.float32), (60, 1.6), mode='wrap'))
    return save(folder, 'tile', rough=.13+.22*step(.35, .9, film)+.10*drip+.10*step(.7, 1, spots),
                normal=normal_map(film*4e-4, 1.2/1024))


def shell_maps(folder):
    """Painted robot covers: orange peel, handling smudges and a little flour dust. One tile is 0.3 m."""
    rng = np.random.default_rng(61)
    shape = 1024, 1024
    peel = streaks(shape, 2.2, rng)
    smudge, dust = fbm(shape, (5, 5), rng, wrap=True), fbm(shape, (7, 7), rng, wrap=True)
    return save(folder, 'shell', rough=.30+.16*step(.45, .9, smudge)+.12*step(.6, 1, dust),
                normal=normal_map(peel*1.1e-6, .3/1024))
