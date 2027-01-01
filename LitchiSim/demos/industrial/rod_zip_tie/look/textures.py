"""Deterministic procedural maps for the assembly bench. Every map is drawn here; there are no photo textures."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

from litchisim.render.finish import encoded, normal_map, save_map
from litchisim.render.ovrtx.solids import smoothstep

LEAD_COLORS = (.022, .030, .046), (.330, .052, .018), (.014, .110, .215), (.135, .165, .180), (.020, .022, .024)
JACKET = .0377, .24                 # metres covered by a jacket map, around and along a lead

def save(folder, name, **maps):
    """Write the maps of one finish and return their paths. Colours come in linear light."""
    return {kind: save_map(folder/f'{name}_{kind}.png', encoded(x) if kind == 'color' else x) for kind, x in maps.items()}


def step(a, b, x):
    return smoothstep((x-a)/(b-a))


def mix(a, b, w):
    return a*(1-w)+b*w


def streaks(shape, sigma, rng):
    """Tileable noise smeared by ``sigma`` pixels (rows, columns), with unit deviation."""
    x = gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma, mode='wrap')
    return x/x.std()


def fbm(shape, cells, rng, octaves=5, gain=.5):
    """Tileable value noise in [0, 1]; ``cells`` is the coarsest grid (rows, columns)."""
    total, weight = np.zeros(shape, np.float32), 1.
    for octave in range(octaves):
        rows, cols = (c*2**octave for c in cells)
        if min(shape[0]/rows, shape[1]/cols) < 1.5:
            break
        grid = np.pad(rng.random((rows, cols), dtype=np.float32), 3, mode='wrap')
        y = (np.arange(shape[0])+.5)/shape[0]*rows+2.5
        x = (np.arange(shape[1])+.5)/shape[1]*cols+2.5
        total += weight*map_coordinates(grid, np.meshgrid(y, x, indexing='ij'), order=2, mode='nearest')
        weight *= gain
    low, high = np.percentile(total, (1, 99))
    return np.clip((total-low)/(high-low), 0, 1)


def scratches(shape, count, length, rng, spread=np.pi):
    """Fine straight scratches as a 0..1 mask; ``length`` is the longest one in pixels."""
    mask = np.zeros(shape, np.float32)
    for _ in range(count):
        n = int(rng.uniform(.15, 1)*length)
        angle, y, x = rng.uniform(-spread/2, spread/2), rng.uniform(0, shape[0]), rng.uniform(0, shape[1])
        t = np.arange(n)
        bow = rng.normal(0, .02)*t*(1-t/n)
        rows = np.round(y+t*np.sin(angle)+bow*np.cos(angle)).astype(int) % shape[0]
        cols = np.round(x+t*np.cos(angle)-bow*np.sin(angle)).astype(int) % shape[1]
        mask[rows, cols] = np.maximum(mask[rows, cols], rng.uniform(.25, 1)*np.sin(np.pi*(t+.5)/n)**.4)
    return mask


def deck_maps(folder):
    """Anodised table extrusions: drawing lines along u, wiped oil, scuffs and scratches. One tile is 0.6 m."""
    rng = np.random.default_rng(3)
    shape = 2048, 2048
    drawn = streaks(shape, (.6, 180), rng)
    smear, cloud = fbm(shape, (3, 2), rng), fbm(shape, (9, 7), rng)
    wipe = step(.6, 2.2, streaks(shape, (14, 90), rng))
    cut = scratches(shape, 900, 150, rng, 2.6)
    scuff = np.clip(3*gaussian_filter(scratches(shape, 300, 160, rng), 1.6), 0, 1)
    slat = fbm(shape, (24, 3), rng, 4)                          # each slat is handled and wiped along its length
    grime = step(.40, .86, .25*smear+.15*cloud+.60*slat)
    color = np.array([.165, .173, .180])*(1+.05*drawn-.26*grime+.35*scuff+.55*cut)[..., None]
    return save(folder, 'deck', color=color, rough=.34+.03*drawn+.20*grime-.09*wipe+.08*scuff,
                normal=normal_map(drawn*2.4e-7-cut*2.6e-6, .6/2048, wrap=True))


def machined_maps(folder):
    """Milled and bead-blasted metal with handling marks, for tinted parts. One tile is 0.12 m."""
    rng = np.random.default_rng(5)
    shape = 1024, 1024
    grain, cloud = streaks(shape, 1.1, rng), fbm(shape, (4, 4), rng)
    cut = scratches(shape, 110, 240, rng)
    return save(folder, 'machined', rough=.36+.03*grain+.16*step(.4, .9, cloud)-.10*cut,
                normal=normal_map(grain*1.1e-6-cut*2.2e-6, .12/1024, wrap=True))


def shell_maps(folder):
    """Moulded robot covers: fine orange peel, handling smudges and hairline scratches. One tile is 0.3 m."""
    rng = np.random.default_rng(7)
    shape = 2048, 2048
    peel, smudge = streaks(shape, 3.2, rng), fbm(shape, (5, 5), rng)
    cut, dust = scratches(shape, 90, 300, rng), fbm(shape, (11, 11), rng)
    dirt = step(.46, .92, .6*smudge+.4*dust)
    color = np.array([.52, .53, .525])*(1-.24*dirt-.16*cut)[..., None]
    return save(folder, 'shell', color=color, rough=.31+.17*step(.40, .9, smudge)+.12*cut,
                normal=normal_map(peel*1.0e-6-cut*1.5e-6, .3/2048, wrap=True))


def pad_maps(folder):
    """Silicone fingertip skin: a moulded micro-texture, polished where it grips. One tile is 0.03 m."""
    rng = np.random.default_rng(9)
    shape = 1024, 1024
    y, x = np.mgrid[0:1024, 0:1024]/1024*2*np.pi*30
    dot = np.clip(np.sin(x)*np.sin(y), 0, 1)
    grain, worn = streaks(shape, 1.5, rng), fbm(shape, (3, 3), rng)
    return save(folder, 'pad', rough=.50+.14*worn+.02*grain,
                normal=normal_map(dot*1.5e-5*(1-.5*worn)+grain*7e-7, .03/1024, wrap=True))


def nylon_maps(folder):
    """Moulded nylon: faint flow lines along u and soft sink marks. One tile is 0.03 m."""
    rng = np.random.default_rng(11)
    shape = 1024, 1024
    flow, cloud, grain = streaks(shape, (2.2, 70), rng), fbm(shape, (4, 3), rng), streaks(shape, 1.3, rng)
    cut = scratches(shape, 40, 200, rng, .9)
    return save(folder, 'nylon', rough=.22+.12*cloud+.02*grain+.10*cut,
                normal=normal_map(flow*4.5e-7+cloud*4e-6+grain*1.6e-7-cut*7e-7, .03/1024, wrap=True))


def jacket_maps(folder):
    """Extruded PVC jackets, once around and 0.24 m along (v): die lines, talc, grease, scuffs and the ink-jet marking."""
    rng = np.random.default_rng(13)
    shape = h, w = 6144, 960
    scale = JACKET[1]/h
    die, grain = streaks(shape, (115, 1.3), rng), streaks(shape, 1.4, rng)
    cloud, patch = fbm(shape, (24, 4), rng), fbm(shape, (90, 14), rng, 4)
    cut = gaussian_filter(scratches(shape, 260, 320, rng), .8)
    grease = step(.42, .80, .6*cloud+.4*patch)
    maps = save(folder, 'jacket', rough=.31+.015*die+.02*grain+.24*grease+.15*cut,
                normal=normal_map(die*4.5e-7+grain*3e-7+patch*6e-6-cut*3e-6, scale, wrap=True))
    for k, color in enumerate(LEAD_COLORS):
        ink = Image.new('L', (h, w))
        draw, x, y = ImageDraw.Draw(ink), .12*h, (.435+.02*(k % 3))*w
        for text, size, lift, gap in ((f'LEAD {k+1}', 69, 0, 60), ('25 mm', 69, 0, 4), ('2', 42, 20, 60), ('450/750 V', 69, 0, 60), (f'{2817+36*k}', 69, 0, 0)):
            font = ImageFont.load_default(size)
            draw.text((x, y-lift), text, font=font, fill=255, anchor='lm')
            x += draw.textlength(text, font=font)+gap
        ink = np.asarray(ink.rotate(90, expand=True), np.float32)/255*(1-.55*step(.50, .72, patch)-.5*cut)
        base = np.array(color)*(1-.16*grease+.10*(cloud-.5))[..., None]+(.030*cut+.012*step(.5, .9, cloud))[..., None]
        maps[f'color{k}'] = save(folder, f'jacket{k}', color=mix(base, np.array([.03, .03, .03] if k == 3 else [.58, .57, .53]), .85*ink[..., None]))['color']
    return maps


def coat_maps(folder):
    """Powder coat: a fine leathery texture with knocks and dusty patches. One tile is 0.25 m."""
    rng = np.random.default_rng(15)
    shape = 1024, 1024
    peel, cloud = streaks(shape, 1.7, rng), fbm(shape, (3, 3), rng)
    cut = scratches(shape, 60, 180, rng)
    return save(folder, 'coat', rough=.46+.03*peel+.16*cloud-.08*cut,
                normal=normal_map(peel*3.5e-6-cut*3e-6, .25/1024, wrap=True))


def paint_maps(folder):
    """Enamel on the fixture: a few small knocks down to the metal, rubbed grime and a wavy skin. One tile is 0.12 m."""
    rng = np.random.default_rng(29)
    shape = 1024, 1024
    peel, cloud, spot = streaks(shape, 2.2, rng), fbm(shape, (3, 3), rng), fbm(shape, (60, 60), rng, 3)
    cut = scratches(shape, 70, 130, rng)
    chip = step(*np.quantile(spot+.25*cloud, (.9955, .9975)), spot+.25*cloud)
    grime = step(.40, .85, .7*cloud+.3*spot)
    maps = save(folder, 'paint', rough=.30+.02*peel+.20*grime+.14*cut+.08*chip,
                normal=normal_map(peel*1.2e-6-cut*2.5e-6-gaussian_filter(chip, .8)*2.2e-5, .12/1024, wrap=True))
    for name, color in (('teal', (.018, .120, .134)), ('graphite', (.030, .036, .042))):
        base = np.array(color)*(1-.32*grime)[..., None]+.035*cut[..., None]
        maps[name] = save(folder, f'paint_{name}', color=mix(base, np.array([.24, .24, .235]), chip[..., None]))['color']
    return maps


def board_maps(folder):
    """Corrugated cardboard for the stores in the hall. One tile is 0.4 m."""
    rng = np.random.default_rng(17)
    shape = 1024, 1024
    flute, cloud = streaks(shape, (.8, 60), rng), fbm(shape, (4, 4), rng)
    return save(folder, 'board', color=np.array([.40, .265, .15])*(1+.05*flute-.22*cloud)[..., None], rough=.75+.1*cloud)


def floor_maps(folder):
    """Sealed concrete with tyre marks and repairs. One tile is 3 m."""
    rng = np.random.default_rng(19)
    shape = 2048, 2048
    cloud, fine = fbm(shape, (3, 3), rng, 7, .6), fbm(shape, (30, 30), rng)
    mark = gaussian_filter(scratches(shape, 40, 900, rng), 5)*8
    color = np.array([.225, .235, .23])*(1-.32*cloud+.10*fine-.35*np.clip(mark, 0, 1))[..., None]
    return save(folder, 'floor', color=color, rough=.24+.24*cloud+.05*fine)


def drawing_maps(folder):
    """A printed wiring diagram on A4: rules, routes and blocks, without any words. v runs up."""
    rng = np.random.default_rng(23)
    h, w = 1448, 2048
    ink = np.zeros((h, w), np.float32)

    def line(x0, y0, x1, y1, half=2):
        ink[min(y0, y1)-half:max(y0, y1)+half, min(x0, x1)-half:max(x0, x1)+half] = 1

    for a, b, c, d in ((60, 60, w-60, 60), (60, h-60, w-60, h-60), (60, 60, 60, h-60), (w-60, 60, w-60, h-60)):
        line(a, b, c, d, 3)
    for k in range(5):                                          # five routes that meet in one trunk
        y0, y1, trunk = 250+170*k, 330+130*k, 560+26*k
        line(330, y0, 620+40*k, y0)
        line(620+40*k, y0, 620+40*k, trunk)
        line(620+40*k, trunk, 1330-40*k, trunk)
        line(1330-40*k, trunk, 1330-40*k, y1)
        line(1330-40*k, y1, 1640, y1)
        for x, y in ((210, y0), (1640, y1)):
            for e in ((x, y-45, x+120, y-45), (x, y+45, x+120, y+45), (x, y-45, x, y+45), (x+120, y-45, x+120, y+45)):
                line(*e)
    for row in range(5):                                        # the parts table, as grey bars
        y = h-330+48*row
        line(1100, y, w-60, y)
        for x in (1130, 1300, 1620):
            ink[y+14:y+30, x:x+int(rng.uniform(60, 240 if x == 1620 else 120))] = .55
    cloud = fbm((h, w), (4, 5), rng)
    paper = np.array([.74, .735, .70])*(1-.05*cloud)[..., None]
    return save(folder, 'drawing', color=mix(paper, np.array([.045, .05, .075]), gaussian_filter(ink, .8)[..., None]))


def write(folder):
    """Write every map of the film into ``folder`` and return their paths by finish and kind."""
    folder.mkdir(parents=True, exist_ok=True)
    makers = dict(deck=deck_maps, machined=machined_maps, shell=shell_maps, pad=pad_maps, nylon=nylon_maps, jacket=jacket_maps,
                  coat=coat_maps, paint=paint_maps, board=board_maps, floor=floor_maps, drawing=drawing_maps)
    return {name: make(folder) for name, make in makers.items()}
