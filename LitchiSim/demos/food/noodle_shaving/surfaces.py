"""Procedural maps in metres, written beside kitchen.usdc. Every tile repeats without a seam."""

import numpy as np
from PIL import Image, ImageDraw


# Width and height in metres covered by one repeat of each map.
SPAN = dict(worktop=(1.4, 1.2), dough=(.29, .21), cut_faces=(.08, .04), Inox=(.64, .32),
            Glaze=(1., 1.), Bamboo=(.24, .12), Weave=(.24, .24))
BENCH = (-.55, -.55)

# Flour on the bench: centre, half-widths and amount of each handful.
HANDFULS = ((.17, -.15, .15, .075, 1.), (.31, -.205, .12, .05, .85), (.06, -.03, .13, .06, .8),
            (.20, .15, .13, .06, .8), (-.13, .12, .13, .09, .95), (.42, -.27, .12, .055, .8),
            (.80, -.17, .10, .07, .9), (.36, .24, .16, .03, .6))


def noise(rng, size, sx, sy=None):
    w, h = size
    rows, columns = max(2, round(h / (sy or sx))), max(2, round(w / sx))
    source = rng.standard_normal((rows, columns), dtype=np.float32)
    if (rows, columns) == (h, w):
        return source
    source = Image.fromarray(np.pad(source, 3, mode='wrap'))
    return np.array(source.resize(size, Image.Resampling.BICUBIC, box=(3, 3, 3+columns, 3+rows)))


def dusting(x, y):
    """Smooth amount of loose flour, combed by two passes of a hand."""
    amount = np.zeros(np.broadcast(x, y).shape, dtype='f')
    for u, v, a, b, weight in HANDFULS:
        amount += weight*np.exp(-((x-u)/a)**2 - ((y-v)/b)**2)
    reach = np.hypot(x-.02, y+.36)
    for r in (.205, .223, .242, .259):
        amount *= 1 - .6*np.exp(-((reach-r)/.0055)**2)*np.clip((x-.07)*14, 0, 1)
    # Keep the foot of the robot clean.
    return amount*np.clip((np.hypot(x, y+.315) - .15)/.04, 0, 1)


def _save(folder, name, color, roughness, relief):
    def write(layer, data):
        pixels = np.clip(data, 0, 255).astype('uint8')
        Image.fromarray(pixels[::-1]).save(folder / f'{name}_{layer}.png', compress_level=2)

    write('color', color)
    write('rough', 255 * roughness)
    y, x = np.gradient(relief)
    nz = 127.5 / np.sqrt(1 + x*x + y*y)
    write('normal', np.stack((127.5 - nz*x, 127.5 - nz*y, 127.5 + nz), axis=-1))


def _tint(rgb, value):
    return np.asarray(rgb, np.float32) * value[..., None]


def _blend(base, rgb, amount):
    return base + (np.asarray(rgb, np.float32) - base)*amount[..., None]


def _grain(rng, size):
    w, h = size
    x = np.arange(w, dtype='f')[None, :]
    y = np.arange(h, dtype='f')[:, None]
    warp = 4 * noise(rng, size, w/5, h/9) + .55 * noise(rng, size, w/35, h/50)
    figure = np.sin(y*.17 + x*.004 + warp + .6*np.sin(y*.09 + warp))
    pore = noise(rng, size, 27, 1.2)
    return .55*pore + .5*noise(rng, size, 135, 5) - .52*np.maximum(0., figure)**5, pore


def _scratches(rng, size, count, longest, slant):
    sheet = Image.new('L', size)
    draw = ImageDraw.Draw(sheet)
    for _ in range(count):
        i, j = rng.uniform([0, 0], size)
        a, length = rng.uniform(-slant, slant), rng.uniform(.08, 1)*longest
        draw.line([(i, j), (i+np.cos(a)*length, j+np.sin(a)*length)], fill=int(rng.integers(20, 130)))
    return np.asarray(sheet).astype('f') / 255


def _counter(folder):
    rng = np.random.default_rng(486)
    size = w, h = 5120, 4388
    (wide, deep), (x0, y0) = SPAN['worktop'], BENCH
    x = (np.arange(w, dtype='f')[None, :] + .5) * (wide / w) + x0
    y = (np.arange(h, dtype='f')[:, None] + .5) * (deep / h) + y0
    grain, pore = _grain(rng, size)
    plank = np.floor((y[:, 0] - y0) / .1).astype(int)
    edge = (y - y0) / .1 % 1
    edge = np.minimum(edge, 1-edge)
    tone = np.empty((h, 1), dtype='f')
    for i in np.unique(plank):
        # Every board is cut from a different length of timber.
        rows, shift = plank == i, int(rng.integers(w))
        grain[rows], pore[rows] = np.roll(grain[rows], shift, 1), np.roll(pore[rows], shift, 1)
        tone[rows] = rng.uniform(-.13, .11)
    cuts = _scratches(rng, size, 900, 330, 1.35)
    coarse, fine = noise(rng, size, 150, 95), noise(rng, size, 3)
    grease = np.clip(noise(rng, size, 330, 250) - .9, 0, 1)
    value = (1 + .125*grain + .06*coarse + tone - .11*grease - .34*cuts
             - .62*np.exp(-(edge/.0085)**2))
    for u, v, r in ((-.02, .19, .075), (.93, -.16, .06)):
        ring = np.hypot(x-u, y-v)
        value -= .17*np.exp(-((ring-r)/.0022)**2)*np.clip(.55+.6*coarse, 0, 1)
    base = _tint([139, 101, 70], value)
    # A thin film worked into the pores surrounds the loose flour.
    grit = noise(rng, size, 1)
    film = np.clip(1.3*dusting(x, y) + .12*coarse + .16*fine + .22*grit - .17 + .10*pore, 0, .9)
    speck = np.clip(2.6*(grit + .35*fine + .8*dusting(x, y) - 3.1), 0, 1)
    film = np.maximum(film, .85*speck)
    base = _blend(base, [231, 223, 206], film)
    _save(folder, 'worktop', base, .47 + .05*grain + .05*coarse - .05*grease + .32*film,
          .26*pore - .8*cuts - 1.4*np.exp(-(edge/.0085)**2) + .5*film)


def _dough(folder):
    rng = np.random.default_rng(123)
    size = 3072, 2224
    grit, grain, crumb = noise(rng, size, 1), noise(rng, size, 2.4), noise(rng, size, 9)
    broad, patch = noise(rng, size, 260, 170), noise(rng, size, 75, 55)
    # A thin coat of dry flour, rubbed along the loaf and gathered in fine crumbs.
    rub, clump = noise(rng, size, 130, 16), noise(rng, size, 17)
    powder = np.clip(.55 + .05*broad + .06*patch + .10*rub + .15*clump + .13*crumb + .08*grain, 0, 1)
    loose = np.clip(crumb + .6*clump - 1.75, 0, 1)
    stretch = noise(rng, size, 210, 5)
    pits = np.clip(noise(rng, size, 8) - 2.2, 0, 1)
    color = _tint([238, 223, 192], 1 + .012*stretch + .01*patch - .14*pits)
    color = _blend(color, [245, 240, 229], np.clip(.72*powder + .45*loose, 0, .94))
    color *= (1 + .012*grit + .014*grain)[..., None]
    _save(folder, 'dough', color, .56 + .26*powder + .02*grain,
          .5*grain + .3*grit + 1.1*crumb*powder + 1.1*loose + .35*stretch + 1.3*patch - 2.2*pits)

    size = 2048, 1024
    # A fresh cut: gluten drawn along the stroke, fine crumb and burst bubbles.
    drag, fibre = noise(rng, size, 460, 30), noise(rng, size, 170, 9)
    cloud, crumb, fine = noise(rng, size, 150, 110), noise(rng, size, 15), noise(rng, size, 4)
    bubble = np.clip(noise(rng, size, 44, 21) - 1.6, 0, 1) + np.clip(noise(rng, size, 18, 13) - 1.75, 0, 1)
    value = 1 + .018*drag + .016*fibre + .020*cloud + .016*crumb + .010*fine - .15*bubble
    color = _blend(_tint([240, 226, 195], value), [248, 242, 227], np.clip(.35 + .10*cloud + .12*crumb, 0, .7))
    _save(folder, 'cut_faces', color, .40 + .05*cloud + .04*crumb + .2*bubble,
          1.3*drag + .75*fibre + .9*crumb + .15*fine - 4*bubble)


def _stoneware(folder):
    rng = np.random.default_rng(3857)
    size = 2048, 2048
    xy = np.linspace(-.215, .215, size[0], dtype='f')
    r = np.hypot(xy[None, :], xy[:, None])
    cloud, mottle, grain = noise(rng, size, 170), noise(rng, size, 22), noise(rng, size, 2.8)
    specks = np.clip((grain - 2.25)*1.6, 0, 1)
    radius = r + .00028*cloud
    wheel = np.sin(radius*1610 + 1.6*np.sin(radius*354))
    # Bowls are nested and stirred in, so the floor is scuffed.
    scuffs = _scratches(rng, size, 260, 240, 3.1)*np.exp(-(r/.13)**4)
    value = 1 + .03*cloud + .018*mottle + .015*grain + .012*wheel - .45*specks + .12*scuffs
    base = _tint([57, 88, 97], value)
    slip = np.clip((.00131 - abs(radius-.186))*3500, 0, 1) + np.clip((.00069 - abs(radius-.19))*4800, 0, 1)
    base = _blend(base, [186, 184, 160], .8*slip*np.clip(.9 + .16*mottle, 0, 1))
    base = _blend(base, [78, 55, 39], np.clip((radius-.2025)*445, 0, 1))
    _save(folder, 'basin', base, .40 + .012*cloud + .06*scuffs + .08*specks, .012*wheel + .02*cloud)


def _steel(folder):
    rng = np.random.default_rng(82)
    size = 512, 320
    x = np.linspace(0, 1, size[0], dtype='f')[None, :]
    y = np.linspace(-1, 1, size[1], dtype='f')[:, None]
    brush, marks = noise(rng, size, 72, 1.), noise(rng, size, 31, 28)
    # Polished cutting edge and darker honed channel.
    lip = np.clip((.061 - x)*162, 0, 1)
    tint = 1 + .052*brush + .026*marks + .62*lip - .16*np.exp(-((x-.069)/.028)**2)
    tint += .23*np.abs(y)**4
    _save(folder, 'shaving_blade', _tint([122, 129, 138], tint),
          .32 + .036*brush + .031*marks - .135*lip, .056*brush)

    size = 4096, 2048
    brush, hair = noise(rng, size, 260, 1.2), _scratches(rng, size, 1500, 420, .5)
    cloud, smear = noise(rng, size, 340, 250), noise(rng, size, 110, 85)
    # Dried drops leave a pale rim. Wiping leaves broad duller strokes.
    drops = noise(rng, size, 42)
    rim = np.exp(-((drops-1.75)/.10)**2)*np.clip(cloud - .4, 0, 1)
    dull = np.clip(.28 + .22*smear + .32*cloud, 0, 1)
    value = 1 + .055*brush + .06*cloud - .13*dull + .16*rim - .12*hair
    _save(folder, 'Inox', _tint([186, 184, 180], value),
          .27 + .02*brush + .13*dull + .10*rim + .06*hair, .10*brush - .30*hair)


def _tiles(folder):
    rng = np.random.default_rng(41)
    size = 2560, 2560
    cell = size[0]//10
    v, u = np.indices((cell, cell), dtype='f')/cell - .5
    border = np.tile(np.maximum(abs(u), abs(v)), (10, 10))
    shade = np.kron(rng.uniform(-.06, .04, (10, 10)), np.ones((cell, cell))).astype('f')
    warm = np.kron(rng.uniform(-1, 1, (10, 10)), np.ones((cell, cell))).astype('f')
    cloud, ripple = noise(rng, size, 90), noise(rng, size, 34)
    height = np.linspace(0, 1, size[1], dtype='f')[:, None]
    run = np.clip(noise(rng, size, 9, 420) + .5*noise(rng, size, 60, 700) - 1.2, 0, 1)
    splash = np.clip(noise(rng, size, 8) - 2.1, 0, 1)*np.exp(-height*3.2)
    # Soot and grease gather in the joints and just above the shelf.
    grime = .42*np.clip((border-.445)/.04, 0, 1) + .34*np.exp(-height/.22)*np.clip(.6+.5*cloud, 0, 1) + .22*run
    value = 1 + shade + .018*cloud + .012*ripple - .30*grime - .5*splash
    base = _tint([176, 181, 172], value) + warm[..., None]*np.array([2., .5, -3.], dtype='f')
    base = _blend(base, [128, 104, 72], .30*np.clip(grime, 0, 1))
    _save(folder, 'Glaze', base, .20 + .30*np.clip(grime, 0, 1) + .02*cloud,
          .55*ripple + 1.1*cloud - 46*np.clip(border-.462, 0, 1))


def _timber(folder):
    rng = np.random.default_rng(197)
    size = 1536, 1024
    grain, pore = _grain(rng, size)
    w, h = size
    u = np.arange(w, dtype='f')[None, :] / w
    v = np.arange(h, dtype='f')[:, None] / h
    # The last quarter of the atlas is a separate cross-cut of the board.
    radial = np.hypot(u-.38, v-.68) + .002*noise(rng, size, 41, 29)
    rings = np.sin(360 * radial + .88*np.sin(147*radial))
    along = np.random.default_rng(23)
    fibre = .6*noise(along, size, 420, 4) + .5*noise(along, size, 190, 11) + .4*noise(along, size, 90, 1.6)
    grain = np.where(v > .75, .56*rings + .35*pore - .88, .4*grain + fibre)
    # Flour wiped along the board stays in the pores.
    dust = np.clip(.12 + .11*noise(rng, size, 150, 90) + .03*noise(rng, size, 24) + .03*noise(rng, size, 5)
                   + .09*noise(along, size, 210, 7), 0, .6)
    tint = 1 + .10*grain + .035*noise(rng, size, 220, 28)
    color = _blend(_tint([170, 136, 100], tint), [233, 224, 206], dust)
    _save(folder, 'paddle', color, .45 + .035*grain + .29*dust, .10*pore + .30*dust)
    size = 512, 256
    grain, pore = _grain(rng, size)
    _save(folder, 'shaver_handle', _tint([92, 60, 40], 1 + .16*grain), .36 + .06*grain, .07*pore)

    size = 1536, 768
    fibre, tone = noise(rng, size, 330, 2.4), noise(rng, size, 260, 40)
    split = np.clip(noise(rng, size, 420, 5) - 1.5, 0, 1)
    value = 1 + .085*fibre + .03*tone - .4*split
    _save(folder, 'Bamboo', _tint([190, 157, 111], value), .5 + .04*fibre, .32*fibre - 1.2*split)
    size = 1536, 1536
    # Plain weave of 10 mm bamboo strips.
    v, u = np.indices(size, dtype='f') / 64
    over = (np.floor(u) + np.floor(v)) % 2
    a, b = u % 1 - .5, v % 1 - .5
    crown = np.where(over, np.cos(b*np.pi)*(.55 + .45*np.cos(a*np.pi)), np.cos(a*np.pi)*(.55 + .45*np.cos(b*np.pi)))
    fibre = np.where(over, noise(rng, size, 90, 2.2), noise(rng, size, 2.2, 90))
    strip = np.where(over, np.kron(rng.normal(size=(24, 1)), np.ones((64, 1))),
                     np.kron(rng.normal(size=(1, 24)), np.ones((1, 64))))
    value = .50 + .55*np.clip(crown, 0, 1)**.6 + .06*fibre + .05*strip
    _save(folder, 'Weave', _tint([186, 151, 104], value), .55 + .03*fibre, 5*crown + .3*fibre)


def _porcelain(folder):
    rng = np.random.default_rng(308)
    size = 1024, 256
    v = np.linspace(0, 1, size[1], dtype='f')[:, None]
    slip = noise(rng, size, 8, 4)
    y = v + .004*slip + .009*noise(rng, size, 128, 32)
    cobalt = np.clip(42*(y-.903), 0, 1) + np.clip(61*(.024-np.abs(y-.802)), 0, 1)
    base = _tint([203, 197, 181], 1 + .014*slip)
    color = _blend(base, [67, 85, 101], np.clip(cobalt, 0, 1))
    _save(folder, 'RiceWhite', color, .24 + .022*slip, .028*slip)


def generate(folder):
    for build in (_counter, _dough, _stoneware, _steel, _tiles, _timber, _porcelain):
        build(folder)
