"""Procedural surface maps for the close view: knitted wool, adhesive paper, linen, glazed tile and moulded plastic.

Every map is deterministic and drawn in fixed surface coordinates. Lengths are millimetres.
"""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

from litchisim.render.finish import LUMA, encoded, linear, normal_map, save_map
from litchisim.render.ovrtx.solids import smoothstep

from .garment import RADIUS, WIDTH

WALES, ROWS, RIBS, CUFF = 58, 70, 32, .122      # the stitch counts of textile.knitted_surface
PAPER = 4096                                    # pixels around the barrel, and the side of the square paper atlas
PAPER_MM = PAPER/(2*np.pi*RADIUS*1e3)
SIDE = round(WIDTH*1e3*PAPER_MM)                # atlas rows of the rolled face; the end face lies below them
CAP = PAPER-SIDE
NAVY, HEATHER = np.array((.020, .032, .051)), np.array((.088, .113, .143))


def save(folder, name, **maps):
    """Write the maps of one finish and return OmniSurface inputs. Colours come in linear light."""
    inputs = dict(color='diffuse_reflection_color_image', rough='specular_reflection_roughness_image',
                  normal='geometry_normal_image')
    return {inputs[kind]: save_map(folder/f'{name}_{kind}.png', encoded(x) if kind == 'color' else x)
            for kind, x in maps.items()}


def noise(shape, sigma, rng):
    """Tileable noise smoothed by ``sigma`` pixels, with unit deviation."""
    x = gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma, mode='wrap')
    return x/x.std()


def coarse(shape, cells, rng):
    """Tileable value noise with ``cells`` grid points (rows, columns), with unit deviation."""
    grid = rng.standard_normal(cells).astype(np.float32)
    y, x = ((np.arange(n)+.5)/n*c for n, c in zip(shape, cells))
    rows = map_coordinates(grid, np.meshgrid(np.arange(cells[0]), x, indexing='ij'), order=3, mode='grid-wrap')
    z = map_coordinates(rows, np.meshgrid(y, np.arange(shape[1]), indexing='ij'), order=1, mode='grid-wrap')
    return z/grid.std()


def yarn(c, r, wales, rows, rng, narrow=1.):
    """Stockinette at stitch coordinates (c, r): height 0..1, ply groove, fibre streaks and a shade per stitch.

    Each stitch is a V of two legs that rise out of the row below and dive under the row above.
    """
    jitter = rng.standard_normal((4, rows, wales)).astype(np.float32)
    best = np.zeros(c.shape, np.float32)
    along, across, shade = np.zeros_like(best), np.zeros_like(best), np.zeros_like(best)
    for side in (-1, 1):
        for back in (0, 1):
            for step in (0, side) if narrow == 1. else (0,):
                col, row = np.floor(c).astype(np.int32)-step, np.floor(r).astype(np.int32)-back
                shift, width, height, tint = jitter[:, row % rows, col % wales]
                s = r-row
                q = (c-col-.5)/narrow-side*(.075+.300*np.clip(s/1.3, 0, 1)**.85)-.020*shift
                q = q/(.232*(1+.07*width))
                h = np.sqrt(np.maximum(1-q*q-abs((s-.66)/.72)**2.6, 0))*(1.10-.24*s)*(1+.07*height)
                top = h > best
                best[top] = h[top]
                along[top], across[top], shade[top] = (s+3.7*(row % rows))[top], (side*q)[top], tint[top]
    ply = np.cos(2*np.pi*(along*2.4+.42*across))
    streak = noise((512, 512), (5, .8), rng)
    fibre = map_coordinates(streak, (along*46 % 512, (across*21+shade*83) % 512), order=1, mode='grid-wrap')
    return best, ply, fibre, shade


def wool(height, ply, fibre, shade, pitch, rng):
    """Colour, roughness and normals of a heathered yarn from its stitch geometry."""
    body = smoothstep(height/.75)
    relief = .74*height+.050*ply*body+.022*fibre*body
    light = np.clip(.16+.13*fibre+.05*ply+.05*noise(height.shape, 1.1, rng), 0, 1)
    tone = (.22+.78*body)*(1+.09*shade)*(1+.10*ply)*(1+.05*coarse(height.shape, (9, 7), rng))
    color = (NAVY+(HEATHER-NAVY)*light[..., None])*tone[..., None]
    rough = .86+.05*fibre*.5-.07*body
    return dict(color=color, rough=rough, normal=normal_map(gaussian_filter(relief, .7), pitch))


def sleeve_maps(folder, size=4096):
    """The sleeve unwrapped once around (columns) and along the arm (rows), with its 2x2 ribbed cuff."""
    rng = np.random.default_rng(4301)
    v, u = np.meshgrid(1-(np.arange(size, dtype=np.float32)+.5)/size, (np.arange(size, dtype=np.float32)+.5)/size,
                       indexing='ij')
    shape = v.shape
    # Hand tension: stitches wander by a fraction of their size.
    r = v*ROWS+.11*coarse(shape, (16, 5), rng)
    c = u*WALES+.10*coarse(shape, (14, 11), rng)
    knit = yarn(c, r, WALES, ROWS+2, rng)
    rib = u*RIBS+.5+.03*coarse(shape, (24, 16), rng)
    cuff = yarn(rib, r, RIBS, ROWS+2, rng, narrow=.66)
    groove = abs(rib-np.floor(rib)-.5) > .30        # the purl side shows short horizontal bars
    bars = .20+.16*abs(np.sin(np.pi*(r+.25*np.cos(2*np.pi*rib))))
    height = np.where(groove & (cuff[0] < bars), bars, cuff[0])
    below = v < CUFF+.0012*np.cos(2*np.pi*u*RIBS)
    parts = [np.where(below, a, b) for a, b in zip((height, *cuff[1:]), knit)]
    return save(folder, 'sleeve', **wool(*parts, 248/size, rng))


def knit_tile(folder, size=2048, wales=24, rows=28):
    """The same yarn as a tile of 97 mm x 99 mm for the upper sleeve."""
    rng = np.random.default_rng(4302)
    v, u = np.meshgrid(1-(np.arange(size, dtype=np.float32)+.5)/size, (np.arange(size, dtype=np.float32)+.5)/size,
                       indexing='ij')
    r, c = v*rows+.11*coarse(v.shape, (7, 3), rng), u*wales+.10*coarse(v.shape, (6, 5), rng)
    return save(folder, 'knit', **wool(*yarn(c, r, wales, rows, rng), 98/size, rng))


def paper_maps(folder):
    """Adhesive paper: the rolled face over the full width, and the wound layers of the end face below it.

    The sheet ends at the spiral seam of ``textile.paper_edges``.
    """
    rng = np.random.default_rng(4303)
    y, x = np.mgrid[0:SIDE, 0:PAPER].astype(np.float32)
    shape = y.shape
    axial = WIDTH*1e3*(1-(y+.5)/SIDE)               # millimetres from the open end
    around = (x+.5)/PAPER*2*np.pi
    seam = -1+3.9*(axial-.6)/(WIDTH*1e3-1.2)
    past = (around-seam) % (2*np.pi)*RADIUS*1e3     # millimetres past the cut edge
    past = np.where(past > 81.7, past-163.4, past)
    pulp = .55*noise(shape, (1.2, 2.4), rng)+.45*noise(shape, 7, rng)
    cloud = coarse(shape, (6, 10), rng)
    # The adhesive is coated in lanes and stops short of both ends.
    lane = smoothstep(.5+1.6*np.sin(2*np.pi*axial/6.1))
    tack = lane*smoothstep((axial-3.2)/.5)*smoothstep((WIDTH*1e3-3.2-axial)/.5)
    edge = np.exp(-(past/.16)**2)
    shadow = np.exp(-np.maximum(-past, 0)/.7)*(past < 0)
    tone = (1+.022*pulp+.016*cloud-.010*tack)*(1-.16*shadow-.10*edge)
    face = np.array((.600, .585, .540))*tone[..., None]
    height = .009*pulp+.0012*tack+.075*smoothstep(past/.30+.5)*(abs(past) < 12)*(1-smoothstep((past-2)/9))
    face_normal = normal_map(gaussian_filter(height, .8), 1/PAPER_MM)
    face_rough = .60+.04*cloud+.03*pulp-.12*tack

    j, i = np.mgrid[0:CAP, 0:CAP].astype(np.float32)
    j, i = (CAP/2-j-.5)/PAPER_MM, (i+.5-CAP/2)/PAPER_MM
    radius, angle = np.hypot(i, j), np.arctan2(j, i)
    winding = rng.standard_normal(4096).astype(np.float32)
    winding = .6*gaussian_filter1d(winding, 1.2)/.48+.4*gaussian_filter1d(winding, 14)/.14
    layer = np.interp(radius/26*3500+130*(angle/(2*np.pi) % 1), np.arange(4096), winding)
    end = np.array((.45, .42, .355))*(1+.15*np.clip(layer, -2.5, 2.5))[..., None]
    color = np.full((PAPER, PAPER, 3), .5, np.float32)
    rough, normal = np.full((PAPER, PAPER), .8, np.float32), np.full((PAPER, PAPER, 3), (.5, .5, 1), np.float32)
    color[:SIDE], rough[:SIDE], normal[:SIDE] = face, face_rough, face_normal
    color[SIDE:, :CAP] = end
    normal[SIDE:, :CAP] = normal_map(.022*np.clip(layer, -2.5, 2.5), 1/PAPER_MM)
    return save(folder, 'paper', color=color, rough=rough, normal=normal)


def linen_maps(folder, size=2048, threads=150):
    """Plain-woven upholstery, 150 mm to the tile."""
    rng = np.random.default_rng(4304)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)/size*threads
    y, x = y+.05*coarse(y.shape, (40, 6), rng), x+.05*coarse(x.shape, (6, 40), rng)
    over = np.sign(np.sin(np.pi*x)*np.sin(np.pi*y))
    warp = abs(np.sin(np.pi*x))**.6*(.62+.38*over*abs(np.sin(np.pi*y)))
    weft = abs(np.sin(np.pi*y))**.6*(.62-.38*over*abs(np.sin(np.pi*x)))
    slub = np.where(warp > weft, coarse(x.shape, (12, threads), rng), coarse(x.shape, (threads, 12), rng))
    height = np.maximum(warp, weft)
    tone = (.50+.50*height)*(1+.045*slub)
    return save(folder, 'linen', color=np.array((.255, .262, .205))*tone[..., None], rough=.88-.06*height,
                normal=normal_map(.20*height+.03*slub, 150/size, wrap=True))


def tile_maps(folder, size=2048):
    """Glazed 150 mm x 75 mm wall tiles in a half bond, 600 mm to the map."""
    rng = np.random.default_rng(4305)
    y, x = (np.mgrid[0:size, 0:size].astype(np.float32)+.5)*600/size
    row = np.floor(y/75).astype(int)
    along = x+75*(row % 2)
    col = np.floor(along/150).astype(int) % 4
    edge = np.minimum(np.minimum(along % 150, 150-along % 150), np.minimum(y % 75, 75-y % 75))
    glaze = smoothstep((edge-1.1)/.5)
    tone = 1+.035*rng.standard_normal((8, 4))[row, col]+.012*coarse(x.shape, (24, 24), rng)
    color = np.array((.33, .315, .285))+(np.array((.56, .60, .565))*tone[..., None]-(.33, .315, .285))*glaze[..., None]
    height = 1.2*smoothstep((edge-1)/3.2)+.05*coarse(x.shape, (20, 14), rng)
    return save(folder, 'tile', color=color, rough=.82-.66*glaze, normal=normal_map(height, 600/size, wrap=True))


def terry_map(folder, name, color, source):
    """The photographed loop pile dyed to another linear colour."""
    pile = linear(np.asarray(Image.open(source).convert('RGB'), np.float32)/255) @ LUMA
    return save(folder, name, color=np.asarray(color)*np.clip(pile/np.median(pile), .25, 2.2)[..., None])


def moulded_maps(folder, size=1024):
    """Fine spark-eroded texture with faint handling marks, 60 mm to the tile."""
    rng = np.random.default_rng(4306)
    grain, wear = noise((size, size), 1.1, rng), coarse((size, size), (5, 5), rng)
    streak = noise((size, size), (1, 26), rng)
    return save(folder, 'moulded', rough=np.clip(.43+.022*grain+.045*wear+.022*streak, 0, 1),
                normal=normal_map(.0022*grain, 60/size, wrap=True))
