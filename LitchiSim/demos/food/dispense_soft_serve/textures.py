"""Procedural, deterministic image maps of the soft-serve machine, cup, robot and shop: no brand, no photograph."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from litchisim.render.finish import encoded, normal_map, save_map

from .appearance import PANEL_SIZE


def noise(shape, beta, seed, stretch=(1., 1.)):
    """Periodic 1/f**beta noise of zero mean and unit deviation; ``stretch`` elongates it along (rows, columns)."""
    fy, fx = np.fft.fftfreq(shape[0])*shape[0]*stretch[0], np.fft.rfftfreq(shape[1])*shape[1]*stretch[1]
    k = np.hypot(fy[:, None], fx[None])
    k[0, 0] = np.inf
    white = np.random.default_rng(seed).normal(size=shape)
    s = np.fft.irfft2(np.fft.rfft2(white)*k**(-beta/2), s=shape)
    return (s-s.mean())/s.std()


def wipes(shape, seed, count, length, width):
    """Soft curved cloth strokes: arcs of fine parallel lines."""
    rng = np.random.default_rng(seed)
    out = np.zeros(shape, np.float32)
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    for _ in range(count):
        cx, cy = rng.random()*shape[1], rng.random()*shape[0]
        radius, start = length*(.6+rng.random()), rng.random()*2*np.pi
        dx, dy = xx-cx+radius*np.cos(start), yy-cy+radius*np.sin(start)
        across = np.hypot(dx, dy)-radius
        along = np.angle(np.exp(1j*(np.arctan2(dy, dx)-start)))
        band = np.exp(-(across/width)**4)*np.exp(-(along/(.35+.3*rng.random()))**4)
        lines = np.interp(across, np.linspace(-width*2, width*2, 160), gaussian_filter1d(rng.normal(size=160), .8))
        out += .05*band*(.6+.5*lines)
    return out


def scratches(rng, size, count, shortest, longest):
    """Hairlines of random direction and strength."""
    image = Image.new('L', (size, size), 0)
    draw = ImageDraw.Draw(image)
    for _ in range(count):
        x, y, a = rng.random()*size, rng.random()*size, rng.random()*np.pi
        length = size*(shortest+longest*rng.random()**2)
        draw.line([x, y, x+length*np.cos(a), y+length*np.sin(a)], fill=int(60+130*rng.random()), width=1)
    return gaussian_filter(np.asarray(image, np.float32)/255, .6, mode='wrap')


def grained(rng, size, sigma):
    """Smooth periodic bumps of unit deviation."""
    bumps = gaussian_filter(rng.normal(size=(size, size)), sigma, mode='wrap')
    return bumps/bumps.std()


def steel_panel(px_per_m=5200):
    """The machine's front: vertical No. 4 grain with cloth wipes, dried water drops and finger marks.

    The marks live in the roughness alone; anything lighter reads as a drop hanging in the air.
    """
    W, H = (int(s*px_per_m) for s in PANEL_SIZE)
    rng = np.random.default_rng(21)
    grain = .8*noise((H, W), .2, 5, (90., 1.))+.5*noise((H, W), 1., 6, (60., 1.))
    cloud = noise((H, W), 2.6, 7)
    rough = .165+.014*grain+.022*cloud+wipes((H, W), 8, 22, W*.22, W*.022)
    drops = Image.new('L', (W, H), 0)
    draw = ImageDraw.Draw(drops)
    for _ in range(60):
        x, y = rng.random()*W, (1-rng.random()**1.4*.75)*H
        r = px_per_m*(.0006+.0020*rng.random()**2)
        draw.ellipse([x-r, y-r, x+r, y+r], outline=int(90+100*rng.random()), width=max(1, int(r*.22)), fill=26)
    rough += .10*gaussian_filter(np.asarray(drops, np.float32)/255, 1.)
    yy, xx = np.mgrid[:H, :W]
    for u, v in ((.80, .83), (.83, .80), (.77, .80), (.16, .55), (.19, .52), (.55, .30)):
        x, y = (xx-u*W)/px_per_m, (yy-(1-v)*H)/px_per_m
        rough += .045*np.exp(-((x/.0065)**2+(y/.0090)**2)**2)
    tint = np.array([.60, .595, .58])*(1+.02*cloud+.05*np.clip(grain, -2, 2))[..., None]
    return dict(rough=np.clip(rough, .09, .7), colour=encoded(tint), normal=normal_map(grain, strength=.08, wrap=True))


def plastic(size=1024):
    """Moulded plastic: spark-eroded orange peel with hairline scratches and hand grease."""
    peel = grained(np.random.default_rng(31), size, 3.2)
    scratch = scratches(np.random.default_rng(32), size, 70, .02, .10)
    return dict(normal=normal_map(peel*.5-scratch*1.5, strength=.10, wrap=True),
                rough=np.clip(.36+.045*noise((size, size), 2.2, 33)+.02*peel+.22*scratch, .1, .8))


def shell(size=1024):
    """Robot covers: satin paint with faint handling marks."""
    rng = np.random.default_rng(41)
    speck = grained(rng, size, 1.3)
    scratch = scratches(rng, size, 26, .01, .06)
    rough = .34+.04*noise((size, size), 2.3, 42)+wipes((size, size), 43, 10, size*.2, size*.03)+.2*scratch
    return dict(normal=normal_map(speck*.4-scratch, strength=.05, wrap=True), rough=np.clip(rough, .12, .8))


def glaze(size=1024):
    """Hand-made glaze of the wall tiles: pooled tone, pinholes and a gently uneven surface."""
    rng = np.random.default_rng(61)
    tone, wave = noise((size, size), 2.2, 62), noise((size, size), 3.4, 63)
    image = Image.new('L', (size, size), 0)
    draw = ImageDraw.Draw(image)
    for _ in range(240):
        x, y, r = rng.random()*size, rng.random()*size, .6+1.5*rng.random()**3
        draw.ellipse([x-r, y-r, x+r, y+r], fill=int(120+120*rng.random()))
    pin = gaussian_filter(np.asarray(image, np.float32)/255, .7, mode='wrap')
    return dict(colour=np.array([.22, .40, .34])*((1+.07*tone)*(1-.45*pin))[..., None],
                normal=normal_map(wave*9-pin*2, strength=.09, wrap=True), rough=np.clip(.12+.03*tone+.35*pin, .05, .7))


def cup_wrap(W=4096, H=1024):
    """Printed paper-cup wrap: slanted candy stripes, a plain lip and foot, the glued side seam and board fibre."""
    u, v = np.meshgrid((np.arange(W)+.5)/W, 1-(np.arange(H)+.5)/H)
    white, coral, deep = np.array([.955, .935, .895]), np.array([.885, .395, .375]), np.array([.70, .25, .25])

    def inked(inside, pixels=H):
        return np.clip(inside*pixels/1.5, 0, 1)
    stripes = 22
    wobble = .004*noise((H, W), 2., 72)
    stripe = inked(.25-np.abs(np.mod(u*stripes+v*.55, 1.)-.5)+wobble, W/stripes)*inked(v-.115)*inked(.885-v)
    ink = 1-.035*np.clip(noise((H, W), .6, 73), -1, 3)
    lines = inked(.010-np.abs(v-.095))+inked(.010-np.abs(v-.905))
    fibre = noise((H, W), .9, 74, (1., 2.2))
    seam = 1-.16*np.exp(-((u-.3106)/.0009)**2)-.03*np.exp(-((u-.3135)/.004)**2)
    colour = white*(1-stripe)[..., None]+coral*(stripe*ink)[..., None]
    colour += (deep-colour)*lines[..., None]
    overlap = np.clip((.31-u)/.0006+.5, 0, 1)*(np.abs(u-.31) < .02)
    return dict(colour=colour*((1+.010*fibre)*seam)[..., None],
                normal=normal_map(.30*fibre-6.*overlap, strength=.09, wrap=True),
                rough=np.clip(.40+.04*noise((H, W), 2.2, 75)+.02*fibre, .2, .8))


def waffle(size=1024):
    """Waffle cone wall: baked colour, uneven over the sheet and darker on the ribs, plus its relief."""
    y, x = np.mgrid[:size, :size]/size
    rib = np.maximum(*(np.exp(-((np.mod(d*6, 1.)-.5)/.13)**2) for d in (x+y, x-y)))
    fine = noise((size, size), .8, 92)
    bake = np.clip(.30+.16*noise((size, size), 2.0, 91)+.40*rib+.05*fine, 0, 1)[..., None]
    light, dark = np.array([.89, .73, .50]), np.array([.62, .41, .22])
    return dict(colour=light+(dark-light)*bake, normal=normal_map(rib*16+fine*.5, strength=.12, wrap=True))


def build(out):
    """Write every map into ``out`` and return the paths as ``maps[surface][channel]``."""
    out.mkdir(parents=True)
    maps = dict(panel=steel_panel, plastic=plastic, shell=shell, glaze=glaze, cup=cup_wrap, waffle=waffle)
    return {name: {channel: save_map(out/f'{name}_{channel}.png', image) for channel, image in draw().items()}
            for name, draw in maps.items()}
