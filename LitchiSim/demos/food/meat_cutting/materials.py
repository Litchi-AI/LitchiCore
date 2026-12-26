"""Procedural workpiece and board albedos in material coordinates."""

import numpy as np
from scipy.ndimage import gaussian_filter

from .geometry import face_normals


def normalized_noise(rng, shape, sigma):
    field = gaussian_filter(rng.standard_normal(shape), sigma)
    return field / max(field.std(), 1e-8)


def meat_atlas(size=384):
    rng = np.random.default_rng(1726)
    u, v = np.meshgrid(np.linspace(0, 1, size), np.linspace(1, 0, size))
    shape = u.shape
    tiles = []
    for axis in range(3):
        broad = normalized_noise(rng, shape, (18, 25))
        muscle = normalized_noise(rng, shape, (1.4, 9))
        fine = normalized_noise(rng, shape, (.7, 2.0))
        field = normalized_noise(rng, shape, (7, 19))
        marbling = np.exp(-(field/.075)**2) * np.clip(.35 + .27*broad, 0, .8)
        shade = 7*broad + 4*muscle + 2*fine
        lean = np.array([153, 70, 73]) + shade[..., None] * [1.15, .65, .7]
        fat = np.array([221, 183, 159]) + (5*broad + 3*fine)[..., None]
        if axis == 2:
            band = np.clip(.68 + .32*broad + .14*muscle, 0, 1)
        else:
            line = .84 + .022*np.sin(11*u + .6*broad) + .014*broad
            band = np.clip((v-line)*45, 0, 1)
        blend = np.maximum(band, marbling)[..., None]
        tiles.append(np.uint8(np.clip(lean*(1-blend) + fat*blend, 0, 255)))
    return np.concatenate(tiles, axis=1)


def meat_uv(rest, faces):
    xyz = (rest-rest.min(0)) / np.ptp(rest, axis=0)
    triangles = xyz[faces]
    dominant = abs(face_normals(rest[faces])).argmax(axis=1)
    uv = np.empty((*faces.shape, 2), dtype=np.float32)
    for axis, dimensions in enumerate(((1, 2), (0, 2), (0, 1))):
        selected = dominant == axis
        uv[selected] = triangles[selected][..., list(dimensions)] * .99 + .005
        uv[selected, :, 0] = (uv[selected, :, 0]+axis)/3
    return uv.reshape(-1, 2)


def wood_texture(size=512):
    rng = np.random.default_rng(682)
    y, x = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size), indexing='ij')
    ripple = normalized_noise(rng, x.shape, (24, 56))
    grain = normalized_noise(rng, x.shape, (.9, 36))
    band = np.floor(y*8).astype(int).clip(0, 7)
    stripe = 2.5 * np.sin(410*y + 2.3*ripple + 1.5*x)
    shade = stripe + 3.7*grain + 3*ripple + rng.uniform(-10, 10, 8)[band]
    return np.uint8(np.clip(np.array([163, 115, 74]) + shade[..., None], 0, 255))
