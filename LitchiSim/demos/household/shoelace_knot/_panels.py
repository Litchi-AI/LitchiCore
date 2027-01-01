"""Print and stitch masks on the original practice shoe. Coordinates are in mm."""

from math import pi

import bpy
import numpy as np

from demos._bimanual.visual import col, link, node


def _smooth(x):
    t = np.clip(x, 0, 1)
    return t*t*(3 - 2*t)


def _stitch(across, along):
    """Slightly pinched ends and shadowing at the two needle holes."""
    s = (along + 2) % 4 - 2
    return _smooth((1.0 - (across/0.39)**2 - (s/1.7)**6)*1.8)


def _upper(x, y, sx, sw):
    edge = np.interp(x, sx, sw).astype(np.float32) - abs(y)
    cap = x - 164 + 0.005*y*y + 0.07*y
    facing = 9.8 - np.hypot(x.clip(58, 130) - x, abs(y) - 41)
    collar = 44 - np.hypot(x+86, y*0.91)
    side = 9 - edge
    panel = np.maximum.reduce([cap, facing, collar, side])
    s = np.where(panel == cap, y + y**3*0.000016, x)
    s = np.where(panel == collar, np.arctan2(y*0.91, x+86)*84/pi, s)
    seam = _stitch(panel-2.1, s) + _stitch(panel-4.5, s+0.5)*((cap > 0) | (collar > 0))
    return panel, seam


def _patch(x, y, sx, sw):
    xedge, yedge = sx/2-abs(x), sw/2-abs(y)
    dist = np.minimum(xedge, yedge)
    along = np.where(xedge < yedge, y, x)
    return 2.0-dist, _stitch(dist-3.1, along)


def finish(m, width, height, sx, sw, offset=0):
    """Keep the fabric shader and add a packed binding, topstitch and relief map."""
    is_upper = bool(offset)
    nx, ny = (4096, 1792) if is_upper else (1024, 1024)
    pixels = np.ones((ny, nx, 4), np.float32)
    rng = np.random.default_rng(73)
    x = ((np.arange(nx, dtype=np.float32)+0.5)/nx-0.5)*width + offset
    for row in range(0, ny, 128):
        y = ((np.arange(row, row+128, dtype=np.float32)[:, None]+0.5)/ny-0.5)*height
        dist, seam = (_upper if is_upper else _patch)(x, y, sx, sw)
        binding = _smooth(0.5+dist*1.9)
        nap = rng.normal(0, 0.075, binding.shape)
        stitch = seam*(0.9+0.08*np.sin(18*(x-y)))
        groove = np.exp(-((dist+0.24)/0.52)**2)
        band = pixels[row:row+128]
        band[..., 0] = binding
        band[..., 1] = stitch
        band[..., 2] = 0.25+0.28*binding+0.36*seam+nap-0.16*groove
    image = bpy.data.images.new(m.name+" binding", width=nx, height=ny, alpha=False)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(pixels.clip(0, 1).ravel())
    image.update()
    coord = node(m, "TexCoord")
    transform = node(m, "VectorMath")
    transform.operation = "MULTIPLY_ADD"
    transform.inputs[1].default_value = (1/width, 1/height, 1)
    transform.inputs[2].default_value = (0.5-offset/width, 0.5, 0)
    link(m, coord.outputs["Object"], transform.inputs[0])
    tex = node(m, "TexImage")
    tex.image = image
    link(m, transform.outputs[0], tex.inputs[0])
    mask = node(m, "SeparateColor")
    link(m, tex.outputs[0], mask.inputs[0])
    bsdf = m.node_tree.nodes["Principled BSDF"]
    color = bsdf.inputs["Base Color"].links[0].from_socket
    for channel, tint in [(0, "182937" if is_upper else "5a4130"), (1, "d8b989")]:
        mix = node(m, "MixRGB")
        link(m, mask.outputs[channel], mix.inputs[0])
        link(m, color, mix.inputs[1])
        mix.inputs[2].default_value = col(tint)
        color = mix.outputs[0]
    link(m, color, bsdf.inputs["Base Color"])
    bump = node(m, "Bump")
    bump.inputs["Strength"].default_value = 0.54
    bump.inputs["Distance"].default_value = 0.86
    link(m, mask.outputs[2], bump.inputs["Height"])
    link(m, bsdf.inputs["Normal"].links[0].from_socket, bump.inputs["Normal"])
    link(m, bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m
