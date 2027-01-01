"""Object-local tool marks in millimetres. Only shading data is authored."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Sdf, UsdGeom, Vt

from litchisim.render.ovrtx import film


def project(mesh, points, faces, normals, name, size):
    p = points[faces] * 1000.
    if name in ('bolt', 'nut'):
        # Keep seam triangles local. The end grain occupies its own planar island.
        offset = 1/12 if name == 'nut' else 0.
        u = (np.arctan2(p[..., 1], p[..., 0])/(2*np.pi) - offset) % 1.
        u += (np.ptp(u, axis=1, keepdims=True) > .5) & (u < .5)
        v = p[..., 2] + (9. if name == 'nut' else 1.)
        uv = np.stack((u*size[0], v), -1)
        cap = abs(normals[..., 2].mean(1)) > .975
        uv[cap] = p[cap, :, :2] + [.5*size[0], size[1] - 20.]
    else:
        axes = np.array([[1, 2], [0, 2], [0, 1]])[abs(normals.mean(1)).argmax(1)]
        uv = np.take_along_axis(p, axes[:, None, :], axis=2)
    coords = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'faceVarying')
    coords.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2)/size, np.float32)))


def surface(stage, output, name, size, resolution, metal):
    w, h = resolution
    dx, dy = size[0]/w, size[1]/h
    x = (np.arange(w, dtype=np.float32)[None, :]+.5)*dx
    z = (np.arange(h, dtype=np.float32)[:, None]+.5)*dy
    rng = np.random.default_rng(831)

    def noise(sx, sy):
        shape = (max(1, round(size[1]/sy)), max(1, round(size[0]/sx)))
        data = rng.standard_normal(shape, dtype=np.float32)
        return np.asarray(Image.fromarray(data).resize(resolution, Image.Resampling.BICUBIC))

    grain = rng.standard_normal((h, w), dtype=np.float32)
    brush = noise(1.6, .047)
    cloud = noise(4.1, 2.3) + .45*noise(.44, .35)
    marks = Image.new('L', resolution)
    draw = ImageDraw.Draw(marks)
    for _ in range(min(2200, int(size[0]*size[1]*.26))):
        a, b = rng.uniform([0, 0], [w, h])
        run = rng.exponential(1.7)/dx
        draw.line((a, b, a+run, b+run*rng.normal(0, .38)),
                  int(rng.uniform(48, 225)), width=int(rng.choice([1, 2, 2, 3])))
    scars = np.asarray(marks, np.float32)/255
    if name in ('nut', 'bolt'):
        # Both meshes are local to their own axis. One lead leaves a narrow burnished ribbon.
        bolt = name == 'bolt'
        on_end = z > (68 if bolt else 19)
        radius = np.hypot(x-size[0]*.5, z-size[1]+20)
        cut = np.where(on_end, radius, z)
        lathe = np.sin(cut * (2*np.pi/.138) + .45*cloud)
        if bolt:
            phase = ((z-1)/2.5 - x/size[0] + .5) % 1 - .5
            crest = np.clip((.21-abs(phase))*8, 0, 1)
            thread = (z > 21.) & ~on_end
            polish = np.where(thread, crest, .35)
            witness = np.exp(-((z-1-52.5-2.5*x/size[0])/.29)**2)
            wear = polish*.65 + witness*.69
            base = np.array([168., 179., 188.], np.float32)
        else:
            distance = abs((x*6/size[0]) % 1 - .5)
            wear = np.where(on_end, np.exp(-((radius-12.8)/1.35)**2)*.54,
                            np.exp(-((distance-.49)/.026)**2)*.42 + np.exp(-((abs(z-9)-7.8)/.38)**2)*.46)
            base = np.array([203., 195., 174.], np.float32)
        value = .92 + .075*grain + .036*brush + .024*cloud + .04*lathe + .29*wear + .46*scars
        rough = .295 + .04*grain + .045*brush + .013*cloud - .117*wear - .16*scars
        height = .035*grain + .046*brush + .037*lathe - .32*scars
        if bolt:
            # Shallow circular passes on the shoulder and oil left between the crests.
            groove = np.cos(cut*(2*np.pi/.31)+.15*cloud)
            value += .052*groove - .088*thread*(1-crest)
            rough += .026*groove - .038*thread
            height += .092*groove
        else:
            # Thin rolled highlight at the edges. Leave all six flats and their silhouettes intact.
            edge = np.minimum((.5-distance)*size[0]/6, 8-abs(z-9))
            height -= np.where(on_end, 0, 3.6*np.clip(1-edge/.32, 0, 1)**2)
            # Handling oil changes the finish more than the albedo.
            whorl = np.hypot((x-29.)*.78, z-7.8)
            oil = np.clip(1.-(whorl/5.6)**2, 0, 1)*(1.+np.cos(whorl*14 + .5*cloud))
            rough += .043*oil
            value -= .041*oil
            # A worn diagonal score on one flat makes its rotation easier to follow.
            score = np.exp(-((z-5.2-.51*(x-61))/.075)**2 - ((x-61)/4.3)**2)
            scar = np.clip(score*(1.+brush*.52), 0, 1)
            value -= .39*scar
            height -= .63*scar
            rough += .15*scar
    elif name == 'pad':
        base = np.array([57., 58., 60.], np.float32)
        value = 1 + .16*grain + .09*cloud
        rough = .58 + .06*grain
        height = .135*grain - .08*scars + .082*np.sin(12*z)
    elif name == 'finger':
        base = np.array([196., 201., 203.], np.float32)
        value = .98 + .057*grain + .031*brush + .024*cloud + .31*scars
        rough = .385 + .043*grain + .041*brush + .016*cloud - .105*scars
        height = .034*grain + .043*brush - .15*scars
    elif name == 'table':
        base = np.array([161., 112., 74.], np.float32)
        boards = (z/73).astype(int)
        direction = z*.64 + noise(315, 35)*.72 + .08*cloud
        rings = np.sin(3.9*direction + .46*noise(60, 9))
        seam = np.exp(-(np.minimum(z%73, 73-z%73)/.84)**2)
        stain = np.exp(-((np.hypot(x-462., z-205.)-42.)/1.7)**2)
        value = 1. + .05*grain + .059*rings + .07*noise(86, 1) + .046*noise(90, 27)
        value += .052*np.sin(boards*4) - .43*seam - .18*stain - .13*scars
        rough = .485 + .045*grain + .02*cloud + .13*seam - .07*stain
        height = .042*grain + .043*rings - .27*seam - .15*scars
    else:
        base = np.array([105., 118., 125.], np.float32)
        value = 1 + .034*grain + .065*brush + .014*cloud + .42*scars
        rough = .365 + .04*brush + .013*cloud - .14*scars
        height = .032*grain + .055*brush - .17*scars

    def save(suffix, values):
        # The USD layer and its maps travel together in the film directory.
        path = Path(f'{name}_{suffix}.png')
        Image.fromarray(np.clip(values[::-1], 0, 255).astype('uint8')).save(output/path, compress_level=1)
        return path

    gy, gx = np.gradient(height)
    normal = np.dstack((-gx, -gy, np.ones_like(gx)))
    return film.omni_surface(
        stage, '/World/Finishes/'+name, diffuse_reflection_weight=1., metalness=metal,
        diffuse_reflection_color_image=save('color', value[..., None]*base),
        specular_reflection_roughness_image=save('roughness', 255*rough),
        geometry_normal_image=save('normal', 127.5 + 127.5*normal),
        round_edges_radius=.00015 if name in ('nut', 'pad') else 0.)
