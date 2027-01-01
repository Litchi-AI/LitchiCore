"""Local, repeatable microfinishes for the closure and the wrist."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from pxr import Sdf, UsdGeom, UsdShade, Vt

from litchisim.render.ovrtx import film, solids


def grain(directory):
    # One repeat spans a cap circumference. Finger smudges affect only gloss.
    rng = np.random.default_rng(111)
    size = 2048
    def noise(n):
        a = rng.standard_normal((n, n), dtype=np.float32)
        return np.asarray(Image.fromarray(a).resize((size, size), Image.Resampling.BICUBIC))

    def save(name, values):
        path = directory/(name+'.png')
        Image.fromarray(np.clip(values*255+.5, 0, 255).astype('uint8')).save(path, compress_level=1)
        return path

    # Short, faint surface scratches shared by the satin and matte finishes.
    scratches = Image.new('L', (size, size))
    pen = ImageDraw.Draw(scratches)
    for _ in range(450):
        x, y = rng.integers(0, size, 2)
        dx, dy = rng.normal(0, [18., 9.])
        pen.line((x, y, x+dx, y+dy), int(rng.integers(45, 215)), width=1)
    marks = gaussian_filter(np.asarray(scratches, dtype=np.float32)/255, .76)
    fine = noise(size)
    fine_grain = gaussian_filter(fine, .95, mode='wrap')
    height = fine_grain*.19 + .065*noise(420) + .1*noise(62) - .27*marks
    dy, dx = np.gradient(height)
    normal = save('grain', .5+.5*solids.unit(np.dstack((-dx, dy, np.ones_like(dx)))))
    haze = .018*noise(16) + .027*noise(105) + .045*fine_grain + .42*marks
    y, x = np.ogrid[:size, :size]
    for cx, cy in [(365, 1104), (898, 936), (1740, 980)]:
        a, b = (x-cx)/124, (y-cy)/172
        radius = np.hypot(a+.14*b*b,b)
        haze += .045*np.maximum(0, 1-radius*.73)*np.sin(79*radius+noise(53))
    return normal, save('satin', .293+haze), save('matte', .489+haze)


def planar_uv(prim, v, f, tile):
    flat = np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]])
    axes = np.array([[1, 2], [0, 2], [0, 1]])[np.abs(flat).argmax(1)]
    st = np.take_along_axis(v[f], axes[:, None], 2) / tile + .5
    coordinates(prim, st)


def coordinates(prim, st):
    uv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'faceVarying')
    uv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(st.reshape(-1, 2), np.float32)))


def cylinder_uv(prim, v, f, height, period):
    x, y, z = v[f].transpose(2, 0, 1)
    u = np.arctan2(y, x)/(2*np.pi)+.5
    u[(np.ptp(u, axis=1)>.5)[:, None] & (u<.5)] += 1
    side = np.stack([u, (z-height)/period+.5], axis=2)
    flat = np.ptp(z, axis=1) < 1e-6
    side[flat] = v[f[flat], :2]/period+.5
    coordinates(prim, side)


def housing(prim, geometry, mats, v, f):
    # Use the original Panda finish boundaries, preserving every face.
    colors = np.asarray(geometry.GetAttribute('primvars:displayColor').Get())
    lightness = colors[f, 0].mean(axis=1)
    binding = UsdShade.MaterialBindingAPI.Apply(prim)
    for name, mask in [('graphite', lightness<.7), ('steel', (lightness>=.7)&(lightness<.95)),
                       ('shell', lightness>=.95)]:
        if mask.any():
            subset = binding.CreateMaterialBindSubset(name, np.flatnonzero(mask).tolist())
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mats[name])
    binding.SetMaterialBindSubsetsFamilyType('partition')
    mesh = UsdGeom.Mesh(prim)
    mesh.CreateNormalsAttr().Set(film.vec3(solids.crease_normals(v, f, 32).reshape(-1, 3)))
    mesh.SetNormalsInterpolation('faceVarying')
    planar_uv(prim, v, f, .116)


def closure(directory):
    """Unrolled 96 × 24 mm mould finish. Match the sixty existing flute crests."""
    rng = np.random.default_rng(302)
    w, h = 4096, 1024
    x = (np.arange(w, dtype=np.float32)[None, :]+.5)/w
    z = (.5-(np.arange(h, dtype=np.float32)[:, None]+.5)/h)*24
    flutes = solids.smoothstep((6.2-z)*2)*solids.smoothstep((z+7)*3)
    crest = .5-.5*np.cos(x*(2*np.pi*60))
    noise = rng.standard_normal((h, w), dtype=np.float32)
    tool = gaussian_filter(noise, (12, 1.1), mode='wrap')
    grain = gaussian_filter(noise, .84, mode='wrap')
    scuffs = Image.new('L', (w, h))
    pen = ImageDraw.Draw(scuffs)
    for _ in range(245):
        u, v = rng.integers([w, h])
        pen.line((u, v, u+rng.normal(0, 12), v+rng.normal(0, 6)), int(rng.integers(40, 230)), width=2)
    wear = gaussian_filter(np.asarray(scuffs, dtype=np.float32)/255, 1.1)
    gloss = .302 + .109*grain + .18*tool - .073*flutes*crest + .23*wear
    height = .18*grain+.45*tool-.39*wear
    dy, dx = np.gradient(height)
    bump = .5+.5*solids.unit(np.dstack((-dx, dy, np.ones_like(dx))))
    tone = 1+.026*noise+.11*tool+flutes*(.188*crest-.099)+.17*wear
    base = tone[..., None]*np.array([28, 101, 181], np.float32)
    # Small inkjet lot on the skirt. One mark also makes the unscrewing legible.
    stamp = Image.new('L', (64, 14))
    ImageDraw.Draw(stamp).text((0, 0), 'L 07  13:26', fill=255)
    for j, i in np.argwhere(np.array(stamp)>85):
        u, v = i*6+221, j*6+651
        base[v:v+4, u:u+4] *= rng.uniform(.16, .38)
    for name, image in [('ink', base), ('ribs', 255*bump), ('gloss', 255*gloss)]:
        Image.fromarray(np.clip(image+.5, 0, 255).astype('uint8')).save(directory/(name+'.png'), compress_level=1)
    return dict(diffuse_reflection_color_image=directory/'ink.png',
                specular_reflection_roughness_image=directory/'gloss.png',
                geometry_normal_image=directory/'ribs.png')


def paper(directory):
    """Pale wave lines on the margins of the blank wrap."""
    w, h = 2048, 640
    y, x = np.ogrid[:h, :w]
    a = 2*np.pi*x/w
    lines = y+32*np.sin(5*a+y*.007)+14*np.cos(3*a+y*.011)
    edge = np.minimum(y,h-y)
    strength = solids.smoothstep((156-edge)/112)*(1.2+.65*np.cos(.39*lines))
    paper = np.array([238., 244., 240.])-strength[...,None]*np.array([49, 23, 5])
    paper += np.random.default_rng(8).normal(0, 3., (h,w,1))
    path = directory/'wrap.png'
    Image.fromarray(np.clip(paper,0,255).astype('uint8')).save(path, compress_level=1)
    return path


def linen(directory):
    n = 1024
    y, x = np.ogrid[:n, :n]
    warp = np.sin(x*.96)*np.cos(y*.97)
    stripe = np.minimum(abs(x-89), abs(x-n+89))
    thread = np.where((stripe<13) | (abs(stripe-26)<3), .19, .89)
    tone = thread+.047*warp+np.random.default_rng(31).normal(0, .052, (n,n))
    cloth = tone[...,None]*np.array([244, 238, 220])
    path = directory/'linen.png'
    Image.fromarray(np.clip(cloth,0,255).astype('uint8')).save(path, compress_level=1)
    return path
