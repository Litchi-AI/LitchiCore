"""Generate material maps in the output bundle. Colour is sRGB, data is linear."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pxr import Gf, Sdf, UsdGeom, UsdShade
from scipy.ndimage import gaussian_filter, grey_closing, grey_opening

from litchisim.render.ovrtx.usd import set_mdl_surface


def _noise(rng, n, size):
    field = rng.standard_normal((size, size), dtype=np.float32)
    return np.asarray(Image.fromarray(field).resize((n, n), Image.Resampling.BICUBIC))


def _rgb(base, shade):
    return np.clip(np.array(base, np.float32) + shade[..., None], 0, 255).astype('uint8')


def _normal(height):
    dy, dx = np.gradient(height)
    z = 127 / np.sqrt(1 + dx * dx + dy * dy)
    return np.stack((128 - dx * z, 128 + dy * z, 128 + z), axis=2).astype('uint8')


def _concrete(rng):
    # A 7.2 m repeat, with a saw cut every 3.6 m. Paint is part of the slab.
    n = 4096
    grain = rng.standard_normal((n, n), dtype=np.float32)
    mottling = 4 * _noise(rng, n, 13) + 3 * _noise(rng, n, 57) + 2 * _noise(rng, n, 318)
    relief = grain * .045 + _noise(rng, n, 800) * .052
    shade = grain * 5 + mottling - (grain < -2.6) * np.float32(28)
    marks = Image.new('L', (n, n), 128)
    draw = ImageDraw.Draw(marks)
    for _ in range(530):
        x, y = rng.integers(0, n, 2)
        width = int(rng.integers(1, 6))
        if rng.random() < .14:
            r = int(rng.integers(150, 850))
            a = int(rng.integers(360))
            draw.arc((x-r, y-r, x+r, y+r), a, a+int(rng.integers(6, 36)), 114, width)
        else:
            draw.line((x, y, x+rng.integers(-22, 25), y+rng.integers(10, 170)),
                      int(rng.integers(108, 139)), width)
    shade += np.asarray(marks, 'f') - 128
    rgb = _rgb((148, 147, 140), shade)
    rough = 130 + grain * 8 + mottling * 1.5
    for x in (1190, 2906):
        band = slice(x, x+34)
        visible = (grain[:, band] * 2 + mottling[:, band]) > -10
        rgb[:, band][visible] = _rgb((212, 165, 77), shade[:, band])[visible]
        rough[:, band][visible] -= 22
    for edge in (1024, 3072):
        for sl in (np.s_[edge:edge+3, :], np.s_[:, edge:edge+3]):
            rgb[sl] = rgb[sl] * .50
            relief[sl] -= .7
            rough[sl] += 28
    return rgb, rough, _normal(relief)


def _carton(rng, shipping):
    n = 2048 if shipping else 1024
    grain = rng.standard_normal((n, n), dtype=np.float32)
    flute = np.sin(np.arange(n, dtype='f') * (2 * np.pi * 102 / n))
    shade = grain * 7 + flute * 2.5 + 1.7 * _noise(rng, n, 25)
    edge = np.minimum(np.arange(n), np.arange(n)[::-1]).astype('f')
    fold = np.exp(-np.minimum(edge[:, None], edge[None, :]) / (n * .007))
    shade += fold * 26
    height = .05 * grain + flute * .07 - fold * 2
    img = Image.fromarray(_rgb((184, 139, 93) if shipping else (163, 129, 95), shade))
    draw = ImageDraw.Draw(img)
    ink = (68, 53, 42)
    for y in (n//84, n-n//84):
        draw.line((0, y, n, y), (127, 91, 63), 3)
        height[y-1:y+2] -= .46
    if shipping:
        for x in (172, 265):
            draw.polygon([(x-40, 198), (x, 110), (x+40, 198)], ink)
            draw.rectangle((x-11, 188, x+11, 277), ink)
        draw.rectangle((120, 284, 322, 294), ink)
        for i in range(3):
            draw.rectangle((126, 1760+32*i, 420-47*i, 1772+32*i), ink)
    # Unbranded routing label and a thermal barcode, printed in face space.
    x, y = int(.67*n), int(.21*n)
    w, h = int(.245*n), int(.184*n)
    draw.rectangle((x, y, x+w, y+h), (221, 216, 198))
    for i in range(4):
        draw.rectangle((x+w//14, y+h*(i+1)//10, x+w*(9-i)//10, y+h*(i+1)//10+n//200), ink)
    k = x+w//14
    while k < x+w*.93:
        stroke = int(rng.integers(2, 11))
        draw.rectangle((k, y+int(.55*h), k+stroke, y+int(.89*h)), ink)
        k += stroke + int(rng.integers(2, 8))
    if shipping:
        # Only two opposite faces carry the routing label. Keep the top plain.
        plain = _rgb((180, 133, 83), shade)
        color = np.hstack((np.asarray(img), plain))
    else:
        color = np.asarray(img)
    return color, 195 + 8*grain - 20*fold, _normal(height)


def _tape(rng):
    # Plain film, 90 mm by 0.9 m, with square texels. Trapped air is mottled in
    # both directions and the few creases run across the strip.
    w, h = 512, 5120

    def patches(columns):
        field = rng.standard_normal((columns * 10, columns), dtype='f')
        return np.asarray(Image.fromarray(field).resize((w, h), Image.Resampling.BICUBIC))

    fine = rng.standard_normal((h, w), dtype='f')
    air, wetting = patches(14), patches(4)
    lines = Image.new('L', (w, h))
    draw = ImageDraw.Draw(lines)
    for y in rng.integers(0, h, 18):
        x = int(rng.integers(-60, w-90))
        draw.line((x, y, x+int(rng.integers(90, 420)), y+int(rng.integers(-70, 71))), 255, 3)
    crease = np.asarray(lines.filter(ImageFilter.GaussianBlur(2)), 'f') / 255
    shade = 1.5*fine + 1.6*air + 1.8*wetting + 11*crease
    shade[:, :5] -= 16
    shade[:, -5:] -= 16
    return (_rgb((205, 170, 124), shade), 68 + 5*air + 7*wetting,
            _normal(.012*fine + .10*air + .9*crease))


def _map(stage, material, folder, name, channel, pixels):
    kind = Sdf.ValueTypeNames
    file = folder / f'{name}_{channel}.png'
    if channel == 'roughness':
        pixels = np.clip(pixels, 0, 255).astype('uint8')
    Image.fromarray(pixels).save(file, compress_level=1)
    path = material.GetPath()
    reader = UsdShade.Shader.Define(stage, path.AppendChild('UV'))
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', kind.Token).Set('st')
    reader.CreateOutput('result', kind.Float2)
    texture = UsdShade.Shader.Define(stage, path.AppendChild(channel + 'Map'))
    texture.CreateIdAttr('UsdUVTexture')
    texture.CreateInput('file', kind.Asset).Set(Sdf.AssetPath('./' + file.name))
    texture.CreateInput('sourceColorSpace', kind.Token).Set('sRGB' if channel == 'diffuseColor' else 'raw')
    for axis in 'ST':
        texture.CreateInput('wrap' + axis, kind.Token).Set('repeat')
    texture.CreateInput('st', kind.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
    if channel == 'normal':
        texture.CreateInput('scale', kind.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        texture.CreateInput('bias', kind.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
    scalar = channel == 'roughness'
    output = texture.CreateOutput('r' if scalar else 'rgb', kind.Float if scalar else kind.Float3)
    surface = UsdShade.Shader.Get(stage, path.AppendChild('Surface'))
    param_type = {'diffuseColor': kind.Color3f, 'roughness': kind.Float, 'normal': kind.Normal3f}
    surface.CreateInput(channel, param_type[channel]).ConnectToSource(output)


def _project_slab(stage, material):
    # Interpolated UVs on the kilometre-scale ground quantize to visible
    # blocks. Project the same maps in world metres for the OVRTX surface.
    path = material.GetPath().AppendChild('Projected')
    set_mdl_surface(material, path, 'OmniPBR.mdl', 'OmniPBR', {
        'project_uvw': True, 'world_or_object': True,
        'texture_scale': (1/7.2, 1/7.2), 'texture_translate': (.50, .58),
        'reflection_roughness_texture_influence': 1., 'bump_factor': .8,
    })
    shader = UsdShade.Shader.Get(stage, path)
    for prop, channel in [('diffuse_texture', 'diffuseColor'),
                          ('reflectionroughness_texture', 'roughness'),
                          ('normalmap_texture', 'normal')]:
        asset = shader.CreateInput(prop, Sdf.ValueTypeNames.Asset)
        asset.Set(Sdf.AssetPath(f'./slab_{channel}.png'))
        asset.GetAttr().SetColorSpace('sRGB' if channel == 'diffuseColor' else 'raw')


def _uv(mesh, floor=False, parcel=False):
    """Planar UVs per triangle corner, using the unchanged local mesh."""
    points = np.array(mesh.GetPointsAttr().Get())
    ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    if floor:
        uv = points[ids, :2] / 7.2 + [.50, .58]
    else:
        corners = points[ids]
        spans = np.ptp(corners, axis=1)
        axes = spans.argmin(1)
        normals = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
        corners = (corners-corners.min(1, keepdims=True)) / np.maximum(spans[:, None], 1e-7)
        uv = np.empty((*ids.shape, 2), 'f')
        for axis, pair in enumerate(((1, 2), (0, 2), (0, 1))):
            choose = axes == axis
            uv[choose] = corners[choose][:, :, pair]
            reverse = choose & (normals[:, axis] > 0 if axis == 1 else normals[:, axis] < 0)
            uv[reverse, :, 0] = 1 - uv[reverse, :, 0]
    if parcel:
        # Both halves of each map occupy exactly one box face.
        uv[:, :, 0] = .5 * (uv[:, :, 0] + (axes[:, None] != 0))
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        'st', Sdf.ValueTypeNames.TexCoord2fArray, 'faceVarying').Set(uv.reshape(-1, 2).astype('f'))


def _tape_uv(mesh):
    """Unfold the strip in metres: u across its 90 mm width, v along it."""
    points = np.array(mesh.GetPointsAttr().Get())
    corners = points[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
    across = int(np.ptp(points[:, 1]) < np.ptp(points[:, 0]))
    level = np.ptp(corners[:, :, 2], axis=1) < 1e-6
    along = np.where(level[:, None], corners[:, :, 1-across], corners[:, :, 2])
    uv = np.stack((corners[:, :, across] / .09 + .5, along / .9 + .5), axis=2)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        'st', Sdf.ValueTypeNames.TexCoord2fArray, 'faceVarying').Set(uv.reshape(-1, 2).astype('f'))


def _atlas(stage, looks):
    texture = UsdShade.Shader.Get(stage, looks.AppendChild('Albedo'))
    with Image.open(texture.GetInput('file').Get().resolvedPath) as image:
        return np.asarray(image.convert('RGB'), 'f')


def finish(stage, folder: Path, root, stock):
    rng = np.random.default_rng(574)
    for name, maker in [('slab', _concrete), ('parcel', lambda r: _carton(r, True)),
                        ('stock', lambda r: _carton(r, False)), ('tape', _tape)]:
        if name == 'stock':
            material = stock
        else:
            actor = {'slab': 'studio_floor', 'parcel': 'cardboard_box', 'tape': 'packing_tape_0'}[name]
            mesh = UsdGeom.Mesh.Get(stage, root + actor + '/Geometry')
            if not mesh:
                continue
            if name == 'tape':
                _tape_uv(mesh)
            else:
                _uv(mesh, name == 'slab', name == 'parcel')
            material = UsdShade.Material.Get(stage, root + actor + '/Looks/Material')
        for channel, pixels in zip(('diffuseColor', 'roughness', 'normal'), maker(rng)):
            if name == 'parcel' and channel != 'diffuseColor':
                pixels = np.hstack((pixels, pixels))
            _map(stage, material, folder, name, channel, pixels)
        if name == 'slab':
            _project_slab(stage, material)
        if name == 'tape':
            second = UsdGeom.Mesh.Get(stage, root + 'packing_tape_1/Geometry')
            _tape_uv(second)
            UsdShade.MaterialBindingAPI.Apply(second.GetPrim()).Bind(material)

    # Keep the rig's original atlas and vertex normals. Use the rest-frame
    # shoe UV islands to distinguish outsole rubber from the supple upper.
    for prim in stage.GetPrimAtPath(root.rstrip('/')).GetChildren():
        name = prim.GetName().split('__')[-1]
        rough = {'skin': .53, 'vest': .81, 'shirt': .87, 'bluejeans': .91, 'tennisshoes': .46}
        if name not in rough:
            continue
        path = prim.GetPath().AppendPath('Looks/Material')
        material = UsdShade.Material.Get(stage, path)
        surface = UsdShade.Shader.Get(stage, path.AppendChild('Surface'))
        surface.GetInput('roughness').Set(rough[name])
        if name == 'skin':
            # Hair shares the skin atlas. Its dark, saturated texels get a
            # matte finish so that the cool window does not turn the crown grey.
            color = _atlas(stage, path)
            peak = color.max(2)
            hair = ((color.min(2) < .40*peak) | (peak < 48)).astype('f')
            # Close the bright strands, then drop pupils and other specks.
            hair = grey_opening(grey_closing(hair, size=41), size=41)
            _map(stage, material, folder, name, 'roughness', 135 + 95*gaussian_filter(hair, 3))
            continue
        if name == 'tennisshoes':
            mesh = UsdGeom.Mesh(prim.GetChild('Geometry'))
            points = np.array(mesh.GetPointsAttr().Get(0))
            triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            uv = np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st').Get())
            rubber = Image.new('L', (2048, 2048), 117)
            draw = ImageDraw.Draw(rubber)
            for face in triangles[points[triangles, 2].mean(1) < points[:, 2].min() + .036]:
                draw.polygon([(float(u*2047), float((1-v)*2047)) for u, v in uv[face]], 186)
            _map(stage, material, folder, name, 'roughness', np.asarray(rubber))
        else:
            grain = rng.standard_normal((2048, 2048), dtype='f')
            xy = np.arange(2048, dtype='f') * 2.2
            threads = np.sin(xy + xy[:, None] * (.65 if name == 'bluejeans' else -.91))
            _map(stage, material, folder, name, 'normal', _normal(.052*grain + .061*threads))
            if name == 'vest':
                # The original waistcoat panels are flat swatches in the atlas.
                color = _atlas(stage, path)
                dye = 4*grain + 4*threads + 2*_noise(rng, 2048, 70) + 2*_noise(rng, 2048, 14)
                if color.shape[:2] == dye.shape:
                    woven = color * np.array([.87, .75, .85], 'f') + dye[..., None]
                    _map(stage, material, folder, name, 'diffuseColor', np.clip(woven, 0, 255).astype('uint8'))
            if name == 'bluejeans':
                albedo = UsdShade.Shader.Get(stage, path.AppendChild('Albedo'))
                albedo.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(.014, .018, .025, 0))
