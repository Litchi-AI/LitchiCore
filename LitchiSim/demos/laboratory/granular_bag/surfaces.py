"""Repeatable PBR maps for the packing bench. All distances in metres."""
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdShade
from scipy.ndimage import map_coordinates


def _noise(rng, shape, grid):
    field = rng.standard_normal(grid, dtype=np.float32)
    coords = np.indices(shape, dtype=np.float32)
    for axis, cells in enumerate(grid):
        coords[axis] *= cells / shape[axis]
    return map_coordinates(field, coords, order=1, mode='grid-wrap')


def boards():
    """Oiled edge-glued beech, with fibres running along the counter."""
    rng = np.random.default_rng(318)
    shape = (1536, 2048)
    y, x = np.indices(shape, dtype=np.float32)
    board = (y // 192).astype(int)
    bend = 13 * _noise(rng, shape, (14, 4)) + 1.2 * _noise(rng, shape, (25, 8))
    grain = np.sin(.54 * (y + bend) + rng.uniform(0, 6, 8)[board])
    pores = _noise(rng, shape, (1300, 120))
    fibre = _noise(rng, shape, (300, 22))
    joint = np.exp(-((y + 96) % 192 - 96)**2 / 2)
    tone = (rng.uniform(.87, 1.10, 8)[board] + .021 * grain + .048 * fibre + .042 * pores
            - .22 * joint + .019 * rng.standard_normal(shape, dtype=np.float32))
    # Traces of tin bases and short cuts in the oil finish.
    marks = np.zeros(shape, np.float32)
    for cx, cy in ((529, 1224), (1468, 768), (1585, 1155)):
        r = np.hypot(x - cx, y - cy)
        marks += np.exp(-((r - 118 - fibre) / 4)**2) * np.clip(.5 + fibre, 0, 1)
    for _ in range(45):
        cx, cy = rng.uniform([235, 400], [1770, 1280])
        dx = x - cx
        line = y - cy - rng.uniform(-1, 1) * dx
        marks += np.exp(-((dx / rng.uniform(25, 95))**2 + line**2))
    return ((tone - .13 * marks)[..., None] * [145, 103, 71],
            .45 - .068 * pores + .18 * marks, .13 * pores - .6 * joint - .35 * marks)


def material(stage, name, color, roughness, metal=0., maps=None):
    """Bind linear constants or an sRGB albedo with raw roughness and normal."""
    path = '/World/CounterLooks/' + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    types = Sdf.ValueTypeNames
    shader.CreateOutput('surface', types.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    shader.CreateInput('diffuseColor', types.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness', types.Float).Set(float(roughness))
    shader.CreateInput('metallic', types.Float).Set(float(metal))
    if maps is None:
        return mat
    root = Path(stage.GetRootLayer().realPath).parent
    folder = root / 'counter_maps'
    folder.mkdir(exist_ok=True)
    reader = UsdShade.Shader.Define(stage, path + '/UV')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', types.Token).Set('st')
    reader.CreateOutput('result', types.Float2)
    rgb, rough, relief = maps()
    dy, dx = np.gradient(relief)
    normals = np.stack((-dx, dy, np.ones_like(dx)), axis=2)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    for key, data in [('diffuseColor', rgb), ('roughness', rough * 255), ('normal', 127.5 * (1 + normals))]:
        file = folder / f'{name}_{key}.png'
        Image.fromarray(np.clip(data, 0, 255).astype('uint8')).save(file, compress_level=1)
        tex = UsdShade.Shader.Define(stage, path + '/' + key)
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file', types.Asset).Set(Sdf.AssetPath('./' + file.relative_to(root).as_posix()))
        tex.CreateInput('sourceColorSpace', types.Token).Set('sRGB' if key == 'diffuseColor' else 'raw')
        tex.CreateInput('st', types.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
        for axis in 'ST':
            tex.CreateInput('wrap' + axis, types.Token).Set('repeat')
        if key == 'normal':
            shader.CreateInput('normal', types.Normal3f)
            tex.CreateInput('scale', types.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput('bias', types.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        output = 'r' if key == 'roughness' else 'rgb'
        tex.CreateOutput(output, types.Float if output == 'r' else types.Float3)
        shader.GetInput(key).ConnectToSource(tex.ConnectableAPI(), output)
    return mat


def cloth_uv(rest):
    """Unwrap the reference bag once. Split the back seam using its existing triangle corners."""
    x, y, z = rest.T
    u = (.5 + np.arctan2(x, -y) / (2 * np.pi)).reshape(-1, 3)
    u += (np.ptp(u, axis=1, keepdims=True) > .5) & (u < .5)
    uv = np.column_stack([u.ravel(), (z - .048) / .168])
    bottom = np.repeat(z.reshape(-1, 3).max(1) < .067, 3)
    uv[bottom] = rest[bottom, :2] / [.488, .168] + [.22, .46]
    return uv


def canvas():
    """Plain weave, yarn variation, woven tracer stripes and two rows of lockstitch."""
    rng = np.random.default_rng(72)
    shape = (1536, 4096)
    row, col = np.indices(shape, dtype=np.float32)
    x = (col / shape[1] - .5) * 488
    below = (row / shape[0]) * 168 - 12
    # Millimetres from the rim. Displace yarns on two scales, keeping the crossing order.
    warp = (x + .09 * _noise(rng, shape, (17, 225)) + .023 * _noise(rng, shape, (125, 350))) / .7
    weft = (below + .083 * _noise(rng, shape, (98, 31)) + .025 * _noise(rng, shape, (140, 144))) / .61
    a = np.cos(np.pi * warp)
    b = np.cos(np.pi * weft)
    over = .5 + .5 * np.tanh(5 * a * b)
    weave = over * a**2 + (1 - over) * b**2
    root = ((1 - a**2) * (1 - b**2))**2
    slub = over * _noise(rng, shape, (21, 712)) + (1 - over) * _noise(rng, shape, (272, 29))
    fuzz = rng.standard_normal(shape, dtype=np.float32)
    tone = (.855 + .30 * weave - .28 * root + .082 * slub + .022 * _noise(rng, shape, (12, 25))
            + .042 * fuzz)
    ribbon = np.minimum(abs(x + 39), abs(x - 205))
    dye = ((ribbon < 2.5) | (abs(ribbon - 5.1) < .68)) * (.76 + .19 * over + .07 * fuzz)
    cloth = np.array([206, 183, 149], np.float32)
    color = cloth + dye[..., None] * (np.array([31, 92, 89], np.float32) - cloth)
    seam = np.minimum(abs(below - 1.6), abs(below - 6.8))
    stitch = np.exp(-((seam / .22)**2 + (((x + 1.4) % 2.8 - 1.4) / 1.12)**6))
    crease = np.exp(-(seam / .5)**2) + np.exp(-((below - 8) / .32)**2)
    folded = below < 8
    tone *= 1 - .095 * folded - .3 * crease + .54 * stitch
    relief = .73 * weave - .31 * root + .065 * fuzz + .9 * stitch - .53 * crease
    return color * tone[..., None], .76 + .05 * slub - .055 * weave, relief


def beans():
    """Eight skins in one atlas. Keep the original hilum, skin coordinates and prototype rotations."""
    pack = Path(__file__).resolve().parents[3] / 'data/runtime/granular_bag/grain_textures'
    base = np.asarray(Image.open(pack / 'soybean_basecolor.png').convert('RGB'), np.float32)
    rough = np.asarray(Image.open(pack / 'soybean_roughness.png').convert('L'), np.float32)
    rng = np.random.default_rng(519)
    fields = []
    for color in [(229, 190, 110), (219, 166, 81), (229, 177, 92), (222, 183, 113),
                  (212, 170, 104), (233, 188, 105), (214, 159, 83), (222, 179, 101)]:
        mottling = _noise(rng, rough.shape, (8, 12))
        speckle = rng.standard_normal(rough.shape, dtype=np.float32)
        skin = base * (np.array(color, np.float32) / [194, 145, 71])
        skin *= (.89 + .047 * mottling + .023 * speckle)[..., None]
        fields.append(np.dstack([skin, rough / 255 - .008 + .04 * mottling, .028 * speckle]))
    atlas = np.vstack([np.hstack(fields[:4]), np.hstack(fields[4:])])
    return atlas[..., :3], atlas[..., 3], atlas[..., 4]


def brushed():
    """Fine horizontal brushing and partial handling marks in a 100 mm square."""
    rng = np.random.default_rng(763)
    shape = (1024, 1024)
    y, x = np.indices(shape, dtype=np.float32)
    lines = _noise(rng, shape, (930, 14))
    haze = _noise(rng, shape, (16, 12))
    oil = np.zeros(shape, np.float32)
    for cx, cy, angle in [(233, 275, .48), (795, 624, -.27), (358, 381, .69)]:
        u = (x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)
        v = (y - cy) * np.cos(angle) - (x - cx) * np.sin(angle)
        radius = np.hypot(u + .0016 * v**2, .63 * v)
        oil += np.exp(-((radius / 84)**3)) * (.60 + .40 * np.cos(radius * 1.23 + haze))
    scratch = np.maximum(0., -lines - 1.72)
    tone = 1 + .023 * lines - .046 * oil - .06 * scratch
    return tone[..., None] * [194, 196, 195], .265 + .05 * lines + .023 * haze + .17 * oil, .034 * lines


def powder():
    rng = np.random.default_rng(44)
    shape = (1024, 1024)
    grain = rng.standard_normal(shape, dtype=np.float32)
    rubbed = _noise(rng, shape, (23, 18))
    tone = 1 + .033 * rubbed + .046 * grain
    return tone[..., None] * [38, 88, 93], .38 + .024 * rubbed + .035 * grain, .051 * grain


def paper():
    rng = np.random.default_rng(211)
    shape = (1024, 1024)
    y, x = np.indices(shape, dtype=np.float32) / 1024 - .5
    grain = rng.standard_normal(shape, dtype=np.float32)
    wrinkles = _noise(rng, shape, (13, 21))
    fold = np.exp(-((abs(x) - .32 - .008 * wrinkles) / .014)**2)
    ink = np.exp(-((abs(y) - .14) / .005)**2)
    tone = .95 + .055 * grain + .043 * wrinkles - .17 * fold - .42 * ink
    return tone[..., None] * [173, 134, 90], .78 + .042 * wrinkles, .064 * grain - 1.6 * fold
