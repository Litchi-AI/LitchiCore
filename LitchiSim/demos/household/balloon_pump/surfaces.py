"""Object-local coordinates and procedurally baked bench finishes."""
import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt


def _map(material, folder, name, channel, pixels):
    """Write a layer-local texture. Scalar and tangent-space maps stay linear."""
    kind = Sdf.ValueTypeNames
    stage = material.GetPrim().GetStage()
    shader = UsdShade.Shader.Get(stage, material.GetPath().AppendChild('Surface'))
    uv = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('UV'))
    uv.CreateIdAttr('UsdPrimvarReader_float2')
    uv.CreateInput('varname', kind.Token).Set('st')
    uv.CreateOutput('result', kind.Float2)
    tex = UsdShade.Shader.Define(stage, material.GetPath().AppendChild(channel))
    tex.CreateIdAttr('UsdUVTexture')
    filename = f'{name}_{channel}.png'
    Image.fromarray(np.clip(pixels, 0, 255).astype('uint8')).save(folder / filename, compress_level=1)
    tex.CreateInput('file', kind.Asset).Set(Sdf.AssetPath('./' + filename))
    tex.CreateInput('sourceColorSpace', kind.Token).Set('sRGB' if channel == 'diffuseColor' else 'raw')
    tex.CreateInput('st', kind.Float2).ConnectToSource(uv.ConnectableAPI(), 'result')
    for axis in ('wrapS', 'wrapT'):
        tex.CreateInput(axis, kind.Token).Set('repeat')
    if channel == 'normal':
        tex.CreateInput('scale', kind.Float4).Set(Gf.Vec4f(2))
        tex.CreateInput('bias', kind.Float4).Set(Gf.Vec4f(-1))
    out = 'r' if pixels.ndim == 2 else 'rgb'
    tex.CreateOutput(out, kind.Float if out == 'r' else kind.Float3)
    shader.CreateInput(channel, {'normal': kind.Normal3f, 'diffuseColor': kind.Color3f,
                                 'roughness': kind.Float}[channel]).ConnectToSource(tex.ConnectableAPI(), out)


def _coords(prim, uv):
    data = np.ascontiguousarray(uv.reshape(-1, 2), dtype=np.float32)
    st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        'st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(data))


def _corners(prim):
    mesh = UsdGeom.Mesh(prim)
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    points = np.asarray(mesh.GetPointsAttr().Get())
    return points[faces]


def _noise(rng, n, w, h):
    field = rng.standard_normal((h, w), dtype=np.float32)
    return np.asarray(Image.fromarray(field).resize((n, n), Image.Resampling.BICUBIC))


def oak(material, directory):
    """Lamellae about 95 mm wide. Reserve the bottom of the atlas for end grain."""
    rng = np.random.default_rng(725)
    n = 4096
    y, x = np.mgrid[:n, :n].astype(np.float32) / n
    fiber = _noise(rng, n, 76, 3300)
    grain = _noise(rng, n, 13, 710)
    wave = _noise(rng, n, 8, 22)
    board = np.minimum((y * 10).astype(int), 9)
    value = rng.normal(0., 6., size=10).astype('f')[board]
    rings = y * 181 + 1.9 * wave + .07 * grain
    value += 5 * grain + 6 * fiber + 4 * wave - 12 * np.maximum(0, np.cos(6.283 * rings))**6
    value -= 27 * (np.mod(y * 10, 1) < .004)
    # The end face crosses the boards. Growth rings continue as arcs across the edge.
    edge = y > .88
    cycle = np.mod(x[edge] * 8.6, 1)
    radius = np.hypot(cycle - .3, (y[edge] - .86) * 10)
    value[edge] = 7 * np.sin(radius * 96) - 10 + 4 * grain[edge] - 25 * (cycle < .004)
    cuts = Image.new('L', (n, n))
    draw = ImageDraw.Draw(cuts)
    for _ in range(365):
        start = rng.uniform(.08, .93, 2) * n
        end = start + rng.normal(size=2) * [132, 49]
        draw.line([tuple(start), tuple(end)], int(rng.integers(4, 32)), int(rng.integers(1, 4)))
    draw.arc((3020, 2165, 3360, 2505), 16, 272, 18, width=8)
    wear = np.asarray(cuts)
    value -= wear
    value += 4 * rng.standard_normal(value.shape, dtype='f')
    _map(material, directory, 'oak', 'diffuseColor',
         np.array([184, 133, 88], dtype='f') + value[..., None])
    _map(material, directory, 'oak', 'roughness', 118 + 7 * grain + 9 * fiber + wear)
    _relief(material, directory, 'oak', .18 * value)


def wood_coordinates(prim):
    """Map each board along its own length. Only sawn ends sample the end grain."""
    boards = _corners(prim).reshape(-1, 12, 3, 3)
    uv = np.empty((*boards.shape[:3], 2))
    for i, tri in enumerate(boards):
        points = tri.reshape(-1, 3)
        thin, wide, long = np.argsort(np.ptp(points, axis=0))
        local = tri - (points.min(0) + points.max(0)) / 2
        normal = np.argmin(np.ptp(tri, axis=1), axis=1)[:, None]
        u = np.where(normal == long, local[..., wide] / .82, local[..., long] / .95)
        v = np.where(normal == long, .06 + local[..., thin] / .95,
                     np.where(normal == wide, .29 + local[..., thin] / .95, .56 + local[..., wide] / .95))
        uv[i] = np.stack((u + .5 + .37*i, v), -1)
    _coords(prim, uv)


def _relief(material, directory, name, height):
    dv, du = np.gradient(height)
    normal = np.stack((128-du, 128+dv, np.full_like(du, 255)), -1)
    _map(material, directory, name, 'normal', normal)


def _round_sides(prim, barrel=False):
    """Sharp cap junctions with continuous radial normals on the turned wall."""
    tri = _corners(prim)
    x, y, z = tri.transpose(2, 0, 1)
    cap = np.ptp(z, axis=1) < 1e-6
    normals = tri.copy()
    normals[~cap, :, 2] = 0
    normals[cap, :, :2] = 0
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    mesh = UsdGeom.Mesh(prim)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.reshape(-1, 3)))
    if barrel:
        u = np.arctan2(x, -y) / (2*np.pi) + .5
        seam = (np.ptp(u, axis=1) > .5)[:, None]
        u[seam & (u < .5)] += 1
        v = .5 + .98 * z / np.ptp(z)
        v[cap] = .996
        _coords(prim, np.stack((u, v), -1))


def tool(stage, palette, directory):
    for name in ('pump_shaft', 'pump_base', 'hose_stand_post', 'pump_barrel'):
        _round_sides(stage.GetPrimAtPath(f'/World/{name}/Geometry'), name == 'pump_barrel')

    n = 2048
    rng = np.random.default_rng(171)
    y, x = np.mgrid[:n, :n].astype('f') / n
    grit = rng.standard_normal(x.shape, dtype='f')
    # A powder-coated barrel with printed pinstripes and narrow moulded collars.
    bands = np.minimum(y, 1-y)
    rgb = np.empty((n, n, 3), dtype='f')
    rgb[:] = [35, 94, 142]
    rgb[bands < .064] = [33, 44, 51]
    rgb[np.abs(bands - .057) < .003] = [13, 16, 18]
    rgb[(bands < .097) & (bands > .085)] = [211, 156, 79]
    rgb[np.abs(bands - .11) < .002] = [226, 213, 182]
    marks = (np.abs(x - .527) < .021 + .025 * ((y * 10) % 1.0 < .09))
    rgb[marks & (y > .33) & (y < .73) & (y * 40 % 1 < .084)] = [215, 209, 182]
    hair = _noise(rng, n, 1300, 22)
    _map(palette['barrel'], directory, 'pump', 'diffuseColor', rgb + (grit*3 + hair)[..., None])
    _map(palette['barrel'], directory, 'pump', 'roughness',
         78 + 4 * grit + 3 * hair + 38 * (bands < .064))
    _relief(palette['barrel'], directory, 'pump',
            2.2 * grit + np.minimum(0, 2400 * np.abs(bands-.057) - 9))

    # Contact face, long side and end strips share one local moulding atlas.
    tri = _corners(stage.GetPrimAtPath('/World/pump_handle/Geometry'))
    axis = np.argmin(np.ptp(tri, axis=1), axis=1)[:, None]
    a, b, c = tri.transpose(2, 0, 1)
    u = .5 + np.where(axis == 0, b, a) / .108
    v = np.where(axis == 2, .64 + b / .108, .155 + c / .108)
    _coords(stage.GetPrimAtPath('/World/pump_handle/Geometry'), np.stack((u, v), -1))
    face = (np.abs(x-.5) < .42) & (np.abs(y-.36) < .26)
    grooves = np.minimum(0, np.cos(2*np.pi*x*42)) * face
    seam = np.abs(y-.86) < .006
    grip = 56 + 4 * grit + grooves * 11 - 18 * seam
    _map(palette['grip'], directory, 'button', 'diffuseColor',
         grip[..., None] + np.array([-6, 0, 6], dtype='f'))
    _map(palette['grip'], directory, 'button', 'roughness',
         129 + 10 * grit + 12 * _noise(rng, n, 8, 12))
    _relief(palette['grip'], directory, 'button', 4 * grit + 130 * grooves - 11 * seam)


def finish_wear(stage, palette, folder):
    """Fibre, finger rub and polish at fixed physical scales on rigid parts."""
    rng = np.random.default_rng(208)
    n = 1024
    y, x = np.mgrid[:n, :n].astype('f') / n
    fuzz = rng.standard_normal(x.shape, dtype='f')
    cloud = _noise(rng, n, 11, 15)
    streaks = _noise(rng, n, 190, 13)
    fold = np.maximum(0, 1 - 450*np.abs(y-.145))
    # Kraft liner shows short pulp fibres and faint flutes, without long streaks.
    card = 2 * fuzz + 1.6 * _noise(rng, n, 240, 170) + 1.5 * cloud + .7 * np.sin(x * 605) - 32 * fold
    _map(palette['card'], folder, 'kraft', 'diffuseColor',
         np.array([171, 134, 96], dtype='f') + card[..., None])
    _relief(palette['card'], folder, 'kraft', card * .7)
    _map(palette['case'], folder, 'lacquer', 'roughness',
         119 + 8*cloud + 4*streaks + 3*fuzz)
    _map(palette['shell'], folder, 'porcelain', 'roughness', 88 + 7*cloud + 5*fuzz)
    _relief(palette['shell'], folder, 'porcelain', 1.1 * fuzz)
    for root in stage.GetPrimAtPath('/World').GetChildren():
        name = root.GetName()
        prim = root.GetChild('Geometry')
        if not prim:
            continue
        if name == 'surroundings_013':
            # Drawer fronts face +X with horizontal grain. Side panels run front to back.
            tri = _corners(prim)
            u, v, w = tri.transpose(2, 0, 1)
            axis = np.argmin(np.ptp(tri, axis=1), axis=1)[:, None]
            _coords(prim, np.stack((np.where(axis==1, u, v)+.5,
                                    np.where(axis==2, 1.24+u*.95, .16+w)), -1))
        elif name == 'surroundings_008':
            tri = _corners(prim)
            u, v, w = tri.transpose(2, 0, 1)
            axis = np.argmin(np.ptp(tri, axis=1), axis=1)[:, None]
            _coords(prim, np.stack((np.where(axis==0, v, u)/.408,
                                    np.where(axis==2, v-.5, (w-.0285)/.24)), -1))
        elif name == 'surroundings_004' or name.startswith('r_'):
            tri = _corners(prim)
            axis = np.argmax(np.abs(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])), axis=1)
            plane = (axis[:, None] + [1, 2]) % 3
            uv = np.take_along_axis(tri, plane[:, None, :], axis=2)
            _coords(prim, uv / (.59 if name.startswith('surroundings_') else .086))
