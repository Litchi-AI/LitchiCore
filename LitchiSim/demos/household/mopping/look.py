"""Window light and surface finishes for the existing mopping replay."""
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

from litchisim.render.finish import normal_map
from litchisim.render.ovrtx.film import area_light, film_camera, new_stage, vec3, write_mesh
from litchisim.render.ovrtx.solids import rounded_box, smoothstep

T = Sdf.ValueTypeNames
HOME = Path('data/runtime/sets/home_rooms/textures')


def save(path, data):
    Image.fromarray(np.uint8(np.clip(data * 255 + .5, 0, 255))).save(path, compress_level=1)
    return path


def noise(rng, shape, spacing):
    h, w = shape
    sample = rng.standard_normal((max(2, h // spacing), max(2, w // spacing)), dtype=np.float32)
    return np.asarray(Image.fromarray(sample).resize((w, h), Image.Resampling.BICUBIC))


def tiles(folder):
    """Map the 3.9 x 3.6 m floor in metres. The grout is 3 mm across."""
    h, w = 3600, 3900
    x = np.arange(w, dtype=np.float32)[None, :] - 1599.5
    y = 2199.5 - np.arange(h, dtype=np.float32)[:, None]
    rng = np.random.default_rng(83)
    fine = noise(rng, (h, w), 1)
    cloud = noise(rng, (h, w), 156) + .65 * noise(rng, (h, w), 39) + .34 * noise(rng, (h, w), 6)
    shade = rng.normal(0, .016, (9, 9)).astype('f')[(y + 1670).astype(int) // 600,
                                                        (x + 1680).astype(int) // 600]
    joint = np.minimum(abs((x + 180) % 600 - 300), abs((y + 170) % 600 - 300))
    joint += .14 * fine
    face = np.clip((joint - 1.1) / 1.2, 0, 1)
    height = .55 * np.clip((joint - .7) / 2.4, 0, 1) + .017 * fine + .035 * cloud
    albedo = (.686 + shade + .023 * cloud + .019 * fine) * face + (.445 + .05 * fine) * (1 - face)
    save(folder / 'stone.png', albedo[:, :, None] * np.array([1.035, .99, .91], 'f'))
    save(folder / 'satin.png', .345 + .041 * cloud + .042 * fine + .41 * (1 - face))
    save(folder / 'grain.png', normal_map(height))


def finish(stage, name, color, rough=.58, metal=0., normal=None):
    """Bind sRGB reflectance and raw scalar/tangent maps on the original mesh."""
    path = '/World/' + name + '/Looks/Material'
    shader = UsdShade.Shader.Get(stage, path + '/Surface')
    shader.CreateInput('metallic', T.Float).Set(metal)
    for key, value, kind, channel in [('diffuseColor', color, T.Color3f, 'rgb'),
                                      ('roughness', rough, T.Float, 'r'),
                                      ('normal', normal, T.Normal3f, 'rgb')]:
        if value is None:
            continue
        dest = shader.CreateInput(key, kind)
        if not isinstance(value, Path):
            dest.DisconnectSource()
            dest.Set(Gf.Vec3f(*value) if kind == T.Color3f else value)
            continue
        st = UsdShade.Shader.Define(stage, path + '/Texcoord')
        st.CreateIdAttr('UsdPrimvarReader_float2')
        st.CreateInput('varname', T.Token).Set('st')
        tex = UsdShade.Shader.Define(stage, path + '/' + key + 'Map')
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file', T.Asset).Set(Sdf.AssetPath(str(value.resolve())))
        tex.CreateInput('sourceColorSpace', T.Token).Set('sRGB' if key == 'diffuseColor' else 'raw')
        for coord in ('wrapS', 'wrapT'):
            tex.CreateInput(coord, T.Token).Set('repeat')
        tex.CreateInput('st', T.Float2).ConnectToSource(st.ConnectableAPI(), 'result')
        if key == 'normal':
            tex.CreateInput('scale', T.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput('bias', T.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        tex.CreateOutput(channel, T.Float if channel == 'r' else T.Float3)
        dest.ConnectToSource(tex.ConnectableAPI(), channel)


def uv(mesh, coords):
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', T.TexCoord2fArray, 'vertex')
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(coords, np.float32)))


def light_layer(path, fps):
    stage = new_stage(path, fps=fps)
    for i, x in enumerate((-.99, -.44)):
        area_light(stage, f'/World/Window{i}', (.49, .98), (x, 2.045, 1.56),
                   (x, .1, 1.56), 6450, (.90, .965, 1))
    area_light(stage, '/World/Side', (1.39, 1.76), (1.84, -.51, 1.72),
               (.34, 0, 0), 2570, (1, .945, .84))
    area_light(stage, '/World/Bounce', (2.4, 1.8), (-.44, -1.12, 1.8),
               (.42, .36, .2), 1290, (1, .965, .913))
    area_light(stage, '/World/Sky', (1.6, 1.8), (-1.18, .32, 2.32),
               (.3, .03, .04), 2050, (.82, .925, 1))
    area_light(stage, '/World/Clerestory', (1.5, .86), (.32, 1.07, 2.38),
               (-.82, 1.46, .61), 1470, (1, .893, .756))
    stage.GetRootLayer().Save()


def room_maps(folder):
    """Use installed room finishes when available. The Panda-only fetch also stands alone."""
    oak, walnut, plaster = (HOME / name / f'{name}_diff_2k.jpg' for name in
                            ('oak_veneer_01', 'walnut_veneer', 'painted_plaster_wall'))
    if all(p.is_file() for p in (oak, walnut, plaster)):
        return oak, walnut, plaster

    rng = np.random.default_rng(514)
    size = (2048, 2048)
    dust = noise(rng, size, 1)
    lime = 6.5 * dust + 5 * noise(rng, size, 5) + 6 * noise(rng, size, 120)
    plaster = save(folder / 'plaster.png', (np.array([171, 163, 160], 'f') + lime[..., None]) / 255)

    def timber(name, tone, contrast):
        # Long fibres follow the slow bend of the growth rings.
        bend = 4 * noise(rng, size, 380) + .4 * noise(rng, size, 55)
        phase = np.arange(size[1], dtype='f') * .34 + bend
        fibres = Image.fromarray(rng.standard_normal((112, 2048), dtype='f')).resize(size, Image.Resampling.BICUBIC)
        grain = (.71 * np.asarray(fibres) + .29 * dust + .62 * np.sin(phase)
                 - .46 * np.cos(phase * 2) + .41 * noise(rng, size, 78))
        return save(folder / name, (np.array(tone, 'f') + grain[..., None] * contrast) / 255)

    return timber('oak.png', (161, 126, 87), 12), timber('walnut.png', (138, 105, 81), 6), plaster


def dress(stage, folder, room):
    oak, walnut, plaster = room_maps(folder)
    tiles(folder)
    cart(stage, folder)
    textiles(stage, folder)
    shaft(stage, folder)
    crockery(stage, folder, room['tipped_mug'][0])
    daylight(stage, folder, room['window_sky'][0])
    finish(stage, 'floor', folder/'stone.png', folder/'satin.png', normal=folder/'grain.png')
    for name, (source, _, _) in room.items():
        mesh = UsdGeom.Mesh.Get(stage, '/World/' + name + '/Geometry')
        if len(source.vertices) == 8:
            # Keep flat walls and boards flat, including in grazing reflections.
            mesh.CreateNormalsAttr().Set(vec3(source.face_normals))
            mesh.SetNormalsInterpolation('uniform')
        if name.startswith(('sofa_', 'seat_', 'back_cushion')) and 'leg' not in name:
            v = source.vertices
            uv(mesh, np.c_[v[:, 0] + .42 * v[:, 1], v[:, 2] + .68 * v[:, 1]] / .61)
            finish(stage, name, folder/'linen.png', .89, normal=folder/'weave.png')
        elif name.startswith('wheel_'):
            uv(mesh, .5 + (source.vertices - source.bounds.mean(0))[:, (0, 2)] / .134)
            finish(stage, name, folder/'tyre.png', .51, normal=folder/'hub.png')
        elif name == 'rug':
            finish(stage, name, (.30, .237, .176), .92)
        elif name in ('coffee_table', 'cabinet_body') or name.startswith('cabinet_door'):
            axis = (0, 1) if name == 'coffee_table' else (1, 2)
            uv(mesh, .5 + (source.vertices[:, axis] - source.bounds.mean(0)[list(axis)]) / 1.43)
            finish(stage, name, walnut, .35)
        elif name.startswith('wall_'):
            uv(mesh, .5 + (source.vertices - source.bounds.mean(0))[:, (1 if name == 'wall_right' else 0, 2)] / 3.8)
            finish(stage, name, plaster, .82)
    hallway(stage, oak, plaster)
    runner(stage, folder, room['rug'][0])
    finish(stage, 'mop_swivel', (.31, .12, .043), .265, .58)
    finish(stage, 'robot_mount_plate', (.32, .34, .36), .27, .78)


def wet_floor(stage, bundle, folder, frames):
    """Shade the recorded film on the same millimetre grid as the dry stone."""
    path = '/World/surface_liquid/Looks/Material'
    surface = UsdShade.Shader.Get(stage, path + '/Surface')
    surface.GetInput('opacityThreshold').Set(.002)
    base = UsdShade.Shader.Get(stage, path + '/Albedo').GetInput('file').GetAttr()
    base.Clear()
    finish(stage, 'surface_liquid', None, folder/f'wet{frames[0]}.png', normal=folder/f'slope{frames[0]}.png')
    gloss = UsdShade.Shader.Get(stage, path + '/roughnessMap').GetInput('file')
    slopes = UsdShade.Shader.Get(stage, path + '/normalMap').GetInput('file')
    fields = np.load(bundle.parent / 'surface_states.npz')
    depth, mass = fields['depth_m'], fields['pigment_kg_m2']
    points = np.asarray(UsdGeom.Mesh.Get(stage, '/World/surface_liquid/Geometry').GetPointsAttr().Get())
    # PNG rows go down. USD v and the film's +y axis go up.
    left, bottom = np.rint(1000 * (points[0, :2] - [-1.6, -1.4])).astype(int)
    right, top = np.rint(1000 * (points[2, :2] - [-1.6, -1.4])).astype(int)
    crop = (left, 3600 - top, right, 3600 - bottom)
    stone, satin, grain = [np.asarray(Image.open(folder/f'{name}.png').crop(crop), 'f') / 255
                           for name in ('stone', 'satin', 'grain')]

    def sample(field):
        return np.asarray(Image.fromarray(field[::-1]).resize((right-left, top-bottom), Image.Resampling.BILINEAR))

    for i, frame in enumerate(frames):
        h, pigment = sample(depth[frame]), sample(mass[frame])
        coverage = -np.expm1(-h / .000105)
        color = stone * np.exp(-pigment[..., None] * np.array([44., 109., 198.], 'f'))
        normal = normal_map(h, .001)
        rough = satin * (1 - coverage) + .074 * coverage
        normal = grain + (normal - grain) * coverage[..., None]
        for attr, label, values in [(base, 'spill', np.dstack([color, coverage])),
                                    (gloss, 'wet', rough), (slopes, 'slope', normal)]:
            attr.Set(Sdf.AssetPath(str(save(folder / f'{label}{frame}.png', values))), i)


def pad(stage, folder, count):
    """Wrap a stationary weave around the edge. Colour comes from the recorded pad cells."""
    rng = np.random.default_rng(215)
    root = '/World/mop_cloth'
    mesh = UsdGeom.Mesh.Get(stage, root + '/Geometry')
    v = np.array(mesh.GetPointsAttr().Get())
    size = np.ptp(v, axis=0)
    apron = 2 * size[2]
    span = size[:2] + apron
    uv(mesh, .5 + v[:, :2] * (1 + 2 * (size[2] - v[:, 2:]) / size[:2]) / span)
    w, h = np.rint(span * 3000).astype(int)
    y, x = np.mgrid[:h, :w].astype('f') / 3
    tufts = .65 * noise(rng, x.shape, 2) + .28 * noise(rng, x.shape, 4) + .3 * noise(rng, x.shape, 1)
    stripes = smoothstep(4.2 - abs(abs(x - w / 6) - 22) + tufts)
    pile = (1 + .16 * tufts[..., None]) * (np.array([.98, .974, .94], 'f') -
                                           stripes[..., None] * np.array([.36, .16, .03], 'f'))
    finish(stage, 'mop_cloth', None, .91, normal=save(folder/'loops.png', normal_map(tufts, strength=.96)))
    file = UsdShade.Shader.Get(stage, root + '/Looks/Material/Albedo').GetInput('file').GetAttr()
    grid = tuple(stage.GetPrimAtPath(root + '/Looks/Material').GetCustomDataByKey('padGrid'))
    # Bundle row zero is the negative local y edge. Extend the outermost cell down the sides.
    paths = [file.Get(i).resolvedPath for i in range(count)]
    # The unanimated asset is the clean pad even for a mid-stroke preview.
    def cells(path):
        with Image.open(path) as image:
            return np.asarray(image.resize(grid, Image.Resampling.BOX), 'f')[::-1]

    clean = cells(file.Get().resolvedPath)
    lookup = {}
    for i, path in enumerate(paths):
        if path not in lookup:
            tint = np.pad(cells(path) / clean, ((1, 1), (1, 1), (0, 0)), mode='edge')
            tint = Image.fromarray(np.uint8(np.clip(tint * 244, 0, 255))).resize((w, h), Image.Resampling.BILINEAR)
            lookup[path] = save(folder / f'pad{i}.png', pile * np.asarray(tint, 'f') / 244)
        file.Set(Sdf.AssetPath(str(lookup[path])), i)

    plate = UsdGeom.Mesh.Get(stage, '/World/mop_backing/Geometry')
    v = np.array(plate.GetPointsAttr().Get())
    uv(plate, .5 + v[:, :2] / np.ptp(v[:, :2], axis=0))
    y, x = np.mgrid[-150:150:.25, -55:55:.25].astype('f')
    d = np.minimum(55 - abs(x), 150 - abs(y))
    inset = smoothstep((d - 5.5) * 2)
    ridge = smoothstep((d - 9) * 2) - smoothstep((d - 10) * 2)
    grip = smoothstep(1.55 - abs((x + 3.2) % 6.4 - 3.2)) * smoothstep(abs(y) - 106) * smoothstep(d-13)
    noise_map = noise(rng, x.shape, 2)
    relief = .56 * inset - .2 * ridge + .17 * grip + .003 * noise_map
    color = np.array([.094, .158, .177], 'f') + inset[..., None] * np.array([-.025, .315, .334], 'f')
    color += (.012 * noise_map - .047 * grip + .112 * ridge)[..., None]
    finish(stage, 'mop_backing', save(folder/'shell.png', color), .34,
           normal=save(folder/'ribs.png', normal_map(relief, .25)))


def hallway(stage, oak, plaster):
    """Return wall and shallow oak shelves along the open end of the original room."""
    def board(name, xyz, size, color, rough=.5, radius=.002):
        path = '/World/Hall/' + name
        part = rounded_box(size, xyz, radius)
        scale = max(size) + .04
        write_mesh(stage, path + '/Geometry', part.v, part.f, part.n, .5 + (part.v - xyz)[:, 1:] / scale
                   if name == 'Plaster' else .5 + (part.uv - part.uv.mean(0)) / (scale + 1.15))
        mat = UsdShade.Material.Define(stage, path + '/Looks/Material')
        shader = UsdShade.Shader.Define(stage, path + '/Looks/Material/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path + '/Geometry')).Bind(mat)
        finish(stage, 'Hall/' + name, color, rough)

    board('Plaster', (-1.64, .4, 1.3), (.08, 3.6, 2.6), plaster, .81)
    # Stop at the existing back skirting. Fit the boards between the
    # jambs and the folios between the back panel and their paper labels.
    board('Skirting', (-1.58, .38125, .05525), (.04, 3.5625, .1105), (.60, .565, .48))
    board('Rail', (-1.577, .38125, .1165), (.046, 3.5625, .012), (.62, .59, .56))
    for i, y in enumerate((-.48, .54)):
        board(f'Jamb{i}', (-1.43675, y, .40525), (.2345, .038, .8105), oak)
    board('Back', (-1.561, .03, .4665), (.021, .982, .688), oak)
    board('Kick', (-1.49, .03, .06125), (.08, .98, .1225), (.085, .048, .022))
    for i, z in enumerate((.14, .484)):
        board(f'Shelf{i}', (-1.43075, .03, z), (.2395, .982, .035), oak, .36)
    board('Shelf2', (-1.454, .03, .828), (.286, 1.05, .035), oak, .36)
    for i, (y, z, color) in enumerate([(-.3, .23, (.13,.2,.16)),(-.22,.214,(.65,.59,.47)),
                                       (-.15,.187,(.28,.12,.055)),(.32,.26,(.235,.26,.22))]):
        board(f'Folio{i}', (-1.45375, y, .5015 + z/2), (.1935, .06, z), color)
        board(f'Label{i}', (-1.3555, y, .548), (.003, .051, .029), (.71, .64, .48))


def runner(stage, folder, rug):
    rng = np.random.default_rng(13)
    uv(UsdGeom.Mesh.Get(stage, '/World/rug/Geometry'), .5 + (rug.vertices[:, :2] - [-.04, .91]) / [1.85, .82])
    y, x = np.mgrid[0:820, 0:1850].astype('f')
    d = np.minimum(410 - abs(410-y), 925 - abs(925-x))
    wool = noise(rng, x.shape, 2) + .65 * noise(rng, x.shape, 1) + .63 * np.cos(2.3 * y)
    stripe = ((d < 40) & (d > 24)) | ((d < 53) & (d > 50)) | (d < 5)
    cloth = (.574 + .057 * wool - .228 * stripe)[..., None] * np.array([1.08, .94, .79], 'f')
    finish(stage, 'rug', save(folder/'rug.png', cloth), .96,
           normal=save(folder/'wool.png', normal_map(wool, strength=.34)))


def textiles(stage, folder):
    rng = np.random.default_rng(955)
    y, x = np.mgrid[:1024, :1024].astype('f')
    yarn = np.cos(2.2 * x) * np.sin(2.7 * y) + .68 * noise(rng, x.shape, 1)
    dye = .538 + .011 * noise(rng, x.shape, 64) + .055 * yarn
    save(folder/'linen.png', dye[..., None] * np.array([.775, .937, .876], 'f'))
    save(folder/'weave.png', normal_map(yarn, strength=.23, wrap=True))
    r = np.hypot(x-511.5, y-511.5) / 512
    rim = smoothstep((.567-r)*45)
    shoulder = smoothstep((.71-r)*40) - smoothstep((.67-r)*40)
    hub = smoothstep((.18-r)*95)
    rubber = .174 + .19 * rim + .21 * hub - .076 * shoulder + .014 * noise(rng, x.shape, 2)
    save(folder/'tyre.png', rubber[..., None] * np.array([.914, .983, 1.], 'f'))
    save(folder/'hub.png', normal_map(11 * rim + 8 * hub - 4 * shoulder))


def shaft(stage, folder):
    rng = np.random.default_rng(43)
    for name, grip in [('mop_grip', True), ('mop_handle', False)]:
        mesh = UsdGeom.Mesh.Get(stage, '/World/' + name + '/Geometry')
        v = np.asarray(mesh.GetPointsAttr().Get())
        uv(mesh, .5 + (v[:, (0, 2)] - (v.min(0) + v.max(0))[[0, 2]] / 2) / [.024, .227])
        y, x = np.mgrid[:1024, :128].astype('f')
        scratch = noise(rng, x.shape, 1) * .03 + noise(rng, x.shape, 22) * .033
        if grip:
            relief = .88 * np.cos(y * .52) + scratch
            finish(stage, name, (.021, .074, .079), .61, normal=save(folder/'grip.png', normal_map(relief)))
        else:
            bands = rng.normal(0, .043, (1024, 1))
            finish(stage, name, (.55, .59, .62), save(folder/'brush.png', .244 + bands + scratch), .89)


def cart(stage, folder):
    """Keep the Panda's vertex colour regions and split dark elastomer from satin shell paint."""
    for prim in stage.GetPrimAtPath('/World').GetChildren():
        name = prim.GetName()
        if not name.startswith('panda_'):
            continue
        mesh = UsdGeom.Mesh.Get(stage, prim.GetPath().AppendChild('Geometry'))
        colors = mesh.GetPrim().GetAttribute('primvars:displayColor')
        rgb = np.asarray(colors.Get())
        light = smoothstep((rgb.mean(axis=1) - .49) / .365)
        colors.Set(vec3(rgb * (.066 + .72 * light[:, None])))
        finish(stage, name, None, .36, .48 if 'link7_' in name or 'link0_' in name else .04)
    mesh = UsdGeom.Mesh.Get(stage, '/World/mobile_base/Geometry')
    points = np.array(mesh.GetPointsAttr().Get())
    # Map distance around the four faces and height along the painted shell.
    ext = np.ptp(points, axis=0)
    xyz = (points - points.min(axis=0)) / ext
    uv(mesh, np.c_[.05 + .9 * (.65 * xyz[:, 0] + .35 * xyz[:, 1]), xyz[:, 2]])
    y, x = np.mgrid[0:640, 0:1280].astype('f')
    rng = np.random.default_rng(54)
    lip = (abs(y-94) < 3) | (abs(y-506) < 4)
    vents = (abs(y-352) < 61) & (abs(x-472) < 165) & (x % 22 < 9)
    bead = .8 * (abs(y-103) < 2) + .28 * (abs(y-498) < 8)
    paint = .34 + .01 * noise(rng, x.shape, 1) + .009 * noise(rng, x.shape, 21)
    rgb = paint[..., None] * np.array([.77,.923,1.], 'f') * (1 - .73 * (lip | vents)[..., None])
    rgb += bead[..., None] * np.array([.23,.23,.21])
    finish(stage, 'mobile_base', save(folder/'case.png', rgb), .385, .22,
           save(folder/'slots.png', normal_map(bead - 2 * (vents | lip))))


def crockery(stage, folder, mug):
    x, _, z = mug.vertices.T
    uv(UsdGeom.Mesh.Get(stage, '/World/tipped_mug/Geometry'),
       .01 + .98 * np.column_stack(((x - x.min()) / np.ptp(x), (z - z.min()) / np.ptp(z))))
    y, x = np.mgrid[:512, :640].astype('f')
    rng = np.random.default_rng(94)
    firing = noise(rng, x.shape, 3)
    glaze = smoothstep(119 - x + 2 * np.sin(y * .071) + firing) + smoothstep(x - 605)
    glaze += smoothstep(3 - abs(x - 146))
    rgb = np.array([.62,.263,.136], 'f') + glaze[..., None] * np.array([.28,.567,.583], 'f')
    rgb += (.014 * firing + .02 * noise(rng, x.shape, 39) - .2 * (firing > 2.29))[..., None]
    finish(stage, 'tipped_mug', save(folder/'glaze.png', rgb), .207)
    finish(stage, 'mug_handle', (.34, .062, .022), .18)


def daylight(stage, folder, pane):
    hdr = HOME.parent / 'hdri/residential_garden_2k.hdr'
    try:
        import cv2
    except ImportError:
        cv2 = None
    if hdr.is_file() and cv2 is not None:
        photo = cv2.imread(str(hdr), cv2.IMREAD_UNCHANGED)
        garden = cv2.GaussianBlur(photo[391:645, 36:312, ::-1], (0, 0), 3)
        color = (garden / (garden + .19)) ** .54
    else:
        # Diffuse light from a garden path and hedge through frosted glass.
        from PIL import ImageFilter

        rng = np.random.default_rng(19)
        y, x = np.mgrid[0:512, 0:512].astype('f') / 512
        canopy = noise(rng, x.shape, 62) + .44 * noise(rng, x.shape, 11)
        path = .84 - .32 * x + .014 * np.sin(5 * x)
        lawn = np.where((y < path)[..., None], [95., 103., 61.], [157., 160., 102.])
        garden = np.where((y < .35 + .085 * canopy)[..., None], [186., 191., 199.], lawn)
        garden = np.where((abs(y - path) < .068)[..., None], [196., 184., 161.], garden)
        garden += canopy[..., None] * 14
        glass = Image.fromarray(np.uint8(np.clip(garden, 0, 255))).filter(ImageFilter.GaussianBlur(9))
        color = np.asarray(glass, 'f') / 255
    uv(UsdGeom.Mesh.Get(stage, '/World/window_sky/Geometry'),
       .5 + (pane.vertices[:, (0, 2)] - [-.75, 1.55]) / [1.20, 1.1])
    finish(stage, 'window_sky', save(folder/'garden.png', color), .23)
    path = '/World/window_sky/Looks/Material/'
    surface = UsdShade.Shader.Get(stage, path + 'Surface')
    image = UsdShade.Shader.Get(stage, path + 'diffuseColorMap')
    surface.CreateInput('emissiveColor', T.Color3f).ConnectToSource(image.ConnectableAPI(), 'rgb')


def photograph(stage, times):
    # Full-frame optics, fixed cameras and cuts at lane transitions.
    wide = ((1.51, -2.12, 1.13), (.18, .02, .414), 31.5, 4.6)
    reflection = ((1.18, -1.08, .77), (.58, -.125, .032), 40., 4.9)
    high = ((.85, -1.2, 1.11), (.56, .155, .015), 55., 7.)
    detail = ((.865, -.892, .334), (.584, -.036, .012), 39., 3.8)
    low = ((1.26, -1.04, .405), (.555, 0, .034), 39., 4.5)
    angles = [wide, reflection, high, detail, wide, low, high]
    shots = [angles[i] for i in np.searchsorted([4, 8.6, 14.72, 18.48, 24.52, 29], times, side='right')]
    eye, target, lens, stop = zip(*shots)
    film_camera(stage, '/World/ReleaseCamera', eye, target, (.55, 0, .034), lens, stop)


def texture_pages(source, start, end):
    """Keep changing film maps resident during each shot at native texel density."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(source))
    # OVRTX 0.4 can stall on repeated file changes. A padded atlas preserves
    # the spatial samples, with the active tile selected at each USD time.
    border = 8
    page_size = 156
    target = source.with_name(f'frames_{start:04d}_{end:04d}.usdc')
    for name, maps in [('surface_liquid', ('Albedo', 'roughnessMap', 'normalMap')),
                       ('mop_cloth', ('Albedo', 'normalMap'))]:
        root = '/World/' + name
        uv_attr = stage.GetAttributeAtPath(root + '/Geometry.primvars:st')
        uv0 = np.array(uv_attr.Get())
        for channel in maps:
            attr = stage.GetAttributeAtPath(root + '/Looks/Material/' + channel + '.inputs:file')
            paths = [attr.Get(i).resolvedPath for i in range(start, end + 1)]
            attr.Clear()
            for offset in range(0, len(paths), page_size):
                tiles = paths[offset:offset + page_size]
                cols = int(np.ceil(np.sqrt(len(tiles))))
                rows = (len(tiles) + cols - 1) // cols
                with Image.open(tiles[0]) as first:
                    width, height = first.size
                    dx, dy = width + 2 * border, height + 2 * border
                    sheet = Image.new(first.mode, (cols * dx, rows * dy))
                for j, path in enumerate(tiles):
                    x, y = j % cols * dx, j // cols * dy
                    with Image.open(path) as tile:
                        padding = [(border, border)] * 2 + [(0, 0)] * (len(tile.getbands()) > 1)
                        sheet.paste(Image.fromarray(np.pad(np.asarray(tile), padding, mode='edge')), (x, y))
                    if channel == 'Albedo':
                        origin = [x + border, sheet.height - y - height - border]
                        coords = (uv0 * [width, height] + origin) / sheet.size
                        uv_attr.Set(Vt.Vec2fArray.FromNumpy(coords.astype('f')), start + offset + j)
                texture = target.with_name(f'{target.stem}_{name}_{channel}_{offset}.png')
                sheet.save(texture, compress_level=1)
                attr.Set(Sdf.AssetPath(str(texture)), start + offset)
    stage.GetRootLayer().Export(str(target))
    return target
