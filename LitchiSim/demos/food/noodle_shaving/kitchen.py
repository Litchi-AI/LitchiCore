"""Materials, light and camera of the noodle kitchen. Compose above the recorded animation."""

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
from scipy.interpolate import PchipInterpolator
from scipy.sparse import csr_matrix

from .geometry import Dough, unit
from .props import dressing, flat
from .surfaces import BENCH, SPAN, generate


ROOT = '/World/envs/env_0/'
T = Sdf.ValueTypeNames

# Mapped materials: metalness and index of refraction. A satin glaze keeps the
# lamps from bleaching the basin where the strips land.
MAPPED = dict(worktop=(0., 1.45), paddle=(0., 1.45), dough=(0., 1.4), cut_faces=(0., 1.42),
              basin=(0., 1.27), shaving_blade=(.86, 1.5), shaver_handle=(0., 1.5), Inox=(.9, 1.5),
              Glaze=(0., 1.5), Bamboo=(0., 1.45), Weave=(0., 1.45), RiceWhite=(0., 1.5))
# Plain materials: linear colour, roughness and metalness.
PLAIN = dict(Mortar=((.105, .098, .083), .9, 0.), Plaster=((.52, .49, .43), .9, 0.),
             Rail=((.50, .51, .52), .27, .92), SaltGlaze=((.060, .036, .021), .25, 0.),
             Lacquer=((.20, .022, .012), .27, 0.), Flour=((.80, .765, .69), .95, 0.),
             shaver_shank=((.34, .38, .4), .29, .86))


def _look(stage, name):
    mat = UsdShade.Material.Define(stage, '/Kitchen/Looks/' + name)
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild('Surface'))
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateOutput('surface', T.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    if name in PLAIN:
        color, roughness, metal = PLAIN[name]
        shader.CreateInput('diffuseColor', T.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('roughness', T.Float).Set(roughness)
        shader.CreateInput('metallic', T.Float).Set(metal)
        return
    metal, ior = MAPPED[name]
    shader.CreateInput('metallic', T.Float).Set(metal)
    shader.CreateInput('ior', T.Float).Set(ior)
    coords = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild('Coordinates'))
    coords.CreateIdAttr('UsdPrimvarReader_float2')
    coords.CreateInput('varname', T.Token).Set('st')
    coords.CreateOutput('result', T.Float2)
    for suffix, attr, kind in [('color', 'diffuseColor', T.Color3f),
                               ('rough', 'roughness', T.Float), ('normal', 'normal', T.Normal3f)]:
        image = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild(suffix))
        image.CreateIdAttr('UsdUVTexture')
        image.CreateInput('file', T.Asset).Set(Sdf.AssetPath(f'./{name}_{suffix}.png'))
        image.CreateInput('wrapS', T.Token).Set('repeat')
        image.CreateInput('wrapT', T.Token).Set('repeat')
        image.CreateInput('sourceColorSpace', T.Token).Set('sRGB' if suffix == 'color' else 'raw')
        image.CreateInput('st', T.Float2).ConnectToSource(coords.ConnectableAPI(), 'result')
        if suffix == 'normal':
            image.CreateInput('scale', T.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            image.CreateInput('bias', T.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        channel = 'r' if suffix == 'rough' else 'rgb'
        image.CreateOutput(channel, T.Float if channel == 'r' else T.Float3)
        shader.CreateInput(attr, kind).ConnectToSource(image.ConnectableAPI(), channel)


def _dress(stage, mesh, look, st=None, interpolation='faceVarying'):
    mat = UsdShade.Material.Get(stage, '/Kitchen/Looks/' + look)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    if st is not None:
        primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', T.TexCoord2fArray, interpolation)
        primvar.Set(st.astype('f'))


def _soft_normals(p, corner):
    """Average the facets that share a corner and meet at less than 45 degrees."""
    facet = np.repeat(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), 3, axis=0)
    share = csr_matrix((np.ones(len(corner), dtype='i'), (np.arange(len(corner)), corner)))
    a, b = (share @ share.T).nonzero()
    direction = unit(facet)
    near = (direction[a]*direction[b]).sum(axis=1) > .7
    a, b = a[near], b[near]
    return unit(np.column_stack([np.bincount(a, facet[b, i], len(corner)) for i in range(3)]))


def _furnish(stage):
    for name, model, look, st, smooth in dressing():
        mesh = UsdGeom.Mesh.Define(stage, '/Kitchen/Prep/' + name)
        mesh.CreatePointsAttr().Set(model.vertices.astype('f'))
        mesh.CreateFaceVertexCountsAttr().Set(np.full(len(model.faces), 3, dtype='i'))
        mesh.CreateFaceVertexIndicesAttr().Set(model.faces.ravel().astype('i'))
        mesh.CreateSubdivisionSchemeAttr('none')
        if smooth:
            mesh.CreateNormalsAttr().Set(_soft_normals(model.triangles, model.faces.ravel()).astype('f'))
            mesh.SetNormalsInterpolation('faceVarying')
        _dress(stage, mesh, look, st)


def _cut_surface(stage, source, dough):
    """Fix the crumb to the dough and shade across the cells. The recorded points stay as they are."""
    path = ROOT + 'cut_faces/Geometry'
    recorded = UsdGeom.Mesh.Get(source, path).GetPointsAttr()
    frames = recorded.GetTimeSamples()
    points = np.array([recorded.Get(t) for t in frames]).reshape(len(frames), -1, 3, 3)
    size = np.linalg.norm(np.cross(points[:, :, 1]-points[:, :, 0], points[:, :, 2]-points[:, :, 0]), axis=2)
    live = size > 1e-9
    # A face takes its coordinates at the instant the blade opens it.
    opened = points[live.argmax(axis=0), np.arange(points.shape[1])]
    mesh = UsdGeom.Mesh.Define(stage, path)
    _dress(stage, mesh, 'cut_faces', flat(dough.local(opened), 'cut_faces'), 'vertex')
    normals = mesh.CreateNormalsAttr()
    mesh.SetNormalsInterpolation('vertex')
    for t, p, on in zip(frames, points, live):
        shading = np.zeros((*p.shape[:2], 3), dtype='f')
        shading[..., 2] = 1.
        if on.any():
            corner = np.unique(p[on].reshape(-1, 3).round(5), axis=0, return_inverse=True)[1].ravel()
            shading[on] = _soft_normals(p[on], corner).reshape(-1, 3, 3)
        normals.Set(shading.reshape(-1, 3), t)


def _materials(stage, source, cfg):
    dough = Dough(cfg)
    for name in ('paddle', 'worktop', 'stand', 'basin', 'shaving_blade', 'shaver_shank', 'shaver_handle', 'dough'):
        path = ROOT + name + '/Geometry'
        mesh = UsdGeom.Mesh.Define(stage, path)
        model = UsdGeom.Mesh.Get(source, path)
        vertices = np.array(model.GetPointsAttr().Get(0))
        triangles = np.array(model.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        look, st, interpolation = name, None, 'vertex'
        if name == 'stand':
            look, st, interpolation = 'Inox', flat(vertices[triangles], 'Inox'), 'faceVarying'
        if name == 'worktop':
            st = (vertices[:, :2] - BENCH) / SPAN['worktop']
        if name == 'basin':
            st = .5 + (vertices[:, :2] - cfg['bowl']['center_m']) / (2*(cfg['bowl']['inner_radius_m']+.011))
        if name == 'shaving_blade':
            # Each side has two rows from the curved nose to the heel.
            row = np.repeat([.005, .995, .005, .995], len(vertices)//4)
            st = np.column_stack((row, .5 + vertices[:, 1]/.029))
        if name == 'shaver_handle':
            x, _, z = vertices.T
            st = np.column_stack((.5 + (z-.011)/.082, .5 + x/.022))
        if name == 'paddle':
            p = dough.local(vertices)[triangles]
            axis = np.abs(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])).argmax(axis=1)[:, None]
            x, y, z = p.transpose(2, 0, 1)
            u = np.where(axis == 0, y, x)/.305 + .5
            v = np.where(axis == 0, .85 + z/.2, .37 + np.where(axis == 1, z, y)/.215)
            st, interpolation = np.column_stack((u.ravel(), v.ravel())), 'faceVarying'
        if name == 'dough':
            # The outer vertex ordering is fixed, including after separation.
            x, y, z = dough.local(vertices).T
            st = np.column_stack((.5 + x/.29, .5 + np.arctan2(y, z + .008)/3.25))
        _dress(stage, mesh, look, st, interpolation)
        if name in ('stand', 'worktop'):
            # The native box shares eight corner normals across six flat planes.
            a, b, c = vertices[triangles].transpose(1, 0, 2)
            mesh.CreateNormalsAttr().Set(unit(np.cross(b-a, c-a)))
            mesh.SetNormalsInterpolation('uniform')
        if name in ('shaver_handle', 'shaver_shank'):
            # The recording has no handle normals, so it would shade as flat facets.
            mesh.CreateNormalsAttr().Set(_soft_normals(vertices[triangles], triangles.ravel()).astype('f'))
            mesh.SetNormalsInterpolation('faceVarying')
    _cut_surface(stage, source, dough)


def _view(eye, at):
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*at), Gf.Vec3d(0, 0, 1))
    return m.GetInverse()


def _light(stage, label, eye, size, power, color):
    light = stage.DefinePrim('/Kitchen/' + label, 'RectLight')
    for name, value in [('width', size[0]), ('height', size[1]), ('intensity', power)]:
        light.CreateAttribute('inputs:' + name, T.Float, custom=False).Set(value)
    light.CreateAttribute('inputs:normalize', T.Bool, custom=False).Set(False)
    light.CreateAttribute('inputs:color', T.Color3f, custom=False).Set(Gf.Vec3f(*color))
    UsdGeom.Xformable(light).MakeMatrixXform().Set(_view(eye, (.44, 0, .22)))


def _camera(stage, cfg, fps, last, resolution):
    """Start on the first cut, follow the strip down, then close in along later strokes."""
    camera = UsdGeom.Camera.Define(stage, ROOT + 'camera_source')
    width, height = resolution
    # USD apertures and focal lengths are in tenths of a stage unit.
    camera.CreateHorizontalApertureAttr(.36)
    camera.CreateVerticalApertureAttr(.36 * height / width)
    camera.CreateFocalLengthAttr(.36 / max(.88, .495 * width / height))
    camera.CreateFStopAttr(6.3)
    stroke = cfg['knife']
    cycle = sum(stroke[k] for k in ('approach_s', 'shave_s', 'follow_s', 'return_s'))
    # Strokes elapsed, target, bearing and height in degrees, and distance.
    keys = np.array([(-.2, .430, -.005, .345, 66, 27, .62),
                     (.49, .460, 0, .300, 64, 31, .68),
                     (1.06, .510, -.005, .210, 62, 37, .96),
                     (1.62, .503, -.005, .212, 60, 38, .91),
                     (2.55, .505, -.005, .211, 59, 39, .90),
                     (3.21, .529, -.005, .205, 58, 40, .97)])
    path = PchipInterpolator(stroke['start_s'] + cycle*keys[:, 0], keys[:, 1:])
    pose, focus = camera.MakeMatrixXform(), camera.CreateFocusDistanceAttr()
    for frame in range(last+1):
        x, y, z, bearing, rise, distance = path(frame/fps)
        a, e = np.radians([bearing, rise])
        at = np.array([x, y, z])
        eye = at + distance*np.array([np.cos(a)*np.cos(e), -np.sin(a)*np.cos(e), np.sin(e)])
        pose.Set(_view(eye, at), frame)
        focus.Set(float(distance - .02), frame)


def environment(recording, cfg, folder, resolution, *, source_camera=False):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'kitchen.usdc'
    stage = Usd.Stage.CreateNew(str(path))
    source = Usd.Stage.Open(str(recording))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetTimeCodesPerSecond(source.GetTimeCodesPerSecond())
    generate(folder)
    for name in (*MAPPED, *PLAIN):
        _look(stage, name)
    _furnish(stage)
    _materials(stage, source, cfg)
    for prim in source.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.GetParent().GetName().startswith('panda_'):
            continue
        mesh = UsdGeom.Mesh.Define(stage, prim.GetPath())
        color = np.array(UsdGeom.Mesh(prim).GetDisplayColorAttr().Get())
        mesh.CreateDisplayColorAttr().Set(.009 + .76*np.power(color, 3.5))
        surface = stage.OverridePrim(prim.GetParent().GetPath().AppendPath('Looks/Material/Surface'))
        surface.CreateAttribute('inputs:roughness', T.Float).Set(.36)
    # A broad window from the rear left. The stand and basin throw soft shadows toward the lens.
    _light(stage, 'Window', (-.02, .10, 1.24), (.70, .80), 8300., (.95, .97, 1.))
    _light(stage, 'WorkLight', (.95, -.95, 1.1), (1.1, .80), 700., (1., .91, .78))
    _light(stage, 'Strip', (.68, .4, .81), (.72, .20), 1000., (1., .93, .81))
    _light(stage, 'Pass', (.44, -1.3, .62), (1.4, .80), 900., (.94, .98, 1.))
    if not source_camera:
        fps = source.GetTimeCodesPerSecond()
        _camera(stage, cfg, fps, round(source.GetEndTimeCode()), resolution)
    stage.GetRootLayer().Save()
    return path
