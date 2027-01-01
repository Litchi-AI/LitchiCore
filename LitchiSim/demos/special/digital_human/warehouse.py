"""A render-only warehouse cross aisle for the captured NVIDIA People episodes."""
from collections import defaultdict
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
from scipy.ndimage import gaussian_filter1d
import trimesh

from .finishes import finish, _uv
from .scene import camera_pose

_ROOT = '/World/envs/env_0/'


def _material(stage, name, color, roughness, metal=0.):
    path = '/Aisle/Finishes/' + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metal)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat


def _dressing(stage):
    # Each group shares one finish. Fronts face +X and the loading doors
    # face -Y. There is no scenery on the camera side of the travel lane.
    materials = {
        'wall': ((.39, .42, .41), .81),
        'skirt': ((.12, .20, .22), .68),
        'door': ((.112, .175, .202), .42, .19),
        'glazing': ((.17, .275, .34), .16, .44),
        'alloy': ((.36, .39, .40), .34, .74),
        'dark': ((.032, .045, .052), .57),
        'frame': ((.037, .092, .148), .38, .38),
        'beam': ((.52, .126, .037), .45, .2),
        'guard': ((.74, .435, .054), .46, .19),
        'board': ((.32, .214, .127), .72),
        'stock': ((.38, .26, .12), .78),
        'kraft': ((.32, .192, .10), .83),
        'paper': ((.63, .636, .59), .81),
        'bin': ((.07, .14, .165), .46),
    }
    groups = defaultdict(list)

    def block(name, center, dimensions, angle=0.):
        geom = trimesh.creation.box(extents=dimensions)
        if angle:
            geom.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 1, 0]))
        geom.apply_translation(center)
        groups[name].append(geom)

    # Precast panels, contrasting kick strip, vertical joints and trunking.
    for i in range(9):
        y = -7.45 + i * 1.7
        block('wall', (-4.4, y, 3.02), (.14, 1.697, 4.16))
        block('skirt', (-4.4, y, .4675), (.14, 1.697, .945))
    block('alloy', (-4.30, -.7, .94), (.06, 15.2, .042))
    block('wall', (.34, 7.10, 2.55), (9.34, .16, 5.11))
    block('skirt', (.34, 7., .48), (9.34, .04, .97))
    for x in (-2.5, 1.3):
        block('dark', (x, 6.95, 1.88), (3.36, .06, 3.77))
        for j in range(16):
            block('door', (x, 6.90, .12 + j*.23), (3.1, .04, .225))
        for side in (-1, 1):
            block('alloy', (x + side*1.60, 6.86, 1.86), (.075, .12, 3.73))

    # A gap between runs of shelving exposes a ribbed service shutter.
    block('dark', (-4.22, .45, 1.75), (.09, 3.16, 3.51))
    for j in range(20):
        block('door', (-4.15, .45, .104 + .17*j), (.05, 2.95, .165))
    # Rubber seals and a row of narrow smoked inspection panes.
    for y in (-.46, .45, 1.36):
        block('dark', (-4.11, y, 2.229), (.03, .82, .299))
        block('alloy', (-4.089, y, 2.229), (.012, .79, .266))
        block('glazing', (-4.08, y, 2.229), (.006, .765, .246))
    block('dark', (-4.112, .45, .066), (.026, 2.95, .142))
    for y in (-.61, 1.51):
        for anchor in (-.087, .087):
            block('dark', (-4.096, y+anchor, .446), (.058, .036, .069))
        block('alloy', (-4.055, y, .446), (.024, .21, .025))
    for y in (-1.09, 1.99):
        block('alloy', (-4.11, y, 1.74), (.13, .08, 3.49))
        block('dark', (-3.79, y, .02), (.23, .23, .05))
        block('guard', (-3.79, y, .48), (.127, .127, .87))
        block('dark', (-3.79, y, .955), (.127, .127, .08))
        block('guard', (-3.79, y, 1.04), (.127, .127, .09))
    block('frame', (-4.04, .45, 3.645), (.30, 3.32, .27))
    block('dark', (-4.16, -1.27, 1.23), (.34, .19, .31))
    for j, finish_name in enumerate(('guard', 'beam')):
        block(finish_name, (-3.975, -1.27, 1.17+.115*j), (.03, .062, .062))
    block('alloy', (-4.24, -1.27, 2.7775), (.03, .03, 2.785))

    # Two-sided pallet frames. Leave a few picking slots unfilled.
    rng = np.random.default_rng(42)
    for start, count in ((-7.65, 3), (2.38, 2)):
        for i in range(count + 1):
            y = start + 2.08*i
            for x in (-3.85, -2.85):
                block('alloy', (x, y, .014), (.16, .16, .038))
                block('frame', (x, y, 2.15), (.086, .084, 4.234))
                if x == -2.85:
                    block('guard', (-2.782, y, .218), (.046, .13, .37))
                    for z in np.arange(.50, 3.9, .09):
                        block('dark', (-2.806, y, z), (.002, .016, .034))
            for j in range(4):
                block('alloy', (-3.35, y, .63+j), (.026, .038, 1.294), (-1)**j*.754)
            if i == count:
                continue
            for j, z in enumerate((.14, 1.45, 2.76)):
                for x in (-3.85, -2.85):
                    block('beam', (x, y+1.04, z), (.088, 1.996, .104))
                for k in range(2):
                    yc = y + .55 + k*.98
                    block('paper', (-2.804, yc+.22, z), (.004, .173, .058))
                    for label in (-.04, .035):
                        block('dark', (-2.800, yc+.22+label, z), (.004, .047, .032))
                    if rng.random() < .14:
                        continue
                    for offset in (-.406, 0., .406):
                        block('board', (-3.35, yc+offset, z+.10), (1.10, .076, .096))
                    for slat in range(6):
                        block('board', (-3.825+slat*.19, yc, z+.161), (.163, .93, .026))
                    base = z+.174
                    if rng.random() < .24:
                        for row in range(3):
                            block('bin', (-3.35, yc, base+.121), (.81, .79, .242))
                            block('frame', (-3.35, yc, base+.259), (.86, .84, .034))
                            block('paper', (-2.943, yc+.16, base+.145), (.004, .15, .073))
                            base += .276
                    else:
                        wide = rng.random() < .32
                        height = float(rng.uniform(.27, .45))
                        for row in range(int(rng.integers(1, 3))):
                            for dy in ([0.] if wide else [-.225, .225]):
                                mat = 'stock' if rng.random() < .62 else 'kraft'
                                block(mat, (-3.35+rng.uniform(-.045,.045), yc+dy, base+height/2),
                                      (.86, .86 if wide else .435, height))
                            base += height

    for name, items in groups.items():
        mesh = UsdGeom.Mesh.Define(stage, '/Aisle/Set/' + name)
        merged = trimesh.util.concatenate(items)
        mesh.CreatePointsAttr(np.asarray(merged.vertices, 'f'))
        mesh.CreateFaceVertexIndicesAttr(np.asarray(merged.faces.ravel(), 'i'))
        mesh.CreateFaceVertexCountsAttr([3]*len(merged.faces))
        mesh.CreateSubdivisionSchemeAttr('none')
        mat = _material(stage, name, *materials[name])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        if name == 'stock':
            _uv(mesh)
            stock = mat
    return stock


def _orient(obj, pos, target):
    xyz, q = camera_pose(pos, target)
    obj.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    obj.AddOrientOp().Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3].tolist())))


def _lighting(stage, scale):
    types = Sdf.ValueTypeNames
    for name, pos, size, power, tint in (
        ('SouthWindow', (.8, -4.8, 3.4), (2.9, 1.6), 14300., (1., .88, .75)),
        ('NorthLight', (-1.8, 2.7, 4.6), (3.7, 1.5), 13200., (.71, .855, 1.)),
        ('Overhead', (3.1, 1.8, 3.6), (1.3, 3.1), 4500., (.90, .97, 1.)),
    ):
        prim = stage.DefinePrim('/Aisle/' + name, 'RectLight')
        for attr, value in (('width', size[0]), ('height', size[1]), ('intensity', power*scale)):
            prim.CreateAttribute('inputs:' + attr, types.Float, custom=False).Set(value)
        prim.CreateAttribute('inputs:normalize', types.Bool, custom=False).Set(False)
        prim.CreateAttribute('inputs:color', types.Color3f, custom=False).Set(Gf.Vec3f(*tint))
        _orient(UsdGeom.Xformable(prim), pos, (0., -.45, .8))
    sun = stage.DefinePrim('/Aisle/Daylight', 'DistantLight')
    sun.CreateAttribute('inputs:intensity', types.Float, custom=False).Set(890.*scale)
    sun.CreateAttribute('inputs:angle', types.Float, custom=False).Set(8.)
    sun.CreateAttribute('inputs:color', types.Color3f, custom=False).Set(Gf.Vec3f(1., .868, .705))
    _orient(UsdGeom.Xformable(sun), (-1.1, -4.3, 3.9), (0., 0., 0.))
    sky = stage.DefinePrim('/Aisle/Sky', 'DomeLight')
    sky.CreateAttribute('inputs:intensity', types.Float, custom=False).Set(140.*scale)
    sky.CreateAttribute('inputs:color', types.Color3f, custom=False).Set(Gf.Vec3f(.76, .88, 1.))


def _camera(stage):
    # Derive the dolly rail from the original camera's aim. Only the
    # camera is smoothed, in seconds, independently of the playback rate.
    with_box = bool(stage.GetPrimAtPath(_ROOT + 'cardboard_box'))
    camera = UsdGeom.Camera.Get(stage, _ROOT + 'camera_source')
    position = camera.GetPrim().GetAttribute('xformOp:translate')
    orient = camera.GetPrim().GetAttribute('xformOp:orient')
    frames = position.GetTimeSamples()
    ys = [position.Get(t)[1] + (3.5 if with_box else 4.1) for t in frames]
    offset = np.array((4.4, -1.35, .58) if with_box else (2.47, -4.44, .51))
    lens = 41. if with_box else 49.
    # USD focal length and aperture are in tenths of the metre stage unit.
    camera.GetHorizontalApertureAttr().Set(.36)
    camera.GetVerticalApertureAttr().Set(.2025)
    camera.GetFocalLengthAttr().Set(lens * .01)
    camera.CreateFocusDistanceAttr(float(np.linalg.norm(offset)))
    camera.CreateFStopAttr(1.8)
    for t, y in zip(frames, gaussian_filter1d(ys, stage.GetTimeCodesPerSecond()*.23, mode='nearest')):
        center = np.array((0., y, .865 if with_box else .89))
        xyz, q = camera_pose(center + offset, center)
        position.Set(Gf.Vec3d(*xyz), t)
        orient.Set(Gf.Quatd(q[3], Gf.Vec3d(*q[:3])), t)


def compose(source: Path, folder: Path, scale=1.):
    """Write a stronger, independently removable layer beside the recording."""
    folder.mkdir(exist_ok=True)
    layer = folder / 'warehouse.usdc'
    stage = Usd.Stage.CreateNew(str(layer))
    stage.GetRootLayer().subLayerPaths = [str(source.resolve())]
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetTimeCodesPerSecond(Usd.Stage.Open(str(source)).GetTimeCodesPerSecond())
    _camera(stage)
    _lighting(stage, float(scale))
    finish(stage, folder, _ROOT, _dressing(stage))
    stage.GetRootLayer().subLayerPaths = []
    stage.GetRootLayer().Save()
    return layer
