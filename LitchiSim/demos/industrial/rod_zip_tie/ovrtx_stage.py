"""Task-local USD capture of solved rod and strap centerlines."""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


from litchisim.assets.curves import tube_mesh


def strap_mesh(points, side, normal, width, thickness):
    """Rectangular sections centered on solver nodes, using its material frame."""
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    vertices = (points[:, None, :] + .5 * width * signs[None, :, :1] * side[:, None, :]
                + .5 * thickness * signs[None, :, 1:] * normal[:, None, :])
    faces = []
    for i in range(len(points) - 1):
        for j in range(4):
            a, b = i * 4 + j, i * 4 + (j + 1) % 4
            faces.extend(((a, b, b + 4), (a, b + 4, a + 4)))
    end = 4 * (len(points) - 1)
    faces.extend(((0, 2, 1), (0, 3, 2), (end, end + 1, end + 2),
                  (end, end + 2, end + 3)))
    # The material convention is normal = side x tangent. Reverse the section
    # winding so the rectangular solid has outward-facing surface normals.
    return vertices.reshape(-1, 3).astype(np.float32), np.asarray(faces, np.int32)[:, [0, 2, 1]]


def head_mesh(cfg):
    """Keep the authored GLB lock and aperture; replace only its flexible strap.

    glTF is Y-up. The legacy Blender import first maps Y to Z; its configured
    longitudinal mapping then puts the lock behind the strap's first node.
    Express that same mapping directly here, without importing Blender.
    """
    zcfg = cfg['zip_tie']
    scene = trimesh.load(zcfg['asset_visual'], force='scene', process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy()
        mesh.apply_transform(transform)
        cut = float(zcfg['asset_head_cut'])
        mask = np.all(mesh.vertices[mesh.faces, 1] >= cut, axis=1)
        if np.any(mask):
            part = mesh.submesh([mask], append=True, repair=False)
            part.vertices = np.column_stack((part.vertices[:, 0],
                float(zcfg['asset_head_anchor_axis']) - part.vertices[:, 1],
                -part.vertices[:, 2]))
            parts.append(part)
    if not parts:
        raise ValueError('configured zip-tie asset contains no lock-head faces')
    result = trimesh.util.concatenate(parts)
    return np.asarray(result.vertices, np.float32), np.asarray(result.faces, np.int32)


def robot_parts(path):
    """Read authored Panda visual meshes and local transforms from the URDF."""
    path = Path(path)
    result = []
    for link in ET.parse(path).getroot().findall('link'):
        for i, visual in enumerate(link.findall('visual')):
            node = visual.find('geometry/mesh')
            if node is None:
                raise ValueError('Panda visual must provide a mesh')
            asset = path.parent / node.get('filename').removeprefix('package://')
            mesh = trimesh.load(asset, force='mesh', process=False)
            local = np.eye(4)
            origin = visual.find('origin')
            if origin is not None:
                local[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                local[:3, :3] = Rotation.from_euler('xyz', np.fromstring(
                    origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            colors = np.asarray(mesh.visual.to_color().vertex_colors
                if mesh.visual.kind == 'texture' else mesh.visual.vertex_colors,
                dtype=np.float32)[:, :3] / 255
            result.append((f'{link.get("name")}_{i}', link.get('name'), local,
                           np.asarray(mesh.vertices, np.float32),
                           np.asarray(mesh.faces, np.int32), colors))
    return result


class ZipTieStage:
    def __init__(self, path, fps, resolution, cameras):
        from pxr import Gf, Usd, UsdGeom
        self.path = Path(path)
        self.stage = Usd.Stage.CreateNew(str(path))
        self.stage.SetTimeCodesPerSecond(fps)
        self.stage.SetFramesPerSecond(fps)
        self.stage.SetInterpolationType(Usd.InterpolationTypeHeld)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.)
        self.stage.SetDefaultPrim(UsdGeom.Xform.Define(self.stage, '/World').GetPrim())
        self.assets = self.path.parent / 'visual_assets'
        self.assets.mkdir(exist_ok=True)
        self.meshes, self.shared_assets, self.names = {}, {}, set()
        for name, spec in cameras.items():
            eye, target = np.asarray(spec['eye']), np.asarray(spec['target'])
            direction = target - eye
            direction /= np.linalg.norm(direction)
            right = np.cross(direction, [0, 0, 1])
            right /= np.linalg.norm(right)
            quat = Rotation.from_matrix(np.column_stack((right,
                np.cross(right, direction), -direction))).as_quat()
            camera = UsdGeom.Camera.Define(self.stage, '/World/' + name)
            camera.AddTranslateOp().Set(Gf.Vec3d(*eye.tolist()))
            camera.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
                Gf.Quatd(float(quat[3]), Gf.Vec3d(*quat[:3].tolist())))
            vertical = 20.955 * resolution[1] / resolution[0]
            camera.CreateHorizontalApertureAttr(20.955)
            camera.CreateVerticalApertureAttr(vertical)
            camera.CreateFocalLengthAttr(vertical / (2 * math.tan(
                math.radians(spec['vertical_fov_deg']) / 2)))
            camera.CreateClippingRangeAttr(Gf.Vec2f(.002, 20))

    def add(self, name, vertices, faces, color, *, dynamic=False, colors=None,
            metallic=0., roughness=.5):
        from pxr import UsdGeom, UsdShade
        from litchisim.render.ovrtx.usd import mesh_asset_key, safe_prim_name, write_mesh_asset
        data = dict(vertices=np.asarray(vertices, np.float32),
                    faces=np.asarray(faces, np.int32), color=np.asarray(color, np.float32),
                    normals=np.asarray(trimesh.Trimesh(vertices, faces,
                        process=False).vertex_normals, np.float32), solid=True,
                    vertex_colors=colors, texcoords=None, albedo_texture=None)
        identifier = safe_prim_name(name, self.names)
        key = (mesh_asset_key(data), metallic, roughness)
        if key not in self.shared_assets:
            asset = self.assets / (identifier + '.usdc')
            write_mesh_asset(asset, identifier, data)
            self.shared_assets[key] = asset
        root = UsdGeom.Xform.Define(self.stage, '/World/' + identifier)
        root.GetPrim().GetReferences().AddReference(
            './visual_assets/' + self.shared_assets[key].name)
        mesh = UsdGeom.Mesh(self.stage.GetPrimAtPath(str(root.GetPath()) + '/Geometry'))
        shader = UsdShade.Shader(self.stage.GetPrimAtPath(
            str(root.GetPath()) + '/Looks/Material/Surface'))
        shader.GetInput('metallic').Set(float(metallic))
        shader.GetInput('roughness').Set(float(roughness))
        self.meshes[name] = dict(mesh=mesh, faces=np.asarray(faces), dynamic=dynamic,
            translate=root.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble),
            orient=root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble))

    def pose(self, name, position, quaternion, frame):
        from pxr import Gf
        item = self.meshes[name]
        item['translate'].Set(Gf.Vec3d(*map(float, position)), frame)
        item['orient'].Set(Gf.Quatd(float(quaternion[3]),
            Gf.Vec3d(*map(float, quaternion[:3]))), frame)

    def deform(self, name, vertices, frame):
        from pxr import UsdGeom, Vt
        item = self.meshes[name]
        vertices = np.asarray(vertices, np.float32)
        if not item['dynamic'] or not np.isfinite(vertices).all():
            raise ValueError('invalid deformable mesh sample')
        normals = np.asarray(trimesh.Trimesh(vertices, item['faces'],
            process=False).vertex_normals, np.float32)
        item['mesh'].GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices), frame)
        item['mesh'].GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals), frame)
        item['mesh'].SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        item['mesh'].CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(
            np.array([vertices.min(0), vertices.max(0)], np.float32)), frame)

    def visible(self, name, value, frame):
        from pxr import UsdGeom
        self.meshes[name]['mesh'].CreateVisibilityAttr().Set(
            UsdGeom.Tokens.inherited if value else UsdGeom.Tokens.invisible, frame)

    def close(self, count):
        self.stage.SetStartTimeCode(0)
        self.stage.SetEndTimeCode(count - 1)
        self.stage.GetRootLayer().Save()


def workpiece_view_stage(source, destination):
    """Camera/visibility overlay; retain every recorded workpiece state.

    Panda meshes and coupling lines are visualization-only in this task. Hide
    them in the closeup so they cannot occlude the lock or strap. The overview
    keeps them visible. No mesh positions or physical poses are overridden.
    """
    from os.path import relpath
    from pxr import Gf, Usd, UsdGeom

    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'refusing to overwrite workpiece view: {destination}')
    original = Usd.Stage.Open(str(source))
    stage = Usd.Stage.CreateNew(str(destination))
    stage.GetRootLayer().subLayerPaths = [relpath(source, destination.parent)]
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    stage.SetTimeCodesPerSecond(original.GetTimeCodesPerSecond())
    stage.SetFramesPerSecond(original.GetFramesPerSecond())
    stage.SetStartTimeCode(original.GetStartTimeCode())
    stage.SetEndTimeCode(original.GetEndTimeCode())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    for prim in stage.GetPrimAtPath('/World').GetChildren():
        if prim.GetName().startswith(('arm_a_', 'arm_b_')):
            UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    eye = np.array([.34, -.35, .28])
    target = np.array([0., -.015, .105])
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    quat = Rotation.from_matrix(np.column_stack((right,
        np.cross(right, forward), -forward))).as_quat()
    camera = UsdGeom.Camera(stage.GetPrimAtPath('/World/ZipTieCloseup'))
    camera.GetPrim().GetAttribute('xformOp:translate').Set(Gf.Vec3d(*eye.tolist()))
    camera.GetPrim().GetAttribute('xformOp:orient').Set(
        Gf.Quatd(float(quat[3]), Gf.Vec3d(*quat[:3].tolist())))
    vertical = camera.GetVerticalApertureAttr().Get()
    camera.GetFocalLengthAttr().Set(vertical / (2 * math.tan(math.radians(38.) / 2)))
    stage.GetRootLayer().Save()
    return destination
