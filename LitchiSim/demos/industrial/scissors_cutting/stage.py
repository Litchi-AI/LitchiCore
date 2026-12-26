"""Task-local USD sink preserving the elastic sheet's changing topology."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from litchisim.engine.frontend.base import Frontend


class CuttingStage(Frontend):
    def __init__(self, path, fps, cfg, resolution):
        from pxr import Gf, Usd, UsdGeom
        self.path = Path(path)
        self.stage = Usd.Stage.CreateNew(str(path))
        self.stage.SetTimeCodesPerSecond(fps)
        self.stage.SetFramesPerSecond(fps)
        self.stage.SetInterpolationType(Usd.InterpolationTypeHeld)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.)
        self.stage.SetDefaultPrim(UsdGeom.Xform.Define(self.stage, '/World').GetPrim())
        self.assets = self.path.parent/'visual_assets'
        self.assets.mkdir(exist_ok=True)
        self.meshes, self.asset_keys, self.names = {}, {}, set()
        self.frames = 0
        for name in ('overview', 'closeup'):
            spec = cfg['render']['camera' if name == 'overview' else 'closeup']
            eye = np.asarray(spec['position'], float)
            direction = np.asarray(spec['look_target'], float)-eye
            direction /= np.linalg.norm(direction)
            right = np.cross(direction, [0, 0, 1])
            right /= np.linalg.norm(right)
            q = Rotation.from_matrix(np.column_stack((right, np.cross(right, direction), -direction))).as_quat()
            camera = UsdGeom.Camera.Define(self.stage, '/World/camera_'+name)
            camera.AddTranslateOp().Set(Gf.Vec3d(*eye.tolist()))
            camera.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(q[3]), Gf.Vec3d(*q[:3].tolist())))
            horizontal = 20.955
            vertical = horizontal*resolution[1]/resolution[0]
            camera.CreateHorizontalApertureAttr(horizontal)
            camera.CreateVerticalApertureAttr(vertical)
            camera.CreateFocalLengthAttr(vertical/(2*math.tan(math.radians(spec['vertical_fov_deg'])/2)))
            camera.CreateClippingRangeAttr(Gf.Vec2f(.005, 20))

    def add_mesh(self, name, vertices, indices, color=(.8, .8, .85), **kwargs):
        from pxr import UsdGeom, UsdShade
        from litchisim.render.ovrtx.usd import mesh_asset_key, safe_prim_name, write_mesh_asset
        vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        faces = np.ascontiguousarray(indices, dtype=np.int32)
        normals = kwargs.get('normals')
        if normals is None:
            normals = trimesh.Trimesh(vertices, faces, process=False).vertex_normals
        data = dict(vertices=vertices, faces=faces, color=np.asarray(color, np.float32),
                    normals=np.asarray(normals, np.float32), solid=kwargs.get('solid', True),
                    vertex_colors=None, texcoords=None, albedo_texture=None)
        identifier = safe_prim_name(name, self.names)
        key = mesh_asset_key(data)
        if key not in self.asset_keys:
            asset = self.assets/(identifier+'.usdc')
            write_mesh_asset(asset, identifier, data)
            self.asset_keys[key] = asset
        root = UsdGeom.Xform.Define(self.stage, '/World/'+identifier)
        root.GetPrim().GetReferences().AddReference('./visual_assets/'+self.asset_keys[key].name)
        mesh = UsdGeom.Mesh(self.stage.GetPrimAtPath(str(root.GetPath())+'/Geometry'))
        shader = UsdShade.Shader(self.stage.GetPrimAtPath(str(root.GetPath())+'/Looks/Material/Surface'))
        blade = 'scissors' in name and 'blade' in name
        shader.GetInput('metallic').Set(.85 if blade else 0.)
        shader.GetInput('roughness').Set(.23 if blade else .7 if name == 'card' else .4)
        self.meshes[name] = dict(mesh=mesh, vertices=vertices, faces=faces, dynamic=False,
                                pose=np.array([0., 0, 0, 0, 0, 0, 1]),
                                translate=root.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble),
                                orient=root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble))

    def add_deformable_mesh(self, name, vertices, indices, **kwargs):
        self.add_mesh(name, vertices, indices, **kwargs)
        self.meshes[name]['dynamic'] = True

    def update_pose(self, name, pos, quat):
        self.meshes[name]['pose'] = np.r_[pos, quat]

    def update_dynamic_mesh(self, name, vertices, indices, **kwargs):
        del kwargs
        vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        faces = np.ascontiguousarray(indices, dtype=np.int32)
        if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError('invalid physical sheet geometry')
        self.meshes[name].update(vertices=vertices, faces=faces)

    def frame(self, t):
        from pxr import Gf, UsdGeom, Vt
        del t
        frame = self.frames
        for item in self.meshes.values():
            pose = item['pose']
            item['translate'].Set(Gf.Vec3d(*pose[:3].tolist()), frame)
            item['orient'].Set(Gf.Quatd(float(pose[6]), Gf.Vec3d(*pose[3:6].tolist())), frame)
            if item['dynamic']:
                mesh, vertices, faces = item['mesh'], item['vertices'], item['faces']
                normals = np.asarray(trimesh.Trimesh(vertices, faces, process=False).vertex_normals, np.float32)
                mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices), frame)
                mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)), frame)
                mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()), frame)
                mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals), frame)
                mesh.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray([vertices.min(0), vertices.max(0)], np.float32)), frame)
        self.frames += 1

    def close(self):
        if self.frames:
            self.stage.SetStartTimeCode(0)
            self.stage.SetEndTimeCode(self.frames-1)
            self.stage.GetRootLayer().Save()


def harden_blade_normals(path):
    """Keep machined blade facets planar; leave physical geometry untouched."""
    from pxr import Usd, UsdGeom, Vt
    stage = Usd.Stage.Open(str(path))
    for prim in stage.Traverse():
        if prim.GetTypeName() != 'Mesh' or not ('scissors_' in str(prim.GetPath()) and '_blade/' in str(prim.GetPath())):
            continue
        mesh = UsdGeom.Mesh(prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32).reshape(-1, 3)
        tri = vertices[faces]
        normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.repeat(normals, 3, axis=0).astype(np.float32)))
    stage.GetRootLayer().Save()
