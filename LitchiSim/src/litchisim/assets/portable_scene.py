"""Rest geometry and prescribed rigid controls extracted from authoring tools."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def surface_normals(vertices, faces):
    points=np.asarray(vertices);tri=points[faces]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    result=np.zeros_like(points,dtype=np.float32)
    np.add.at(result,faces.ravel(),np.repeat(normal,3,axis=0))
    return result/np.maximum(np.linalg.norm(result,axis=1,keepdims=True),1e-12)


class PortableScene:
    def __init__(self, path: Path):
        from litchisim.core.asset_store import POINTER_HEADER
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"missing native scene inputs: {path}; run litchisim demo assets {path.parent.name} --fetch")
        with self.path.open('rb') as stream:
            if stream.read(42).startswith(POINTER_HEADER):
                raise ValueError(f"scene inputs are Git LFS pointers; run litchisim demo assets {path.parent.name} --fetch")
        with np.load(path, allow_pickle=False) as data:
            self.arrays = {key: data[key].copy() for key in data.files}
        self.meta = json.loads(self.arrays.pop('metadata').tobytes())
        if self.meta.get('schema') != 'litchisim.native-scene/v1' or self.meta.get('units') != 'm':
            raise ValueError('native scenes require the versioned SI input schema')
        self.fps = float(self.meta['fps'])
        self.frames = self.arrays['frames']
        self.times = np.arange(len(self.frames)) / self.fps
        self.duration = float(self.times[-1])
        self.objects = {o['name']: o for o in self.meta['objects']}
        self._rotations = {}
        for i in range(self.arrays['transforms'].shape[1]):
            matrices = self.arrays['transforms'][:, i, :3, :3]
            u, _, vh = np.linalg.svd(matrices)
            self._rotations[i] = Slerp(self.times, Rotation.from_matrix(u @ vh))
        self._parts = []
        self.pose_overrides = {}
        self._render_bindings = {}
        for name, obj in self.objects.items():
            prefix = obj.get('render_prefix')
            if prefix is None or not obj['dynamic']:
                continue
            from scipy.sparse import csr_matrix
            vertices = self.arrays[prefix+'_vertices']
            binding = csr_matrix((self.arrays[prefix+'_binding_weights'],
                                  (self.arrays[prefix+'_binding_rows'], self.arrays[prefix+'_binding_cols'])),
                                 shape=(len(vertices), len(self.mesh(name)[0])))
            if not np.allclose(np.asarray(binding.sum(axis=1)).ravel(), 1., atol=1e-5):
                raise ValueError(f'incomplete render binding: {name}')
            self._render_bindings[name] = binding

    def mesh(self, name):
        prefix = self.objects[name]['prefix']
        return self.arrays[prefix+'_vertices'], self.arrays[prefix+'_faces']

    def display_vertices(self, name, positions):
        """Transport source subdivision and shell thickness with solved nodes."""
        if name not in self._render_bindings:
            return positions
        prefix = self.objects[name]['render_prefix']
        points = self._render_bindings[name] @ positions
        offset = self.arrays[prefix+'_offset_coefficients']
        if not np.any(offset):
            return points
        frame = self.arrays[prefix+'_offset_frames']
        first = points[frame[:, 1]]-points[frame[:, 0]]
        second = points[frame[:, 2]]-points[frame[:, 0]]
        normal = np.cross(first, second)
        length = np.linalg.norm(first, axis=1, keepdims=True)
        area = np.linalg.norm(normal, axis=1, keepdims=True)
        if np.any(length < 1e-12) or np.any(area < 1e-14):
            raise ValueError(f'collapsed render binding frame: {name}')
        tangent = first/length; normal /= area
        bitangent = np.cross(normal, tangent)
        return points + tangent*offset[:, :1] + bitangent*offset[:, 1:2] + normal*offset[:, 2:3]

    def pose(self, name, time_s):
        if name in self.pose_overrides:
            return self.pose_overrides[name](time_s)
        return self.prescribed_pose(name, time_s)

    def prescribed_pose(self, name, time_s):
        """Return the extracted rigid input before task control overrides."""
        i = self.objects[name]['controller']
        time_s = float(np.clip(time_s, 0, self.duration))
        t = np.array([np.interp(time_s, self.times, self.arrays['transforms'][:, i, k, 3]) for k in range(3)])
        return t, self._rotations[i](time_s).as_quat()

    def transform(self, name, points, time_s):
        p, q = self.pose(name, time_s)
        return Rotation.from_quat(q).apply(points) + p

    def control(self, rig, bone, time_s):
        key = ['bone', rig, bone]
        i = self.meta['controls'].index(key)
        time_s = float(np.clip(time_s, 0, self.duration))
        track = self.arrays['controls'][:, i]
        position = np.array([np.interp(time_s, self.times, track[:, k, 3]) for k in range(3)])
        frame = min(int(np.searchsorted(self.times,time_s,side='right'))-1, len(track)-2)
        frame = max(frame,0)
        u, _, vh = np.linalg.svd(track[frame:frame+2, :3, :3])
        rotation = Slerp(self.times[frame:frame+2], Rotation.from_matrix(u@vh))(time_s)
        return position, rotation.as_quat()

    def register(self, frontend, *, exclude=()):
        from PIL import Image
        self._parts = []
        for name, obj in self.objects.items():
            if name in exclude:
                continue
            p = obj.get('render_prefix', obj['prefix'])
            v, f = self.arrays[p+'_vertices'], self.arrays[p+'_faces']
            ids = self.arrays[p+'_materials']
            for material_index in np.unique(ids):
                selected = np.flatnonzero(ids == material_index)
                vertex_ids = f[selected].ravel()
                material_names = obj.get('render_materials', obj['materials'])
                mat_name = material_names[min(int(material_index),len(material_names)-1)]
                material = self.meta['materials'][mat_name]
                if float(material.get('opacity',material['color'][3])) <= 1e-6:
                    continue
                kwargs = dict(color=tuple(material['color'][:3]), solid=True)
                if obj['dynamic'] or 'render_prefix' in obj:
                    kwargs['normals']=surface_normals(v,f)[vertex_ids]
                if 'texture' in material and p+'_uv' in self.arrays:
                    kwargs['texcoords'] = self.arrays[p+'_uv'][selected].reshape(-1, 2)
                    kwargs['albedo_texture'] = np.array(Image.open(self.path.parent/material['texture']).convert('RGB'))
                part = p+'_part'+str(material_index)
                add = frontend.add_deformable_mesh if obj['dynamic'] else frontend.add_mesh
                add(part, v[vertex_ids], np.arange(len(vertex_ids)).reshape(-1,3), **kwargs)
                pbr=dict(material)
                for key in ('normal_texture','roughness_texture'):
                    if key in pbr:pbr[key]=str(self.path.parent/pbr[key])
                frontend.set_source_metadata(part,{'source_object':name,'material':mat_name,'pbr':pbr})
                self._parts.append((part, name, vertex_ids))
        camera = self.meta['camera'];width,height = camera['resolution'];aperture=camera['horizontal_aperture'];lens=camera['lens']
        focal = lens*width/aperture
        frontend.add_camera('source', width=width, height=height,
                            intrinsic_matrix=np.array([[focal,0,width/2],[0,focal,height/2],[0,0,1]]),
                            horizontal_aperture=aperture, vertical_aperture=aperture*height/width,
                            focal_length=lens, clipping_range_m=(.001,100), pose_convention='opengl')

    def snapshot(self, frontend, time_s, deformations=None):
        for part, name, ids in self._parts:
            if self.objects[name]['dynamic']:
                if deformations is None or name not in deformations:
                    raise ValueError(f'missing solved surface: {name}')
                points=self.display_vertices(name,deformations[name])
                prefix=self.objects[name].get('render_prefix',self.objects[name]['prefix'])
                faces=self.arrays[prefix+'_faces']
                frontend.update_mesh(part,points[ids],normals=surface_normals(points,faces)[ids])
                frontend.update_pose(part,np.zeros(3),np.array([0.,0.,0.,1.]))
            else:
                frontend.update_pose(part, *self.pose(name, time_s))
        C = self.arrays['camera'][min(round(time_s*self.fps),len(self.times)-1)]
        frontend.update_camera_pose('source', C[:3,3], Rotation.from_matrix(C[:3,:3]).as_quat())
