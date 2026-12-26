"""Convert an external NVIDIA People character and clips into a numeric pack.

Run explicitly; discovery and scene construction never fetch external assets.
The original character/animation content remains subject to its source terms.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ..model import SMPL_TO_WORLD as C

PARENTS = np.array((-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19))
TARGET = ('Hip', 'L_Thigh', 'R_Thigh', 'Waist', 'L_Calf', 'R_Calf',
          'Spine01', 'L_Foot', 'R_Foot', 'Spine02', 'L_ToeBase', 'R_ToeBase',
          'NeckTwist01', 'L_Clavicle', 'R_Clavicle', 'Head', 'L_Upperarm',
          'R_Upperarm', 'L_Forearm', 'R_Forearm', 'L_Hand', 'R_Hand')
SOURCE = ('Pelvis', 'L_UpLeg', 'R_UpLeg', 'Spine1', 'L_LoLeg', 'R_LoLeg',
          'Spine2', 'L_Ankle', 'R_Ankle', 'Chest', 'L_Ball', 'R_Ball',
          'Neck1', 'L_Clavicle', 'R_Clavicle', 'Head', 'L_UpArm', 'R_UpArm',
          'L_LoArm', 'R_LoArm', 'L_Wrist', 'R_Wrist')


def _skeleton(stage):
    from pxr import UsdSkel
    return next(UsdSkel.Skeleton(p) for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton))


def _index(names, wanted):
    leaves = [str(n).split('/')[-1] for n in names]
    return np.array([leaves.index(n) for n in wanted])


def prepare(character, biped, animations, texture, out):
    from pxr import Usd, UsdGeom, UsdSkel, UsdShade
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(str(character))
    if str(UsdGeom.GetStageUpAxis(stage)) != 'Z' or UsdGeom.GetStageMetersPerUnit(stage) != 1.:
        raise ValueError('this adapter requires a metre-scale Z-up People character')
    target = _skeleton(stage)
    names = list(target.GetJointsAttr().Get())
    canonical = _index(names, TARGET)
    bind = np.asarray(target.GetBindTransformsAttr().Get()).transpose(0, 2, 1)
    joints = bind[canonical, :3, 3]
    origin = joints[0].copy()
    joints = joints-origin
    # Helper, facial and finger bones follow the nearest simulated ancestor.
    # Their rest detail is preserved; independent facial/finger motion is not.
    inverse = {int(n): i for i, n in enumerate(canonical)}
    paths = {str(n): i for i, n in enumerate(names)}
    ancestor = []
    for name in names:
        path = str(name)
        while path in paths and paths[path] not in inverse:
            path = path.rpartition('/')[0]
        ancestor.append(inverse.get(paths.get(path, -1), 0))
    vertices, normals, uvs, weights, ends, part_names, tints = [], [], [], [], [], [], []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        if set(mesh.GetFaceVertexCountsAttr().Get()) != {3}:
            raise ValueError('character meshes must be triangulated')
        points = np.asarray(mesh.GetPointsAttr().Get())
        if not np.allclose(np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim)), np.eye(4)):
            raise ValueError('character mesh transforms must be baked')
        binding = UsdSkel.BindingAPI(prim)
        ids = np.asarray(binding.GetJointIndicesPrimvar().ComputeFlattened()).reshape(len(points), -1)
        values = np.asarray(binding.GetJointWeightsPrimvar().ComputeFlattened()).reshape(ids.shape)
        dense = np.zeros((len(points), 22), dtype=np.float32)
        for k in range(ids.shape[1]):
            np.add.at(dense, (np.arange(len(points)), np.asarray(ancestor)[ids[:, k]]), values[:, k])
        if not np.allclose(dense.sum(1), 1., atol=2e-4):
            raise ValueError('invalid character skin weights')
        uv = UsdGeom.PrimvarsAPI(prim).GetPrimvar('st0')
        uv_values = np.asarray(uv.ComputeFlattened())
        uv_values = uv_values if uv.GetInterpolation() == 'faceVarying' else uv_values[faces]
        normal = np.asarray(mesh.GetNormalsAttr().Get())
        if mesh.GetNormalsInterpolation() != 'faceVarying':
            normal = normal[faces]
        if normal.shape != (len(faces), 3):
            raise ValueError('character must supply corner or vertex normals')
        vertices.append(points[faces]-origin)
        normals.append(normal)
        uvs.append(uv_values)
        weights.append(dense[faces])
        ends.append(sum(len(v) for v in vertices))
        part_names.append(prim.GetName())
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        tint = np.ones(3)
        for child in material.GetPrim().GetChildren():
            if child.IsA(UsdShade.Shader):
                value = UsdShade.Shader(child).GetInput('diffuse_tint').Get()
                if value is not None:
                    tint = np.asarray(value)
        tints.append(tint)
    arrays = dict(vertices=np.concatenate(vertices), normals=np.concatenate(normals),
                  texcoords=np.concatenate(uvs), weights=np.concatenate(weights),
                  joints=joints, parents=PARENTS, part_ends=np.array(ends),
                  part_names=np.array(part_names), part_tints=np.array(tints))
    source_stage = Usd.Stage.Open(str(biped))
    source = _skeleton(source_stage)
    source_ids = _index(source.GetJointsAttr().Get(), SOURCE)
    source_bind = np.asarray(source.GetBindTransformsAttr().Get()).transpose(0, 2, 1)[source_ids]
    source_points = source_bind[:, :3, 3] @ C.T
    alignment = np.tile(np.eye(3), (22, 1, 1))
    # Align the two rigs' authored rest-pose limb directions, including A/T pose differences.
    children = {1:4, 2:5, 4:7, 5:8, 7:10, 8:11, 13:16, 14:17, 16:18, 17:19, 18:20, 19:21}
    for parent, child in children.items():
        a = source_points[child]-source_points[parent]
        b = joints[child]-joints[parent]
        alignment[parent] = Rotation.align_vectors([a/np.linalg.norm(a)], [b/np.linalg.norm(b)])[0].as_matrix()
    for key, path in animations.items():
        clip_stage = Usd.Stage.Open(str(path))
        anim = next(UsdSkel.Animation(p) for p in clip_stage.Traverse() if p.IsA(UsdSkel.Animation))
        clip_names = [str(n) for n in anim.GetJointsAttr().Get()]
        clip_ids = _index(clip_names, SOURCE)
        path_indices = {name:i for i, name in enumerate(clip_names)}
        parents = [path_indices.get(name.rpartition('/')[0], -1) for name in clip_names]
        start, end = int(clip_stage.GetStartTimeCode()), int(clip_stage.GetEndTimeCode())
        poses, bob = [], []
        for frame in range(start, end+1):
            r = Rotation.from_quat([(*q.GetImaginary(), q.GetReal())
                                   for q in anim.GetRotationsAttr().Get(frame)]).as_matrix()
            p = np.asarray(anim.GetTranslationsAttr().Get(frame), dtype=float)
            for j, parent in enumerate(parents):
                if parent >= 0:
                    p[j] = p[parent]+r[parent] @ p[j]
                    r[j] = r[parent] @ r[j]
            world = C @ r[clip_ids] @ source_bind[:, :3, :3].transpose(0, 2, 1) @ C.T @ alignment
            q = np.zeros(69)
            q[3:6] = Rotation.from_matrix(world[0]).as_euler('XYZ')
            for j in range(1, 22):
                local = C.T @ world[PARENTS[j]].T @ world[j] @ C
                q[6+(j-1)*3:9+(j-1)*3] = Rotation.from_matrix(local).as_euler('XYZ')
            poses.append(q)
            bob.append((C @ p[clip_ids[0]])[2])
        arrays[key+'_q'] = np.unwrap(np.asarray(poses), axis=0).astype(np.float32)
        arrays[key+'_fps'] = np.array(clip_stage.GetTimeCodesPerSecond())
        bob = np.asarray(bob)
        arrays[key+'_bob'] = (bob-bob.mean()).astype(np.float32)
    np.savez_compressed(out/'character.npz', **arrays)
    with Image.open(texture) as image:
        image.thumbnail((2048, 2048))
        image.convert('RGB').save(out/'albedo.png')
    inputs = [character, biped, texture, *animations.values()]
    (out/'PROVENANCE.json').write_text(json.dumps({
        'source': 'NVIDIA Isaac Sim 4.5 People assets',
        'documentation': 'https://docs.isaacsim.omniverse.nvidia.com/5.1.0/assets/usd_assets_props.html',
        'files': [{'name':p.name, 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs],
        'physical_body_joints':22, 'independent_fingers':False,
    }, indent=2)+'\n')
    return out/'character.npz'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--character', type=Path, required=True)
    parser.add_argument('--biped', type=Path, required=True)
    parser.add_argument('--animations', type=Path, required=True)
    parser.add_argument('--texture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    clips = {name:args.animations/(filename+'.skelanim.usd') for name, filename in (
        ('walk','stand_walk_loop_in_place'), ('idle','stand_idle_loop'), ('wave','stand_idle_wave_loop'))}
    print(prepare(args.character, args.biped, clips, args.texture, args.out))


if __name__ == '__main__':
    main()
