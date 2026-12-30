"""Export solved MPM/VBD cloth and soybean material frames directly to USD."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from litchisim.assets.portable_scene import PortableScene,surface_normals
from litchisim.render.ovrtx.native_capture import NativeCapture,apply_pbr

ROOT=Path(__file__).resolve().parents[3]


def export(output):
    from pxr import Gf,Sdf,Usd,UsdGeom,UsdShade,Vt
    output=Path(output).resolve()
    with np.load(output/'simulation.npz',allow_pickle=False) as data:
        cloth=data['cloth_positions'];grains=data['grain_positions'];quats=data['grain_quaternions'];active=data['active']
        faces=data['triangles'];fps=int(data['fps']);times=data['times']
        patches=[data['grip_left'],data['grip_right']]
        jaws=data['jaw_centres'] if 'jaw_centres' in data else None
    scene=PortableScene(ROOT/'data/runtime/granular_bag/scene.npz')
    rest,template_faces=scene.mesh('ClothBag')
    if rest.shape!=cloth.shape[1:] or not np.array_equal(template_faces,faces):
        raise ValueError('portable render template does not match the configured bag topology')
    capture=NativeCapture(output/'bundle',fps);scene.register(capture)
    for frame,time_s in enumerate(times):
        scene.snapshot(capture,float(time_s),{'ClothBag':cloth[frame]})
        for i,(side,ids) in enumerate(zip(('Left','Right'),patches)):
            centre=jaws[frame,i] if jaws is not None else cloth[frame,ids].mean(0)
            delta=centre-rest[ids].mean(0)
            for part,name,_ in scene._parts:
                # The carriage follows jaw travel, including after loss of grip.
                full=(name=='Grip'+side or name.startswith('WC_Grip'+side+'_') and
                      any(token in name for token in ('Pad_','Jaw_','JawNeck_','Bolt_','TopBand','RearArm','HorizontalSaddle')))
                lift=name.startswith('WC_Grip'+side+'_') and any(token in name for token in ('GuideCarriage','CrossSlide','CrossRail'))
                if full or lift:
                    offset=delta if full else np.array([0.,0.,delta[2]])
                    capture.update_pose(part,offset,np.array([0.,0.,0.,1.]))
        capture.frame(float(time_s))
    capture.close();stage_path=capture.export_animation(fps);stage=Usd.Stage.Open(str(stage_path))
    pack=ROOT/'data/runtime/granular_bag/soybeans.npz'
    with np.load(pack,allow_pickle=False) as data:
        vertices=data['vertices'];grain_faces=data['faces'];uv=data['uv'];meta=json.loads(data['metadata'].tobytes())
    material=UsdShade.Material.Define(stage,'/World/SoybeanSkin')
    shader=UsdShade.Shader.Define(stage,material.GetPath().AppendChild('Surface'));shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.))
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.52)
    shader.CreateOutput('surface',Sdf.ValueTypeNames.Token);material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    import hashlib,shutil
    source=pack.parent/meta['basecolor'];dest=capture.out_dir/'assets/materials'/(hashlib.sha256(source.read_bytes()).hexdigest()+'.png')
    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    texture=UsdShade.Shader.Define(stage,material.GetPath().AppendChild('BaseColor'));texture.CreateIdAttr('UsdUVTexture')
    texture.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./'+str(dest.relative_to(capture.out_dir))))
    texture.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB');texture.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
    reader=UsdShade.Shader.Define(stage,material.GetPath().AppendChild('UV'));reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    texture.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
    shader.GetInput('diffuseColor').ConnectToSource(texture.ConnectableAPI(),'rgb')
    apply_pbr(stage,material,shader,{'roughness_texture':str(pack.parent/meta['roughness']),'metallic':0.},capture.out_dir)
    instancer=UsdGeom.PointInstancer.Define(stage,'/World/Soybeans');paths=[]
    for index,v in enumerate(vertices):
        path=instancer.GetPath().AppendChild('Prototype'+str(index));mesh=UsdGeom.Mesh.Define(stage,path)
        mesh.GetPointsAttr().Set(v.tolist());mesh.GetFaceVertexCountsAttr().Set(np.full(len(grain_faces),3,np.int32))
        mesh.GetFaceVertexIndicesAttr().Set(grain_faces.ravel());mesh.GetSubdivisionSchemeAttr().Set('none')
        mesh.GetNormalsAttr().Set(surface_normals(v,grain_faces).tolist());mesh.SetNormalsInterpolation('vertex')
        st=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'faceVarying');st.Set(uv.reshape(-1,2).tolist())
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material);paths.append(path)
    instancer.GetPrototypesRel().SetTargets(paths);instancer.GetProtoIndicesAttr().Set(np.arange(grains.shape[1],dtype=np.int32)%len(vertices))
    instancer.GetIdsAttr().Set(np.arange(grains.shape[1],dtype=np.int64))
    for frame in range(len(cloth)):
        instancer.GetPositionsAttr().Set(grains[frame].tolist(),frame)
        q=quats[frame]
        instancer.GetOrientationsAttr().Set([Gf.Quath(float(a[3]),Gf.Vec3h(*a[:3].tolist())) for a in q],frame)
        instancer.GetInvisibleIdsAttr().Set(np.flatnonzero(~active[frame]).astype(np.int64),frame)
    stage.GetRootLayer().Save()
    result=dict(stage=str(stage_path),frames=len(cloth),fps=fps,physics='Newton MPM/VBD',blender_required=False,
                active_final=int(active[-1].sum()),cloth_vertices=cloth.shape[1],grain_count=grains.shape[1])
    (output/'export.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
