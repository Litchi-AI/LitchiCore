"""OVRTX capture of fixed-topology simulated surfaces and prescribed rigid actors."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import yaml
from litchisim.engine.frontend.ovrtx import OVRTXCaptureFrontend


class NativeCapture(OVRTXCaptureFrontend):
    def __init__(self, out, fps, *, physics="Newton"):
        super().__init__(out,default_camera='source',meta={'fps':fps,'physics':physics})
        self.deformable = {};self.deformations=[];self.signals={};self.signal_samples=[]
        self.deformable_normals={};self.normal_samples=[]

    def update_scalar(self,name,value):self.signals[name]=float(value)

    def add_deformable_mesh(self,name,vertices,indices,**kwargs):
        self.add_mesh(name,vertices,indices,**kwargs)
        self.deformable[name]=np.array(vertices,dtype=np.float32)
        if kwargs.get('normals') is not None:self.deformable_normals[name]=np.asarray(kwargs['normals'],np.float32).copy()

    def update_mesh(self,name,vertices,normals=None):
        if name not in self.deformable:raise ValueError(f'unregistered deformable: {name}')
        v=np.asarray(vertices,dtype=np.float32)
        if v.shape!=self.deformable[name].shape or not np.isfinite(v).all():raise ValueError(f'invalid deformation: {name}')
        self.deformable[name]=v.copy()
        if normals is not None:
            n=np.asarray(normals,np.float32)
            if n.shape!=v.shape or not np.isfinite(n).all():raise ValueError(f'invalid normals: {name}')
            self.deformable_normals[name]=n.copy()

    def frame(self,time_s):
        super().frame(time_s)
        self.deformations.append({k:v.copy() for k,v in self.deformable.items()})
        self.signal_samples.append(dict(self.signals))
        self.normal_samples.append({k:v.copy() for k,v in self.deformable_normals.items()})

    def export_animation(self,fps):
        from pxr import Gf,Usd,UsdGeom,UsdShade
        manifest=json.loads((self.out_dir/'manifest.json').read_text())
        stage=Usd.Stage.Open(str(self.out_dir/'scene.usda'))
        stage.SetTimeCodesPerSecond(fps);stage.SetFramesPerSecond(fps)
        stage.SetStartTimeCode(0);stage.SetEndTimeCode(len(self.deformations)-1)
        for index,item in enumerate(manifest['objects']):
            prim=stage.GetPrimAtPath('/World/envs/env_0/'+item['prim_name'])
            if item['name'].startswith('tea_'):
                i=int(item['name'].split('_')[1]);visibility=UsdGeom.Imageable(prim).GetVisibilityAttr()
                visibility.Set('invisible')
                for frame,row in enumerate(self.signal_samples):
                    visibility.Set('inherited' if i<row.get('tea/emitted',0) else 'invisible',frame)
            if item['name'] in self.deformable:
                mesh=UsdGeom.Mesh(stage.GetPrimAtPath(prim.GetPath().AppendChild('Geometry')))
                if item['name'] in self.deformable_normals:mesh.SetNormalsInterpolation('vertex')
                else:mesh.GetNormalsAttr().Block()
                for frame,row in enumerate(self.deformations):
                    points=row[item['name']]
                    mesh.GetPointsAttr().Set(points.tolist(),frame)
                    mesh.GetExtentAttr().Set([points.min(0).tolist(),points.max(0).tolist()],frame)
                    if item['name'] in self.deformable_normals:
                        mesh.GetNormalsAttr().Set(self.normal_samples[frame][item['name']].tolist(),frame)
            geometry=stage.GetPrimAtPath(prim.GetPath().AppendChild('Geometry'))
            material,_=UsdShade.MaterialBindingAPI(geometry).ComputeBoundMaterial()
            if material:
                shader=UsdShade.Shader(stage.GetPrimAtPath(material.GetPath().AppendChild('Surface')))
                apply_pbr(stage,material,shader,item.get('metadata',{}).get('pbr',{}),self.out_dir)
            for frame,row in enumerate(self._object_poses):
                pose=row[index]
                prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*pose[:3].tolist()),frame)
                prim.GetAttribute('xformOp:orient').Set(Gf.Quatd(float(pose[6]),Gf.Vec3d(*pose[3:6].tolist())),frame)
        for i,item in enumerate(manifest['cameras']):
            prim=stage.GetPrimAtPath('/World/envs/env_0/'+item['prim_name'])
            for frame,row in enumerate(self._camera_poses):
                pose=row[i]
                prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*pose[:3].tolist()),frame)
                prim.GetAttribute('xformOp:orient').Set(Gf.Quatd(float(pose[6]),Gf.Vec3d(*pose[3:6].tolist())),frame)
        path=self.out_dir/'episode.usdc';stage.GetRootLayer().Export(str(path));return path


def apply_pbr(stage,material,shader,pbr,directory):
    import hashlib,shutil
    from pxr import Sdf,UsdShade,Gf
    for name in ('roughness','metallic','opacity'):
        if name in pbr:shader.CreateInput(name,Sdf.ValueTypeNames.Float).Set(float(pbr[name]))
    for key,channel in (('normal_texture','normal'),('roughness_texture','roughness')):
        if key not in pbr:continue
        source=Path(pbr[key]);digest=hashlib.sha256(source.read_bytes()).hexdigest()
        dest=directory/'assets/materials'/(digest+source.suffix);dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(source,dest)
        texture=UsdShade.Shader.Define(stage,material.GetPath().AppendChild(channel+'Texture'));texture.CreateIdAttr('UsdUVTexture')
        texture.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./'+str(dest.relative_to(directory))))
        texture.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('raw')
        uv=UsdShade.Shader.Define(stage,material.GetPath().AppendChild('NativeUV'));uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');uv.CreateOutput('result',Sdf.ValueTypeNames.Float2)
        texture.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        if channel=='normal':
            texture.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2,2,2,1))
            texture.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1,-1,-1,0))
            texture.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
            shader.CreateInput('normal',Sdf.ValueTypeNames.Normal3f).ConnectToSource(texture.ConnectableAPI(),'rgb')
        else:
            texture.CreateOutput('r',Sdf.ValueTypeNames.Float)
            shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).ConnectToSource(texture.ConnectableAPI(),'r')


def main(build, default_config, argv=None, *, capture_type=NativeCapture, default_device="cuda:0",
         media_stem=None, camera_from_output=False):
    parser=argparse.ArgumentParser(description='Solve the task and render its measured surface with OVRTX.')
    parser.add_argument('--config',type=Path,default=default_config)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--duration',type=float)
    parser.add_argument('--capture-only',action='store_true')
    parser.add_argument('--width',type=int,default=960);parser.add_argument('--height',type=int,default=540)
    parser.add_argument('--samples', type=int, default=128)
    parser.add_argument('--denoise', action=argparse.BooleanOptionalAction, default=True,
                        help='use native OptiX unless --oidn-library is provided')
    parser.add_argument('--device',default=default_device)
    parser.add_argument('--render-device',help='OVRTX GPU; defaults to the simulation GPU')
    parser.add_argument('--python',type=Path);parser.add_argument('--oidn-library',type=Path)
    args=parser.parse_args(argv);out=args.out.expanduser().resolve()
    if min(args.width,args.height)<1 or args.width%2 or args.height%2 or args.samples<1:
        parser.error('resolution must be positive/even and samples must be positive')
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration<=0):
        parser.error('duration must be positive and finite')
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load(args.config.read_text());cfg['device']=args.device
    if camera_from_output:
        cfg['render']['camera'].update(width=args.width, height=args.height)
    if args.duration is not None:cfg['sim']['duration']=args.duration
    setup=build(cfg);fps=float(cfg['render']['fps']);stride=round(1/(fps*setup.dt))
    if not np.isclose(stride*setup.dt*fps,1):raise ValueError('capture FPS must divide simulation rate')
    capture=capture_type(out/'bundle',fps)
    warmup_step = setup.warmup_step or (lambda: setup.step(0.0, {}))
    for _ in range(int(setup.warmup_seconds / setup.dt)):
        warmup_step()
    setup.register(capture);setup.snapshot(capture,0);capture.frame(0)
    for step in range(round(setup.duration/setup.dt)):
        setup.step(step*setup.dt,{})
        if (step+1)%stride==0:
            setup.snapshot(capture,(step+1)*setup.dt);capture.frame((step+1)*setup.dt)
        if (step+1)%(stride*fps)==0:print('SIMULATED',round((step+1)*setup.dt,3),flush=True)
    report=setup.verify();capture.close();stage=capture.export_animation(fps)
    (out/'verification.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    if not args.capture_only:
        from litchisim.render.ovrtx.stage import environment_options, render_usd
        video=render_usd(stage,out/'render',start=0,end=len(capture.deformations)-1,fps=fps,
                         **environment_options(cfg),
                         resolution=(args.width,args.height),samples=args.samples,camera_name='camera_source',
                         light_scale=float(cfg['render'].get('light_scale',1.)),
                         device=args.render_device or (args.device if args.device.startswith('cuda:') else 'cuda:0'),
                         python=args.python, oidn_library=args.oidn_library,
                         denoise=args.denoise and args.oidn_library is None)
        if media_stem is not None:
            video = shutil.copy2(video, out / (media_stem + '.mp4'))
        print(video,flush=True)
    return report
