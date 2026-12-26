"""Bounded, headless layered-scan mechanics fixture (not a robot peel policy).

Run: python -m demos.food.lychee.layered_scan --asset-dir CACHE --output RUN
CPU work prepares geometry and exports checkpoints; every physical step,
including prescribed targets, runs through Warp device kernels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.layered_fem import DeviceLayeredFEM
from litchisim.engine.backend.custom.layered_fem_mesh import RindLayer
from .layered_assets import load_layered_scan


@wp.kernel
def _drive(rest:wp.array[wp.vec3d],target:wp.array[wp.vec3d],moving:wp.array[int],
           displacement:wp.float64,tool:wp.array[wp.vec4d],tool_x:wp.float64,
           tool_y:wp.float64,tool_z:wp.float64,radius:wp.float64):
    i=wp.tid()
    target[i]=rest[i]+wp.vec3d(displacement*wp.float64(moving[i]),wp.float64(0.),wp.float64(0.))
    if i==0:tool[0]=wp.vec4d(tool_x,tool_y,tool_z,radius)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--asset-dir',required=True);p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=('rest','indent','pull'),default='indent')
    p.add_argument('--subdivisions',type=int,default=4);p.add_argument('--steps',type=int,default=120)
    p.add_argument('--amplitude-mm',type=float,default=1.5);p.add_argument('--pcg',type=int,default=192)
    p.add_argument('--nonlinear',type=int,default=4);p.add_argument('--damage-rounds',type=int,default=2)
    p.add_argument('--dt',type=float,default=1/240);p.add_argument('--save-every',type=int,default=4)
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    if args.steps<1 or args.save_every<1 or not np.isfinite(args.amplitude_mm) or args.amplitude_mm<0:
        p.error('positive steps/save-every and finite nonnegative monotonic amplitude required')
    files=['src/litchisim/engine/backend/custom/layered_fem.py','src/litchisim/engine/backend/custom/layered_fem_mesh.py',
        'demos/food/lychee/layered_scan.py','demos/food/lychee/layered_assets.py']
    source_hashes={s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in files}
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    asset=load_layered_scan(args.asset_dir,subdivisions=args.subdivisions)
    materials=[RindLayer(young_modulus_pa=13e6,peak_traction_pa=5e5,fracture_energy_j_m2=10.),
               RindLayer(young_modulus_pa=5e6,peak_traction_pa=4e5,fracture_energy_j_m2=30.)]
    model=DeviceLayeredFEM(asset['positions'],asset['faces'],materials,device=args.device,dt=args.dt,
        pcg_iterations=args.pcg,nonlinear_iterations=args.nonlinear,damage_rounds=args.damage_rounds,
        damping=80.,foundation_stiffness_pa_m=1e9,adhesion_stiffness_pa_m=5e8,
        adhesion_peak_pa=1e4,adhesion_energy_j_m2=2.)
    t=model.topology;rest=t['rest'];left=rest[:,0]<np.quantile(asset['outer'][:,0],.12)
    moving=(rest[:,0]>np.quantile(asset['outer'][:,0],.92)) if args.mode=='pull' else np.zeros(len(rest),bool)
    model.fixed.assign((left|moving).astype(np.int32));moving_device=wp.array(moving.astype(np.int32),dtype=int,device=model.device)
    # Indenter is centered over the scan's furthest +X vertex. Contact is
    # integrated on the mechanical outer surface, not the render normal map.
    tip=asset['outer'][np.argmax(asset['outer'][:,0])];radius=.005
    frames=[];damages=[];adhesions=[];tools=[];records=[];durations=[]
    def save(step,command):
        report=model.reading();g=model.gradient.numpy();fixed=model.fixed.numpy()!=0
        report.update(step=step,command_m=float(command),reaction_moving_x_n=float(g[moving,0].sum()),
            reaction_fixed_norm_n=float(np.linalg.norm(g[fixed].sum(0))),
            contact_force_n=float(np.linalg.norm(model.con_force.numpy().sum(0))))
        frames.append(model.q.numpy());damages.append(model.damage.numpy());adhesions.append(model.adhesion_damage.numpy())
        tools.append(model.tool.numpy()[0]);records.append(report)
        with (out/'progress.json').open('w') as f:json.dump(report,f,indent=2)
        print(json.dumps(report),flush=True)
    model._terms();model._residual();save(0,0.)
    for step in range(1,args.steps+1):
        command=args.amplitude_mm*.001*step/args.steps
        penetration=command if args.mode=='indent' else 0.
        wp.launch(_drive,len(rest),inputs=[model.rest,model.target,moving_device,
            command if args.mode=='pull' else 0.,model.tool,float(tip[0]+radius-penetration),float(tip[1]),float(tip[2]),
            radius if args.mode=='indent' else 0.],device=model.device)
        wp.synchronize_device(model.device);start=time.perf_counter();model.step();wp.synchronize_device(model.device)
        durations.append(time.perf_counter()-start)
        if step%args.save_every==0 or step==args.steps:save(step,command)
    np.savez_compressed(out/'trajectory.npz',q=np.array(frames),damage=np.array(damages),adhesion=np.array(adhesions),
        tool=np.array(tools),rest=rest,outer_faces=t['outer_faces'],inner_faces=t['inner_faces'],
        tetra=t['tetra'],node_ids=t['node_ids'],cohesive_edge=t['cohesive_edge'],cohesive_layer=t['cohesive_layer'],
        cohesive_ids=t['cohesive_ids'],edge_faces=t['edge_faces'],positions=asset['positions'],faces=asset['faces'],
        render_vertices=asset['render_vertices'],render_faces=asset['render_faces'],uv=asset['uv'])
    result=dict(arguments=vars(args),geometry=asset['geometry_diagnostics'],provenance=asset['provenance'],
        materials=[vars(m) for m in materials],records=records,step_seconds=durations,
        median_warm_step_seconds=float(np.median(durations[2:] or durations)),
        source_sha256=source_hashes,
        scope='monotonic supported scan fixture, exploratory layered material; not a successful robot peel')
    (out/'results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
