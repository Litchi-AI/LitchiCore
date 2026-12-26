"""Explicit local reproduction of the approved banana motion/material repair."""
from dataclasses import replace
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO), str(REPO / 'src')]
from demos.food.banana.reference.context import paths
globals().update(paths())
from demos.food.banana.reference.solver_loader import install_current_solver
SOLVER_SNAPSHOT = install_current_solver()
from demos.food.banana.boundaries import build_boundaries, add_full_hand_colliders
from demos.food.banana.geometry import prepare_banana
from demos.food.banana.layered_material import LayeredPeelProfile
from demos.food.banana.markers import build_markers
from demos.food.banana.material import BananaParams
from demos.food.banana.metric_scene import MetricScene, RAW_SHA256
from demos.food.banana.physics_mesh import PhysicsMesh
from demos.food.banana import simulate_physics as simulation_module
from demos.food.banana.simulate_physics import run_peel
from demos.food.banana.strain import TriangleStrainLimiter

stage_context = {}
stage_records = []
stage_mesh = {}
live_solver = None
OriginalSurfaceSolver = simulation_module.NewtonDeformableSurfaceSolver

def record_stage(solver, stage):
    if 240 <= stage_context.get('frame', -999) <= 330:
        stage_records.append((stage_context['frame'], stage_context['tick'], stage,
                              solver.vertices_world()))

class ObservedSurfaceSolver(OriginalSurfaceSolver):
    def __init__(self, *positional, **keywords):
        global live_solver
        super().__init__(*positional, **keywords)
        live_solver = self
        stage_mesh['faces'] = self.faces
        stage_mesh['rest'] = self.vertices_world()
        stage_mesh['limiter'] = TriangleStrainLimiter(
            stage_mesh['rest'], self.faces, np.array([],dtype=np.int32))

    def step(self):
        record_stage(self, 'before_newton')
        super().step()
        record_stage(self, 'after_newton')

    def set_surface_state_world(self, positions_world, velocities_world):
        super().set_surface_state_world(positions_world, velocities_world)
        record_stage(self, 'after_strain_write')

    def project_kinematic_soft_contacts(self, *positional, **keywords):
        result = super().project_kinematic_soft_contacts(*positional, **keywords)
        record_stage(self, 'after_hand_projection')
        return result

simulation_module.NewtonDeformableSurfaceSolver = ObservedSurfaceSolver

def observe_context(event):
    stage_context.update(frame=event['frame'], tick=event['tick'])

def show_progress(event):
    if event['frame'] >= 235:
        singular = stage_mesh['limiter'].singular_values(live_solver.vertices_world())[:,0]
        event.update(max_principal_stretch=float(singular.max()),
                     p99_principal_stretch=float(np.percentile(singular,99)))
    print(json.dumps(event), flush=True)

parser = argparse.ArgumentParser()
parser.add_argument('--end-frame', type=int, default=402)
parser.add_argument('--support-release-s',type=float,default=.05)
parser.add_argument('--pregrasp-support', type=float, default=2000.)
parser.add_argument('--bending-damping', type=float, default=.0006)
parser.add_argument('--bending', type=float, default=.025)
parser.add_argument('--bend', type=float, default=30.)
parser.add_argument('--weight', type=float, default=.5)
parser.add_argument('--tag', default='trial_01_physics')
parser.add_argument('--self-rest-mm', type=float, default=3.)
parser.add_argument('--relative-damping-s', type=float, default=20.)
parser.add_argument('--triangle-projection-iterations', type=int, default=40)
parser.add_argument('--edge-limit', type=float, default=1.2)
parser.add_argument('--membrane-scale', type=float, default=1.)
parser.add_argument('--iterations', type=int, default=24)
args = parser.parse_args()
ROLES = OUT / 'reviewed_roles.json'
CAPTURE_PRECURSOR = OLD / 'prefix_v57_flipped_pause280_full/banana_result.npz'
if not CAPTURE_PRECURSOR.is_file():
    raise FileNotFoundError(CAPTURE_PRECURSOR)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_json_once(path, value):
    text = json.dumps(value, indent=2)
    if path.exists():
        if json.loads(path.read_text()) != json.loads(text):
            raise ValueError(f'existing configuration differs: {path}')
    else:
        path.write_text(text, encoding='utf-8')

def worker(script, argv, log):
    command = [str(BLENDER), '-b', str(SCENE), '-t', '4', '--python-exit-code', '1',
               '--python', str(REPO / 'demos/food/banana' / script), '--'] + list(map(str, argv))
    with log.open('w', encoding='utf-8') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)

repair = json.loads((OUT / 'hand_repair_v17.json').read_text())
if digest(SCENE) != repair['metric_sha256']:
    raise ValueError('hand repair scene hash changed')
save_json_once(OUT / 'active_hand_repair.json', repair)
qa = json.loads((OLD / 'contact_scene_index_clear_v68_fast_retreat_qa.json').read_text())
qa['continuous_hand_repair'] = repair
qa_path = OUT / 'metric_qa.json'
save_json_once(qa_path, qa)
roles = json.loads((OLD / 'reviewed_roles_index_clear_v68_fast_retreat.json').read_text())
roles['metric_sha256'] = digest(SCENE)
save_json_once(ROLES, roles)
metric = MetricScene(SCENE, REPO / 'data/runtime/banana/source/peel_banana.blend', RAW_SHA256,
                     digest(SCENE), qa_path)
calibration = json.loads(CALIBRATION.read_text())
prepared = prepare_banana(metric, calibration=calibration, blender=BLENDER)
markers = build_markers(prepared, reviewed_roles=ROLES)
boundaries = add_full_hand_colliders(prepared, build_boundaries(prepared, markers), blender=BLENDER)
save_json_once(OUT / 'boundaries_qa.json', boundaries.qa)
print('PREPARED', boundaries.qa['contact_ready'], boundaries.qa['grip_kinematics_ready'], flush=True)

path = OUT / 'zero_offsets.json'
save_json_once(path, dict(joints=json.loads((OLD / 'v68_fast_retreat_path.json').read_text())['joints'], keyframes=[
    dict(frame=-20, offsets=[0.] * 14), dict(frame=402, offsets=[0.] * 14)]))
early, late = OUT / 'rest_approach_half_v17.json', OUT / 'capture_continuation_half_v17.json'
for result_path, report, first, last in [
    (OLD / 'rest_peel_probe_track_extended.npz', early, 140, 238),
    (CAPTURE_PRECURSOR, late, 238, 245)]:
    if not report.exists():
        worker('audit_hand_pose_path.py', ['--result', result_path, '--roles', ROLES,
            '--path', path, '--output', report, '--start-frame', first, '--end-frame', last,
            '--subframes-per-frame', 2], report.with_suffix('.log'))
    else:
        existing = json.loads((OUT / 'pinch_preflight.json').read_text())
        expected_hash = existing['rest_audit_sha256' if report == early else 'physical_audit_sha256']
        if existing['scene_sha256'] != digest(SCENE) or expected_hash != digest(report):
            raise ValueError('cached preflight identity mismatch')
    rows = json.loads(report.read_text())
    unsafe = [(frame, row) for frame, row in rows.items()
              if row['intersecting_peel_faces'] or row['intersecting_active_hand_body_faces']]
    if unsafe:
        raise ValueError(f'new hand trajectory preflight failed: {report}, first={unsafe[0]}')
gaps = json.loads(late.read_text())['245']['tip_gap_m']
if max(gaps.values()) > .005:
    raise ValueError(f'capture misses physical tab: {gaps}')
witness = dict(scene_sha256=digest(SCENE), rest_audit_sha256=digest(early),
    physical_audit_sha256=digest(late), precursor_result_sha256=digest(CAPTURE_PRECURSOR),
    pinch_tip_gap_m=gaps, switch_frame=238, pinch_frame=245,
    basis='fresh half-frame preflight; capture geometry preserved, coupled re-solve required')
save_json_once(OUT / 'pinch_preflight.json', witness)
boundaries = replace(boundaries, qa={**boundaries.qa, 'grip_kinematics_ready': True,
    'hybrid_physical_pinch_witness': witness})
mesh_path = OLD / 'quality_flipped_coarse_mesh.npz'
with np.load(mesh_path) as data:
    mesh = PhysicsMesh.from_arrays(data['source_world'], data['source_faces'], data['source_uv'],
        data['coarse_vertices'], data['coarse_faces'], root_source_ids=markers.root_ids,
        tab_source_ids=markers.tab_ids)
old_provenance = json.loads((OLD / 'prefix_v71_final_candidate/banana_result.json').read_text())['provenance']
params = replace(BananaParams(**old_provenance['params']), newton_bending_stiffness=args.bending, newton_bending_damping=args.bending_damping,
                 anchor_relative_damping_s=args.relative_damping_s, pregrasp_pose_support_N_m=args.pregrasp_support,pose_support_release_s=args.support_release_s,
                 max_edge_stretch_ratio=args.edge_limit,
                 newton_stretch_stiffness=old_provenance['params']['newton_stretch_stiffness']*args.membrane_scale,
                 newton_area_stiffness=old_provenance['params']['newton_area_stiffness']*args.membrane_scale)
profile = LayeredPeelProfile(**old_provenance['layered_profile'])
print('SIMULATING_NEW_PHYSICS', vars(args), flush=True)
result = run_peel(prepared, markers, boundaries, params, dt=1/240, iterations=args.iterations, end_frame=args.end_frame,
    physics_mesh=mesh, layered_profile=profile, self_contact=True,
    self_contact_rest_exclusion_radius_m=args.self_rest_mm / 1000.,
    full_hand_collision=True, full_surface_contact=True, hand_collision_links='active_thumb_index',
    sdf_cache_dir=OUT / 'sdf_cache', contact_projection_iterations=3,
    triangle_strain_projection_iterations=args.triangle_projection_iterations, preferred_hinges='outward',
    preferred_hinge_weight=args.weight, outward_bend_deg=args.bend,
    support_intact_shell_pregrasp=True,
    diagnostic=observe_context,
    progress=show_progress)
result.provenance['render_surface_transfer'] = 'rest offsets transported with deformed triangle tangents and unit normal'
result.provenance['physics_mesh_asset_sha256'] = digest(mesh_path)
result.provenance['physics_mesh_asset_path'] = str(mesh_path)
result.provenance['solver_snapshot'] = SOLVER_SNAPSHOT
diagnostic_path = OUT / args.tag / 'postsolve_stages.npz'
result.provenance['stage_observation'] = dict(
    script_path=str(Path(__file__).resolve()),
    script_sha256=digest(Path(__file__)),
    frame_range=[240, 330], stage_array_path=str(diagnostic_path),
    basis='read-only copies of actual states; no solver configuration or state mutation')
result.save(OUT / args.tag)
np.savez_compressed(diagnostic_path,
    frames=np.array([row[0] for row in stage_records]),
    ticks=np.array([row[1] for row in stage_records]),
    stages=np.array([row[2] for row in stage_records]),
    vertices=(np.stack([row[3] for row in stage_records]) if stage_records else np.empty((0, len(stage_mesh['rest']), 3))),
    faces=stage_mesh['faces'], rest=stage_mesh['rest'])
print('SAVED', result.events, 'root_error', result.max_root_error_m.max(), flush=True)
