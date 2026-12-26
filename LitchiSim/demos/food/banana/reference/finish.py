"""Reconstruct, audit, replay and render a fresh solved repair candidate."""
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
from demos.food.banana.boundaries import build_boundaries, add_full_hand_colliders
from demos.food.banana.geometry import prepare_banana
from demos.food.banana.markers import build_markers
from demos.food.banana.metric_scene import MetricScene, RAW_SHA256
from demos.food.banana.physics_mesh import PhysicsMesh
from demos.food.banana.qa import evaluate_run
from demos.food.banana.reconstruct_surface import reconstruct_result
from demos.food.banana.replay_physics import write_replay
from demos.food.banana.simulate_physics import BananaResult

parser = argparse.ArgumentParser()
parser.add_argument('--trial', default='trial_01_physics')
parser.add_argument('--candidate', default='candidate_01')
parser.add_argument('--preview-only', action='store_true')
args = parser.parse_args()
repair = json.loads((OUT / 'active_hand_repair.json').read_text())
scene = SCENE
metric = MetricScene(scene, REPO / 'data/runtime/banana/source/peel_banana.blend', RAW_SHA256,
    repair['metric_sha256'], OUT / 'metric_qa.json')
metric.verify_identity()
roles_path = OUT / 'reviewed_roles.json'
calibration = json.loads(CALIBRATION.read_text())
prepared = prepare_banana(metric, calibration=calibration, blender=BLENDER)
markers = build_markers(prepared, reviewed_roles=roles_path)
boundaries = add_full_hand_colliders(prepared, build_boundaries(prepared, markers), blender=BLENDER)
witness = json.loads((OUT / 'pinch_preflight.json').read_text())
if witness['scene_sha256'] != metric.metric_sha256:
    raise ValueError('preflight witness scene mismatch')
boundaries = replace(boundaries, qa={**boundaries.qa, 'grip_kinematics_ready': True,
                                    'hybrid_physical_pinch_witness': witness})
mesh_path = OLD / 'quality_flipped_coarse_mesh.npz'
with np.load(mesh_path) as data:
    rest, faces = data['source_world'], data['source_faces']
    mesh = PhysicsMesh.from_arrays(rest, faces, data['source_uv'], data['coarse_vertices'],
        data['coarse_faces'], root_source_ids=markers.root_ids, tab_source_ids=markers.tab_ids)
raw = BananaResult.load(OUT / args.trial)
result = reconstruct_result(raw, rest, faces, markers.root_ids)
result.provenance['source_render_reconstruction'].update(dict(
    source_result_sha256=hashlib.sha256((OUT / args.trial / 'banana_result.npz').read_bytes()).hexdigest(),
    mesh_asset_sha256=hashlib.sha256(mesh_path.read_bytes()).hexdigest()))
candidate = OUT / args.candidate
result.save(candidate)
print('RECONSTRUCTED', result.provenance['source_render_reconstruction'], flush=True)

def blender_worker(script, arguments, logfile, opened_scene=None):
    command = [str(BLENDER), '-b']
    if opened_scene:
        command.append(str(opened_scene))
    command += ['-t', '4', '--python-exit-code', '1', '--python', str(script), '--'] + list(map(str, arguments))
    with Path(logfile).open('w', encoding='utf-8') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

from concurrent.futures import ThreadPoolExecutor
basic = evaluate_run(result, prepared, markers, boundaries, physics_mesh=mesh)
basic.save(candidate / 'provisional_qa.json')
basic_failed = [key for key, passed in basic.gates.items() if not passed]
print('PROVISIONAL_QA', len(basic.gates), 'FAILED', basic_failed, flush=True)
audit_path = candidate / 'hand_contact_all_frames.json'
# Both branches read immutable solved geometry. A rendered clip is diagnostic
# until the complete contact audit and all 36 acceptance gates pass.
with ThreadPoolExecutor(max_workers=1) as workers:
    audit_future = workers.submit(blender_worker, REPO / 'demos/food/banana/audit_hand_contact.py',
        [candidate, audit_path, roles_path, '--self-rest-exclusion-mm',
         1000 * result.provenance['self_contact_rest_exclusion_radius_m']],
        candidate / 'contact_audit.log', scene)
    print('CONTACT_AUDIT_STARTED', flush=True)
    replay = write_replay(metric, prepared, result, output_dir=candidate, blender=BLENDER)
    tracked = candidate / 'peel_physics_replay_tracked.blend'
    blender_worker(REPO / 'demos/food/banana/reference/camera.py', ['--replay', replay, '--result',
        candidate / 'banana_result.npz', '--output', tracked], candidate / 'review_camera.log')
    blender_worker(REPO / 'demos/food/banana/reference/render_base.py', [tracked, candidate / 'preview',
        '--preview-only', '--preview-frames', 190, 197, 245, 280, 290, 315, 354, 402,
        '--camera', 'PhysicalPeelSideCamera', '--field-of-view', 1.,
        '--vertex-thickness', OLD / 'vertex_thickness_flipped.npz'], candidate / 'preview.log')
    print('PREVIEW_READY', candidate / 'preview', flush=True)
    if not basic_failed and not args.preview_only:
        blender_worker(REPO / 'demos/food/banana/reference/render_base.py', [tracked, candidate / 'render_final',
            '--start-frame', 180, '--end-frame', 402, '--camera', 'PhysicalPeelSideCamera',
            '--field-of-view', 1., '--ffmpeg', FFMPEG,
            '--vertex-thickness', OLD / 'vertex_thickness_flipped.npz'], candidate / 'render.log')
        print('VIDEO_RENDERED_PENDING_FINAL_QA', flush=True)
    audit_future.result()
audit = json.loads(audit_path.read_text())
qa = evaluate_run(result, prepared, markers, boundaries, physics_mesh=mesh, hand_contact_audit=audit)
qa.save(candidate / 'final_qa.json')
failed = [key for key, passed in qa.gates.items() if not passed]
print('QA', len(qa.gates), 'FAILED', failed, flush=True)
print('MOTION', json.dumps(qa.measurements['peel_motion']), flush=True)
if failed or len(qa.gates) != 36:
    raise RuntimeError(f'candidate QA failed: {failed}; all media remain diagnostic')
if not args.preview_only:
    print('VIDEO_READY', candidate / 'render_final/banana_peel_physics.mp4', flush=True)
