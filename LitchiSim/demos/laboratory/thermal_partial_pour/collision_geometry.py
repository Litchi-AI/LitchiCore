"""Source-bound convex collider caches for the supplied thermal-pour robot.

Decomposition preserves every connected material component. It never changes
visual meshes, inertia, joints or collision exclusions. Caches are experimental
geometry candidates until matched native contact and motion review passes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _arrays(vertices, faces):
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4
            or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
            or not len(faces) or np.any(faces < 0) or np.any(faces >= len(vertices))):
        raise ValueError('Expected finite 3D vertices and indexed triangular faces')
    return np.ascontiguousarray(vertices), np.ascontiguousarray(faces)


def geometry_fingerprint(vertices, faces):
    digest = hashlib.sha256()
    for name, array in zip(('vertices', 'faces'), _arrays(vertices, faces)):
        digest.update(json.dumps([name, array.dtype.str, list(array.shape)], separators=(',', ':')).encode())
        digest.update(array.tobytes(order='C'))
    return digest.hexdigest()


def load_collider_cache(manifest_path, originals):
    """Return verified per-visual-name hull arrays; unlisted originals are unchanged.

    ``originals`` maps names to the unmodified local visual (vertices, faces).
    Hashes verify supplied cache identity, not fidelity of a collider proposal.
    """
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text())
    if (manifest.get('schema_version') != 1 or manifest.get('complete') is not True
            or manifest.get('coordinate_frame') != 'original_visual_link_local'
            or not isinstance(manifest.get('meshes'), dict) or not manifest['meshes']):
        raise ValueError('Unsupported or incomplete collider cache')
    result = {}
    for name, entry in manifest['meshes'].items():
        if name not in originals or geometry_fingerprint(*originals[name]) != entry.get('source_geometry_sha256'):
            raise ValueError(f'Original visual geometry changed or unknown: {name}')
        if not isinstance(entry.get('hulls'), list) or not entry['hulls']:
            raise ValueError(f'Collider entry has no hulls: {name}')
        result[name] = []
        for reference in entry['hulls']:
            hull_path = (path.parent / reference['path']).resolve()
            if not hull_path.is_relative_to(path.parent) or file_sha256(hull_path) != reference['sha256']:
                raise ValueError(f'Collider hull changed or escaped cache: {hull_path}')
            with np.load(hull_path, allow_pickle=False) as data:
                result[name].append(_arrays(data['vertices'], data['faces']))
    return result


def _covered_mask(points, hulls, tolerance_m):
    covered = np.zeros(len(points), dtype=bool)
    for vertices, faces in hulls:
        candidates = np.flatnonzero(~covered & np.all(points >= vertices.min(axis=0)-tolerance_m, axis=1)
                                  & np.all(points <= vertices.max(axis=0)+tolerance_m, axis=1))
        equations = ConvexHull(vertices).equations
        for start in range(0, len(candidates), 512):
            indices = candidates[start:start+512]
            covered[indices] = np.all(points[indices] @ equations[:, :3].T + equations[:, 3] <= tolerance_m, axis=1)
    return covered


def _coverage(points, hulls, tolerance_m):
    covered = _covered_mask(points, hulls, tolerance_m)
    return {'sample_count': len(points), 'uncovered_samples': int(np.count_nonzero(~covered)),
            'tolerance_m': tolerance_m,
            'scope': 'all original vertices and triangle centroids; sampled coverage, not a volumetric equivalence proof'}


def build_cache(asset_root, output):
    import coacd
    from .robot import BartenderRobot

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    robot = BartenderRobot(asset_root)
    params = dict(threshold=0.05, max_convex_hull=-1, preprocess_mode='off', resolution=1000,
                  mcts_nodes=10, mcts_iterations=40, mcts_max_depth=3, pca=False,
                  merge=True, decimate=False, extrude=False, apx_mode='ch', seed=0, real_metric=False)
    manifest = {'schema_version': 1, 'complete': False, 'coordinate_frame': 'original_visual_link_local',
                'meshes': {}, 'generator': {'coacd_version': importlib.metadata.version('coacd'),
                    'parameters': params, 'threshold_scope': 'CoACD normalized criterion; not a measured world-distance tolerance',
                    'helper_sha256': file_sha256(__file__), 'robot_adapter_sha256': file_sha256(Path(__file__).with_name('robot.py')),
                    'library_files': {p.name: file_sha256(p) for p in Path(coacd.__file__).parent.glob('*.so')}},
                'provenance': {'asset_root': str(Path(asset_root).resolve()),
                    'authority': 'user-supplied local robot assets; cache is local-only, not an asset redistribution grant',
                    'material_policy': 'preserve all connected components; no source remeshing, decimation, extrusion or collider exclusions; canonicalize only output convex-hull triangulation',
                    'eligibility': 'geometry candidate only; requires matched native contact/motion review'}}
    manifest_path = output/'manifest.json'
    def publish():
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    publish()
    for original in robot._meshes:
        if not original.hand or original.link != 'hand_base_link':
            continue
        mesh = trimesh.Trimesh(original.vertices, original.indices, process=True)
        components = mesh.split(only_watertight=False)
        if not mesh.is_watertight or any(not c.is_watertight or not c.is_winding_consistent or c.volume <= 0 for c in components):
            raise ValueError('Source palm must contain closed, oriented material components; no automatic geometry repair')
        tree = robot.hands[original.side]
        declaration = next(link for link in tree.xml.findall('link') if link.get('name') == original.link)
        source_meshes = [(tree.path.parent / v.find('geometry/mesh').get('filename')).resolve()
                         for v in declaration.findall('visual')]
        entry = {'source_geometry_sha256': geometry_fingerprint(original.vertices, original.indices),
                 'source_files': [{'path': str(path), 'sha256': file_sha256(path)} for path in [tree.path, *source_meshes]],
                 'hulls': [], 'components': [], 'metrics': {}}
        hulls = []
        for component_id, component in enumerate(components):
            print(json.dumps({'visual': original.name, 'component': component_id, 'faces': len(component.faces), 'event': 'decompose'}), flush=True)
            parts = coacd.run_coacd(coacd.Mesh(np.asarray(component.vertices), np.asarray(component.faces)), **params)
            if not parts:
                raise ValueError('CoACD returned no material components')
            raw_file = output/f'{original.name}_component_{component_id:02d}_raw.npz'
            np.savez_compressed(raw_file, **{f'{name}_{i}': value for i, part in enumerate(parts)
                                           for name, value in zip(('vertices', 'faces'), part)})
            entry['components'].append({'id': component_id, 'source_volume_m3': float(component.volume),
                                        'hull_count': len(parts), 'raw_output': {'path': raw_file.name, 'sha256': file_sha256(raw_file)}})
            for vertices, faces in parts:
                vertices, faces = _arrays(vertices, faces)
                # Same intended convex solid and same float32 vertex positions;
                # avoid nonmanifold/coplanar triangulation artifacts from CoACD.
                hull = trimesh.convex.convex_hull(vertices)
                vertices, faces = _arrays(hull.vertices, hull.faces)
                if not hull.is_watertight or not hull.is_winding_consistent or hull.volume <= 0 or not hull.is_convex:
                    raise ValueError('CoACD output is not a closed positive convex solid')
                filename = f'{original.name}_hull_{len(hulls):04d}.npz'
                np.savez_compressed(output/filename, vertices=vertices, faces=faces)
                entry['hulls'].append({'path': filename, 'sha256': file_sha256(output/filename), 'component': component_id})
                hulls.append((vertices, faces))
        coverage = _coverage(np.concatenate((mesh.vertices, mesh.triangles_center)), hulls, tolerance_m=2e-6)
        summed = sum(trimesh.Trimesh(v, f, process=False).volume for v, f in hulls)
        entry['metrics'] = {'source_volume_m3': float(mesh.volume), 'single_hull_volume_m3': float(mesh.convex_hull.volume),
                            'decomposition_summed_volume_m3': float(summed), 'decomposition_volume_ratio': float(summed/mesh.volume),
                            'volume_scope': 'sum of hull volumes, including possible shared overlaps; not a Boolean union volume',
                            'component_count': len(components), 'hull_count': len(hulls), 'coverage': coverage}
        manifest['meshes'][original.name] = entry
        publish()
        if coverage['uncovered_samples']:
            raise ValueError('Decomposition loses sampled source material; cache remains incomplete')
        print(json.dumps({'visual': original.name, 'metrics': entry['metrics']}), flush=True)
    if len(manifest['meshes']) != 2:
        raise ValueError('Expected both supplied palms')
    manifest['complete'] = True
    publish()
    load_collider_cache(manifest_path, {m.name: (m.vertices, m.indices) for m in robot._meshes})
    print(json.dumps({'manifest': str(manifest_path), 'sha256': file_sha256(manifest_path), 'complete': True}), flush=True)
    return manifest_path


def complete_cache(source_manifest, asset_root, output, *, max_expansion_m=0.0002, max_volume_growth=0.005):
    """One conservative source-material completion; never rerun decomposition.

    Only missing original vertices/triangle centroids are added to their nearest
    existing hull. All old hull vertices remain. Reflect to the second palm only
    after exact source-array symmetry verification. Neither tolerance nor source
    geometry is changed to obtain admission.
    """
    from .robot import BartenderRobot
    source_manifest = Path(source_manifest).resolve()
    source = json.loads(source_manifest.read_text())
    if source.get('schema_version') != 1 or source.get('coordinate_frame') != 'original_visual_link_local':
        raise ValueError('Unexpected source cache')
    robot = BartenderRobot(asset_root)
    palms = {m.side: m for m in robot._meshes if m.hand and m.link == 'hand_base_link'}
    left, right = palms['left'], palms['right']
    if (not np.array_equal(left.vertices*np.array([1, -1, 1]), right.vertices)
            or not np.array_equal(left.indices[:, ::-1], right.indices)):
        raise ValueError('Cannot mirror colliders: original palm geometry is not an exact reflection')
    entry = source['meshes'][left.name]
    if geometry_fingerprint(left.vertices, left.indices) != entry['source_geometry_sha256']:
        raise ValueError('Source geometry differs from rejected decomposition')
    hulls = []
    for ref in entry['hulls']:
        path = (source_manifest.parent/ref['path']).resolve()
        if not path.is_relative_to(source_manifest.parent) or file_sha256(path) != ref['sha256']:
            raise ValueError('Source hull identity changed')
        with np.load(path, allow_pickle=False) as data:
            hulls.append(_arrays(data['vertices'], data['faces']))
    original_hulls = [trimesh.Trimesh(v, f, process=False) for v, f in hulls]
    mesh = trimesh.Trimesh(left.vertices, left.indices, process=True)
    points = np.concatenate((mesh.vertices, mesh.triangles_center))
    before = _coverage(points, hulls, 2e-6)
    missing = points[~_covered_mask(points, hulls, 2e-6)]
    union = trimesh.util.concatenate(original_hulls)
    _, distances, face_indices = trimesh.proximity.closest_point(union, missing)
    if not len(missing) or distances.max() > max_expansion_m:
        raise ValueError('Completion is unnecessary or exceeds predeclared expansion bound')
    owners = np.repeat(np.arange(len(hulls)), [len(h.faces) for h in original_hulls])[face_indices]
    changed = []
    for i in np.unique(owners):
        old = original_hulls[i]
        added = missing[owners == i]
        new = trimesh.convex.convex_hull(np.concatenate((hulls[i][0], added)))
        v, f = _arrays(new.vertices, new.faces)
        rounded = trimesh.Trimesh(v, f, process=False)
        if rounded.volume < old.volume - 1e-14 or not rounded.is_watertight or not rounded.is_convex:
            raise ValueError('Completion cannot remove hull material or create an invalid solid')
        _, expansion, _ = trimesh.proximity.closest_point(old, v)
        # Distances of retained old vertices are zero; convexity bounds the whole
        # expanded hull by this maximum outward vertex displacement.
        if expansion.max() > max_expansion_m:
            raise ValueError('Float32 completed hull exceeds predeclared expansion bound')
        hulls[i] = (v, f)
        changed.append({'hull_index': int(i), 'added_source_samples': len(added),
                        'old_volume_m3': float(old.volume), 'new_volume_m3': float(rounded.volume),
                        'max_outward_vertex_distance_m': float(expansion.max())})
    old_volume = sum(h.volume for h in original_hulls)
    new_volume = sum(trimesh.Trimesh(v, f, process=False).volume for v, f in hulls)
    after = _coverage(points, hulls, 2e-6)
    if after['uncovered_samples'] or new_volume/old_volume-1 > max_volume_growth:
        raise ValueError('Conservative completion fails unchanged coverage or growth bound')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'schema_version': 1, 'complete': False, 'coordinate_frame': 'original_visual_link_local',
                'meshes': {}, 'generator': {'kind': 'conservative_original_material_completion',
                    'helper_sha256': file_sha256(__file__), 'source_manifest': {'path': str(source_manifest), 'sha256': file_sha256(source_manifest)},
                    'source_generator': source['generator'], 'max_expansion_m': max_expansion_m,
                    'max_volume_growth': max_volume_growth, 'left_hull_changes': changed,
                    'missing_point_distance_m_quantiles': np.quantile(distances, [0, .5, .9, .99, 1]).tolist(),
                    'coverage_before': before, 'coverage_after': after,
                    'summed_volume_growth': float(new_volume/old_volume-1),
                    'right_symmetry': 'exact original vertices reflected in Y and face winding reversed'},
                'provenance': {'asset_root': str(Path(asset_root).resolve()),
                    'material_policy': 'all existing hull vertices retained; only uncovered original material samples added; no collision exclusions',
                    'eligibility': 'geometry candidate only; native matched contact and motion review required'}}
    path = output/'manifest.json'
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    for side, original in palms.items():
        variants = hulls if side == 'left' else [(v*np.array([1, -1, 1], np.float32), f[:, ::-1]) for v, f in hulls]
        candidate = {'source_geometry_sha256': geometry_fingerprint(original.vertices, original.indices), 'hulls': []}
        original_mesh = trimesh.Trimesh(original.vertices, original.indices, process=True)
        coverage = _coverage(np.concatenate((original_mesh.vertices, original_mesh.triangles_center)), variants, 2e-6)
        if coverage['uncovered_samples']:
            raise ValueError('Mirrored output fails original material coverage')
        for i, (v, f) in enumerate(variants):
            filename = f'{original.name}_hull_{i:04d}.npz'
            np.savez_compressed(output/filename, vertices=np.ascontiguousarray(v), faces=np.ascontiguousarray(f))
            candidate['hulls'].append({'path': filename, 'sha256': file_sha256(output/filename)})
        candidate['metrics'] = {'source_volume_m3': float(original_mesh.volume),
            'single_hull_volume_m3': float(original_mesh.convex_hull.volume),
            'decomposition_summed_volume_m3': float(new_volume), 'decomposition_volume_ratio': float(new_volume/original_mesh.volume),
            'volume_scope': 'sum includes possible hull overlaps, not Boolean union volume',
            'hull_count': len(variants), 'coverage': coverage}
        manifest['meshes'][original.name] = candidate
    manifest['complete'] = True
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    load_collider_cache(path, {m.name: (m.vertices, m.indices) for m in robot._meshes})
    print(json.dumps({'manifest': str(path), 'sha256': file_sha256(path), 'complete': True,
                      'max_missing_distance_m': float(distances.max()), 'volume_growth': float(new_volume/old_volume-1),
                      'hull_count_per_side': len(hulls), 'coverage': after}), flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--conservative-source', type=Path)
    args = parser.parse_args()
    if args.conservative_source:
        complete_cache(args.conservative_source, args.asset_root, args.out)
    else:
        build_cache(args.asset_root, args.out)


if __name__ == '__main__':
    main()
