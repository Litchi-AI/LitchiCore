"""Fetch/verify the CC0 scan and audit minimal outer-surface repair.

No downloads occur during simulation. An existing cache is never silently
replaced. This preparation neither infers tissue layers nor calibrates them.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import numpy as np
import trimesh


def prepare(directory,*,download=False):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    headers={'User-Agent':'LitchiSim-Layered-Scan/1.0','Referer':'https://polyhaven.com/'}
    def get(path,url):
        if not path.exists():
            if not download:raise FileNotFoundError(f'{path}; pass --download to fetch the public CC0 asset')
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=60) as response:data=response.read()
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        return path.read_bytes()
    metadata={name:json.loads(get(directory/(name+'.json'),'https://api.polyhaven.com/'+name+'/food_lychee_01')) for name in ('info','files')}
    entry=metadata['files']['gltf']['2k']['gltf'];manifest=[];asset=directory/'asset'
    for name,item in ({'food_lychee_01_2k.gltf':entry}|entry['include']).items():
        path=asset/name
        if not path.resolve().is_relative_to(asset.resolve()):raise ValueError('unsafe asset path')
        data=get(path,item['url'])
        if len(data)!=item['size'] or hashlib.md5(data).hexdigest()!=item['md5']:
            raise ValueError(f'asset checksum mismatch: {name}; existing cache was not replaced')
        manifest.append(dict(file=name,url=item['url'],sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)))
    scene=trimesh.load_scene(asset/'food_lychee_01_2k.gltf')
    transform,name=scene.graph[scene.graph.nodes_geometry[0]];source=scene.geometry[name].copy();source.apply_transform(transform)
    welded=trimesh.Trimesh(source.vertices,source.faces,process=True)
    parts=welded.split(only_watertight=False,repair=False);body=max(parts,key=lambda m:m.area).copy()
    before=body.vertices.copy();old_faces=len(body.faces);boundary=int(np.sum(np.bincount(body.edges_unique_inverse)==1))
    if not trimesh.repair.fill_holes(body) or not body.is_watertight or not body.is_winding_consistent:
        raise ValueError('minimal hole filling did not produce a closed oriented outer mesh')
    np.testing.assert_array_equal(before,body.vertices)
    repaired=directory/'repaired-outer-surface.npz'
    if repaired.exists():
        old=np.load(repaired)
        np.testing.assert_array_equal(old['vertices'],body.vertices)
        # Component extraction may reorder triangles between processes. Keep
        # their winding while comparing canonical cyclic index triples.
        def canonical(faces):
            faces=np.asarray(faces);start=np.argmin(faces,axis=1)
            oriented=np.take_along_axis(faces,(start[:,None]+np.arange(3))%3,axis=1)
            return oriented[np.lexsort(oriented.T[::-1])]
        np.testing.assert_array_equal(canonical(old['faces']),canonical(body.faces))
    else:np.savez_compressed(repaired,vertices=body.vertices,faces=body.faces)
    record=dict(source='https://polyhaven.com/a/food_lychee_01',author='Oliver Harries',license='CC0',
        license_url='https://polyhaven.com/license',files=manifest,
        repair=dict(components=[len(x.faces) for x in parts],selected='largest surface area',
            original_boundary_edges=boundary,added_faces=len(body.faces)-old_faces,vertex_motion_m=0.,
            repaired_sha256=hashlib.sha256(repaired.read_bytes()).hexdigest()),
        scope='outer surface only; no measured tissue thickness or material calibration')
    (directory/'layered-asset-audit.json').write_text(json.dumps(record,indent=2))
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--cache-dir',required=True);p.add_argument('--download',action='store_true')
    args=p.parse_args();print(json.dumps(prepare(args.cache_dir,download=args.download),indent=2))
