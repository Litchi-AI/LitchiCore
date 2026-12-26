"""Metric CC0 PET bottle source adaptation for a removable cap."""
from __future__ import annotations

import numpy as np
import trimesh


def load_parts(path, floor_z=.035):
    source = trimesh.load(path, force='scene', process=False)
    # glTF is Y-up. Retain the published metre scale and rotate to Z-up.
    transform = trimesh.transformations.rotation_matrix(np.pi/2, [1, 0, 0])
    parts = {}
    for node, target in (('PET bottle body', 'bottle'), ('Wrap label, blank', 'bottle_label'),
                         ('Label edge bands', 'label_edges'), ('Screw cap', 'cap')):
        pose, geometry = source.graph[node]
        mesh = source.geometry[geometry].copy()
        mesh.apply_transform(pose)
        if target == 'cap':
            # Remove the source's solid lower closure and band/waist. The band
            # remains on the bottle; the now-open skirt belongs to the cap.
            keep = np.all(mesh.vertices[mesh.faces, 1] >= .1902-1e-7, axis=1)
            mesh = mesh.submesh([np.flatnonzero(keep)], append=True, repair=False)
            mesh.apply_translation([0, -.1976, 0])
        else:
            if target == 'bottle':
                # Open the source's top disk to expose a real neck bore.
                y = mesh.vertices[mesh.faces, 1]
                keep = ~np.all(y >= .202-1e-7, axis=1)
                mesh = mesh.submesh([np.flatnonzero(keep)], append=True, repair=False)
            mesh.apply_translation([0, floor_z, 0])
        mesh.apply_transform(transform)
        parts[target] = mesh
    return parts


def appearance(mesh):
    material = mesh.visual.material
    rgba = getattr(material, 'baseColorFactor', None)
    rgba = np.asarray(rgba if rgba is not None else [255, 255, 255, 255], float)/255
    return dict(color=tuple(rgba[:3]), texcoords=np.asarray(mesh.visual.uv),
                albedo_texture=np.asarray(material.baseColorTexture.convert('RGB')),
                normals=np.asarray(mesh.vertex_normals)), dict(
                    roughness=float(material.roughnessFactor), metallic=float(material.metallicFactor),
                    opacity=float(rgba[3]))
