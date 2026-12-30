"""Contact-driven Franka/Sharpa scissors cutting through the shared runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from litchisim.engine.runner import DemoSetup
from .world import ScissorsCuttingWorld


@dataclass
class Visual:
    name: str
    body: int
    vertices: np.ndarray
    faces: np.ndarray
    position: np.ndarray
    rotation: np.ndarray
    color: tuple


def visual_meshes(model, cfg):
    """Body-local geometry; manufacturer FR3 visuals share the collision frame."""
    visuals = []
    for gid in range(model.ngeom):
        body = int(model.geom_bodyid[gid])
        if model.geom_group[gid] == 3 or model.body(body).name.startswith('left_fr3v2_link'):
            continue
        kind = model.geom_type[gid]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = int(model.geom_dataid[gid])
            va, vn = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            fa, fn = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
            vertices = model.mesh_vert[va:va+vn].copy()
            faces = model.mesh_face[fa:fa+fn].copy()
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            mesh = trimesh.creation.box(extents=2*model.geom_size[gid])
            vertices, faces = mesh.vertices, mesh.faces
        elif kind == mujoco.mjtGeom.mjGEOM_PLANE:
            mesh = trimesh.creation.box(extents=[3, 2.4, .01])
            vertices, faces = mesh.vertices, mesh.faces
        else:
            continue
        visuals.append(Visual(model.geom(gid).name or f'geometry_{gid}', body,
                              np.asarray(vertices), np.asarray(faces), model.geom_pos[gid].copy(),
                              Rotation.from_quat(model.geom_quat[gid][[1, 2, 3, 0]]).as_matrix(),
                              tuple(model.geom_rgba[gid, :3])))
    directory = Path(cfg['robot']['visual_mesh_directory'])
    for link in range(8):
        scene = trimesh.load(directory/f'link{link}.dae', force='scene', process=False)
        for index, node in enumerate(scene.graph.nodes_geometry):
            transform, key = scene.graph[node]
            mesh = scene.geometry[key]
            color = np.asarray(getattr(getattr(mesh.visual, 'material', None), 'main_color',
                                       [190, 195, 205, 255]), float)[:3]/255
            visuals.append(Visual(f'fr3_link{link}_{index}', model.body(f'left_fr3v2_link{link}').id,
                                  trimesh.transform_points(mesh.vertices, transform), np.asarray(mesh.faces),
                                  np.zeros(3), np.eye(3), tuple(color)))
    return visuals


def build(cfg, config_path=None):
    world = ScissorsCuttingWorld(cfg)
    visuals = visual_meshes(world.model, cfg)
    names = [key for key in world.metrics() if key not in ('time_s', 'phase')]

    def register(frontend):
        for visual in visuals:
            frontend.add_mesh(visual.name, visual.vertices, visual.faces, color=visual.color, solid=True,
                              normals=trimesh.Trimesh(visual.vertices, visual.faces, process=False).vertex_normals.astype(np.float32))
            frontend.set_source_metadata(visual.name, {'role': 'measured_native_rigid_geometry',
                                                       'dynamic': visual.body != 0})
        sheet = world.card.sheet
        vertices, faces = sheet.surface_mesh()
        frontend.add_deformable_mesh('card', vertices, faces, color=(.86, .68, .35), solid=True)
        frontend.set_source_metadata('card', {'role': 'cuttable_elastic_sheet', 'dynamic': True})
        for name in names:
            frontend.add_scalar('task/'+name)

    def snapshot(frontend, time_s):
        world.observe()
        for visual in visuals:
            R = world.data.xmat[visual.body].reshape(3, 3)
            frontend.update_pose(visual.name, world.data.xpos[visual.body]+R @ visual.position,
                                 Rotation.from_matrix(R @ visual.rotation).as_quat())
        for name, value in world.metrics().items():
            if name in names:
                frontend.update_scalar('task/'+name, float(value))
        vertices, faces = world.card.sheet.surface_mesh()
        frontend.update_dynamic_mesh('card', vertices, faces)

    return DemoSetup(dt=world.dt, duration=float(cfg['sim']['duration']),
                     every=int(cfg['render'].get('every', 10)),
                     register=register, step=lambda t, inputs: world.step(inputs.get("scissors_action")), snapshot=snapshot,
                     verify=world.verify, runtime_backend=world)
