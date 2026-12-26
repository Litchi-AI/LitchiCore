"""Bottle opening: native contact dynamics with a frangible tamper band."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from litchisim.engine.runner import DemoSetup
from .geometry import bridge_mesh, meshes
from .physics import BottleOpeningWorld


class BottleScene:
    def __init__(self, world):
        self.world = world
        self.meshes = meshes(world.cfg)

    def register(self, frontend):
        w = self.world
        for name, _, vertices, faces, colors in w.parts:
            frontend.add_mesh(name, vertices, faces, color=(.78, .80, .82), vertex_colors=colors, solid=True)
        for name, (mesh, color) in self.meshes.items():
            if mesh.visual.kind == 'texture':
                from .asset import appearance
                options, pbr = appearance(mesh)
                frontend.add_mesh(name, mesh.vertices, mesh.faces, solid=True, **options)
                if hasattr(frontend, 'source_metadata'):
                    frontend.source_metadata[name] = dict(pbr=pbr)
            else:
                frontend.add_mesh(name, mesh.vertices, mesh.faces, color=color, solid=True)
        bottom, top = w.bridge_points()
        for i, (a, b) in enumerate(zip(bottom, top)):
            for half in ('band', 'cap'):
                mesh = bridge_mesh(a, (a+b)/2) if half == 'band' else bridge_mesh((a+b)/2, b)
                add = getattr(frontend, 'add_deformable_mesh', frontend.add_mesh)
                add(f'bridge_{i}_{half}', mesh.vertices, mesh.faces, color=(.08, .30, .62), solid=True)
        if w.controller is not None:
            for name in ('panda_leftfinger', 'panda_rightfinger'):
                geom = w.model.geom(name+'_pad')
                pad = trimesh.creation.box(2*w.model.geom_size[geom.id])
                frontend.add_mesh(name+'_pad', pad.vertices, pad.faces, color=(.045, .055, .065), solid=True)

    def snapshot(self, frontend, time_s):
        del time_s
        w = self.world
        for name, body, *_ in w.parts:
            index = w.model.body(body).id
            q = w.data.xquat[index]
            frontend.update_pose(name, w.data.xpos[index], q[[1, 2, 3, 0]])
        for name in self.meshes:
            if name in ('cap', 'cap_thread', 'cap_inner'):
                q = w.data.xquat[w.cap]
                frontend.update_pose(name, w.data.xpos[w.cap], q[[1, 2, 3, 0]])
            else:
                frontend.update_pose(name, np.zeros(3) if name == 'table' else [*w.axis, 0], [0, 0, 0, 1])
        bottom, top = w.bridge_points()
        # Mesh coordinates are world-space. Keep two connected halves while
        # intact; after failure retain a short remnant at each physical anchor.
        for i, (a, b) in enumerate(zip(bottom, top)):
            if w.bridges.damage[i] < 1:
                endpoints = ((a, (a+b)/2), ((a+b)/2, b))
            else:
                stub = w.bridges.material.rest_length_m*.22
                cap_down = w.data.xmat[w.cap].reshape(3, 3) @ [0, 0, -stub]
                endpoints = ((a, a+[0, 0, stub]), (b+cap_down, b))
            for half, (start, end) in zip(('band', 'cap'), endpoints):
                mesh = bridge_mesh(start, end)
                frontend.update_mesh(f'bridge_{i}_{half}', mesh.vertices)
                frontend.update_pose(f'bridge_{i}_{half}', [0, 0, 0], [0, 0, 0, 1])
        if w.controller is not None:
            for name in ('panda_leftfinger', 'panda_rightfinger'):
                index = w.model.geom(name+'_pad').id
                frontend.update_pose(name+'_pad', w.data.geom_xpos[index],
                                     Rotation.from_matrix(w.data.geom_xmat[index].reshape(3, 3)).as_quat())
        for name, value in w.observations().items():
            frontend.update_scalar(name, value)


def build(cfg):
    world = BottleOpeningWorld(cfg)
    scene = BottleScene(world)
    return DemoSetup(dt=world.dt, duration=float(cfg['sim']['duration']), every=int(cfg['render']['every']),
                     step=lambda t, inputs: world.step(), register=scene.register, snapshot=scene.snapshot,
                     verify=world.verify, runtime_backend=world,
                     should_stop=lambda: bool(world.released and world.data.time >= world.release_time_s+3.0))
