"""Household mopping scene: physical robot/tool poses and solved stain textures."""
from __future__ import annotations

import numpy as np

from litchisim.engine.runner import DemoSetup
from litchisim.engine.frontend import HeadlessFrontend
from .geometry import floor_texture, quad, room_meshes, tool_meshes
from .physics import MoppingWorld


class Scene:
    def __init__(self, world):
        self.world = world
        self.room = room_meshes(world.cfg)
        self.tool = tool_meshes(world.cfg)

    def register(self, fe):
        w = self.world
        for name, _, vertices, faces, colours in w.parts:
            fe.add_mesh(name, vertices, faces, color=(.8, .81, .82), vertex_colors=colours, solid=True)
        for name, (mesh, colour, pbr) in self.room.items():
            options = dict(color=colour, normals=mesh.vertex_normals, solid=True)
            if name == 'floor':
                options.update(texcoords=np.array([[0, 0], [1, 0], [1, 1], [0, 1]]), albedo_texture=floor_texture())
            fe.add_mesh(name, mesh.vertices, mesh.faces, **options)
            if hasattr(fe, 'set_source_metadata'):
                fe.set_source_metadata(name, dict(pbr=pbr))
        f = w.film
        film = quad([f.x0, f.x1], [f.y0, f.y1], .00015)
        fe.add_mesh('surface_liquid', film.vertices, film.faces, color=(1, 1, 1), solid=True,
                    texcoords=np.array([[0, 0], [1, 0], [1, 1], [0, 1]]), albedo_texture=f.floor_texture())
        if hasattr(fe, 'set_source_metadata'):
            fe.set_source_metadata('surface_liquid', dict(fluid_layer=True, pbr=dict(roughness=.07, metallic=0., ior=1.333)))
        for name, (mesh, body, colour, pbr) in self.tool.items():
            options = dict(color=colour, normals=mesh.vertex_normals, solid=True)
            if name == 'mop_cloth':
                uv = mesh.vertices[:, :2]/[w.pad['width_m'], w.pad['length_m']]+.5
                options.update(texcoords=np.clip(uv, 0, 1), albedo_texture=w.film.cloth_texture())
            fe.add_mesh(name, mesh.vertices, mesh.faces, **options)
            if hasattr(fe, 'set_source_metadata'):
                fe.set_source_metadata(name, dict(pbr=pbr))

    def snapshot(self, fe, time_s):
        del time_s
        if isinstance(fe, HeadlessFrontend):
            return
        w = self.world
        w.observe()
        for name, body, *_ in w.parts:
            index = w.model.body(body).id
            q = w.data.xquat[index]
            fe.update_pose(name, w.data.xpos[index], q[[1, 2, 3, 0]])
        for name in self.room:
            fe.update_pose(name, [0, 0, 0], [0, 0, 0, 1])
        fe.update_pose('surface_liquid', [0, 0, 0], [0, 0, 0, 1])
        fe.update_texture('surface_liquid', w.film.floor_texture())
        for name, (_, body, *_rest) in self.tool.items():
            index = w.head if body == 'head' else w.shaft
            q = w.data.xquat[index]
            fe.update_pose(name, w.data.xpos[index], q[[1, 2, 3, 0]])
        fe.update_texture('mop_cloth', w.film.cloth_texture())
        for key, value in w.film.metrics().items():
            fe.update_scalar(key, value)


def build(cfg):
    world = MoppingWorld(cfg)
    scene = Scene(world)
    return DemoSetup(dt=world.dt, duration=float(cfg['sim']['duration']), every=int(cfg['render']['every']),
                     step=lambda t, inputs: world.step(), register=scene.register, snapshot=scene.snapshot,
                     verify=world.verify, runtime_backend=world,
                     should_stop=lambda: world.gpu.ticks >= world.gpu.limit)
