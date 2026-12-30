"""Author the recorded squeeze as time-sampled USD: the fruit in detail, the two robot hands and the kitchen set."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pxr import UsdGeom, UsdShade
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from demos.household.courier_bag.props import covered, unprinted
from demos.industrial.wrap_and_solder_wire_leads.visual_robot import RobotVisuals
from litchisim.render.ovrtx.film import film_camera, matrix, new_stage, set_points, write_mesh
from litchisim.render.ovrtx.solids import Part, crease_normals

from .display_surface import CutRind, Flesh, vertex_normals
from .kitchen import Kitchen
from .materials import Looks
from .skin import RADIUS, cube_uv, sample

ROOT = Path(__file__).resolve().parents[3]


def between(values, sample):
    """``values`` at a fractional index."""
    first = min(int(sample), len(values) - 1)
    second = min(first + 1, len(values) - 1)
    return values[first] + (sample - first) * (values[second].astype(float) - values[first])


class Episode:
    """The recorded solve with its display geometry, independent of cameras and shots.

    ``record`` holds K samples in the world frame, in metres: ``times``; ``rind_x`` and ``rind_in_x`` (K, P, 3), the
    rind's outer and inner nodes; ``flesh_x`` (K, N, 3); ``joints`` (K, n), named by ``joint_names``. Constant:
    ``rind_rest`` (P, 3), the outer nodes at rest in the fruit's frame (z to the crown, the stem at -z);
    ``rind_parent``, each node's index before splitting; ``rind_faces`` and ``flesh_faces``.
    Free rind records include ``rind_interface_nodes`` (edge, end, side) and
    ``rind_break_s`` (edge, layer, end), the first full failures in seconds (+inf if intact).
    """

    def __init__(self, record, maps):
        self.times, self.rind_x, self.flesh_x = record['times'], record['rind_x'], record['flesh_x']
        self.rind_in_x, self._joints = record['rind_in_x'], dict(joint_names=record['joint_names'], q=record['joints'])
        self.robot = RobotVisuals(yaml.safe_load((ROOT / 'configs/courier_bag.yaml').read_text()))
        rest, relief = record['rind_rest'].astype(float), np.load(maps['relief'])
        thickness = np.linalg.norm(self.rind_x[0] - self.rind_in_x[0], axis=1).mean()
        breaks = None
        if 'rind_interface_nodes' in record:
            # Every free prism has three private columns, numbered face * 3 + corner.
            neighbours = record['rind_interface_nodes'][:, 0] // 3
            when = record['rind_break_s'].max(axis=(1, 2))
            failed = np.isfinite(when)
            breaks = neighbours[failed], when[failed]
        self.rind = CutRind(rest, thickness, record['rind_faces'], record['rind_parent'],
                            [*self.rind_x[::12], self.rind_x[-1]], relief, breaks)
        # The fruit frame at the start of the record gives the flesh at rest.
        start, centre = self.rind_x[0].astype(float), rest.mean(0)
        turn = Rotation.align_vectors(rest - centre, start - start.mean(0))[0]
        self.flesh_rest = turn.apply(self.flesh_x[0] - start.mean(0)) + centre
        self.flesh = Flesh(self.flesh_rest, record['flesh_faces'], np.load(maps['flesh']))
        self.seed = seed()
        self.relief = relief

    def surfaces(self, sample):
        """The fruit's display meshes at a sample, which may lie between two recorded ones."""
        now = between(self.flesh_x, sample)
        turn = Rotation.align_vectors(now - now.mean(0), self.flesh_rest - self.flesh_rest.mean(0))[0]
        points, faces, normals, uv = self.seed.moved(now.mean(0), turn.as_matrix())
        skin = self.rind.evaluate(between(self.rind_x, sample), between(self.rind_in_x, sample), between(self.times, sample))
        return (*skin, self.flesh.evaluate(now),
                ('Seed', points, faces, uv, normals))

    def robot_poses(self, samples):
        """(samples, parts, 4, 4) world poses of the robot's parts."""
        moments, index = np.unique(samples, return_inverse=True)
        joints = self._joints | {'q': np.stack([between(self._joints['q'], moment) for moment in moments])}
        return self.robot.poses(joints, range(len(moments)))[index]

    def fruit_centre(self, sample):
        return self.flesh_x[sample].mean(0)


def author_set(folder, episode, maps):
    """Everything that keeps its shape: materials, kitchen, whole fruit and the robot's links. Returns the stage file."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'set.usdc'
    stage = new_stage(path)
    looks = Looks(stage, maps)
    Kitchen(stage, looks).build(whole_fruit(episode.relief))
    for part in episode.robot.parts:
        _link(stage, _link_path(part), part, looks)
    stage.GetRootLayer().Save()
    return path


def author_shot(path, scene, episode, samples, camera, *, fps, sun, card=None):
    """Write ``samples`` (record indices) as consecutive frames seen by ``camera``; returns stage and light layer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stage, lights = new_stage(path, frames=len(samples), fps=fps), new_stage(path.with_name('lights.usda'))
    stage.GetRootLayer().subLayerPaths = [str(scene)]
    looks = dict(Skin='rind_0', Membrane='membrane', Tear='section', Aril='aril', Seed='seed')
    meshes = {}
    for frame, sample in enumerate(samples):
        for name, points, faces, uv, normals in episode.surfaces(sample):
            if not len(faces):
                continue
            if frame == 0:
                look = UsdShade.Material.Get(stage, f'/World/Looks/{looks[name]}')
                meshes[name] = write_mesh(stage, f'/World/Fruit/{name}', points, faces, normals, uv, look)
            set_points(meshes[name], points, normals, frame)
    for part, poses in zip(episode.robot.parts, episode.robot_poses(samples).transpose(1, 0, 2, 3)):
        move = UsdGeom.Xform.Define(stage, _link_path(part)).AddTransformOp()
        for frame, pose in enumerate(poses):
            move.Set(matrix(pose.astype(float)), frame)
    Kitchen.light(lights, sun, card)
    film_camera(stage, '/World/camera', **camera)
    for layer in (stage, lights):
        layer.GetRootLayer().Save()
    return path, path.with_name('lights.usda')


def whole_fruit(relief, level=5):
    """An unopened fruit, centred, with a radius near one."""
    sphere = trimesh.creation.icosphere(subdivisions=level)
    d, faces = np.asarray(sphere.vertices), np.asarray(sphere.faces)
    v = d * (.97 + sample(relief, d) / RADIUS)[:, None] * [1.02, .96, 1.06]
    v[:, 2] -= .05 * d[:, 2] ** 2
    return Part(v, faces, vertex_normals(v, faces), cube_uv(d[faces]))


def seed():
    """The stone inside the flesh, which only shows as a shade through it."""
    sphere = trimesh.creation.icosphere(subdivisions=4)
    d, faces = np.asarray(sphere.vertices), np.asarray(sphere.faces)
    v = d * [.0056, .0050, .0092] - [0, 0, .0014]
    return Part(v, faces, vertex_normals(v, faces), cube_uv(d[faces]))


def _link_path(part):
    return '/World/Robot/' + ''.join(c if c.isalnum() else '_' for c in part.name.replace('robot/', ''))


def _link(stage, path, part, looks):
    """One rigid part, its faces sorted by finish: white, grey and dark FR3 shells, the Wave's shells, joints and pads."""
    v, f = np.asarray(part.vertices, float), np.asarray(part.faces)
    colour = unprinted(v, f, np.asarray(part.vertex_colors, float)[:, :3][f].mean(1))
    everything = np.ones(len(f), bool)
    if 'elastomer' in part.name or (colour[0, 1] > .9 and colour[0, 0] < .3):
        zones = (looks.hand_rubber, everything),
    elif '_sharpa/' in part.name:
        under = everything if 'wrist' in part.name or 'MCP_VL' in part.name else covered(v, f)
        zones = (looks.hand_shell, ~under), (looks.hand_joint, under)
    elif 'dual_arm_base' in part.name:
        zones = (looks.carrier, everything),
    else:
        tone, lamp = colour.mean(1), np.ptp(colour, axis=1) > .2
        dark, bright = (tone < .3) | lamp, (tone >= .8) & ~lamp
        zones = (looks.arm_dark, dark), (looks.arm_grey, ~dark & ~bright), (looks.arm_white, bright)
    UsdGeom.Xform.Define(stage, path)
    normals = crease_normals(v, f, 32.)
    for k, (material, mine) in enumerate(zones):
        if mine.any():
            used, index = np.unique(f[mine], return_inverse=True)
            write_mesh(stage, f'{path}/mesh{k}', v[used], index.reshape(-1, 3), normals[mine], material=material)
