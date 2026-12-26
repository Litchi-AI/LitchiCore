"""Textured character skin and motion references on the same Newton contract."""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .control import smooth


class RiggedHuman:
    model_type = 'textured rigged character'

    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f'Missing human runtime pack: {self.path}. '
                                    'Run: litchisim demo assets digital-human --fetch')
        payload = self.path.read_bytes()
        if payload.startswith(b'version https://git-lfs.github.com/spec/v1'):
            raise ValueError('Human runtime pack is a Git LFS pointer. '
                             'Run: litchisim demo assets digital-human --fetch')
        self.sha256 = hashlib.sha256(payload).hexdigest()
        with np.load(self.path, allow_pickle=False) as data:
            self.data = {k:np.array(data[k]) for k in data.files}
        self.rest = np.asarray(self.data['vertices'], np.float32)
        self.rest_normals = np.asarray(self.data['normals'], np.float32)
        self.weights = np.asarray(self.data['weights'], np.float32)
        self.joints = self.data['joints']
        self.parents = self.data['parents']
        self.texcoords = self.data['texcoords']
        self.part_ends = self.data['part_ends']
        self.part_names = self.data['part_names']
        self.part_tints = self.data['part_tints']
        self.count = 22
        if (self.rest.shape[1:] != (3,) or self.joints.shape != (22, 3)
                or self.weights.shape != (len(self.rest), 22)
                or self.rest_normals.shape != self.rest.shape
                or self.texcoords.shape != (len(self.rest), 2)
                or len(self.rest) % 3 or self.part_ends[-1] != len(self.rest)
                or not np.allclose(self.weights.sum(1), 1., atol=2e-4)):
            raise ValueError('invalid textured human pack')
        if not all(np.isfinite(a).all() for a in (self.rest, self.weights, self.joints, self.rest_normals, self.texcoords)):
            raise ValueError('nonfinite textured human pack')
        if (np.any(self.weights < 0) or np.any(np.diff(self.part_ends) <= 0)
                or np.any(self.part_ends % 3)):
            raise ValueError('invalid character parts or weights')
        if (self.part_tints.shape != (len(self.part_names), 3)
                or not np.isfinite(self.part_tints).all() or np.any(self.part_tints < 0)):
            raise ValueError('invalid character material tints')
        for name in ('idle', 'walk', 'wave'):
            q, bob, fps = (self.data[name+'_q'], self.data[name+'_bob'], float(self.data[name+'_fps']))
            if (q.ndim != 2 or q.shape[1] != 69 or len(q) < 2
                    or bob.shape != (len(q),) or not np.isfinite(q).all()
                    or not np.isfinite(bob).all() or not np.isfinite(fps) or fps <= 0):
                raise ValueError(f'invalid {name} reference clip')
        self.pelvis_height = -float(self.rest[:, 2].min())+.008
        self.texture = np.array(Image.open(self.path.parent/'albedo.png').convert('RGB'))

    def part_texture(self, index):
        # USD/MDL stores the clothing tint separately from the grayscale atlas.
        srgb = self.texture.astype(np.float32)/255.
        linear = np.where(srgb <= .04045, srgb/12.92, ((srgb+.055)/1.055)**2.4)
        linear *= self.part_tints[index]
        color = np.where(linear <= .0031308, linear*12.92, 1.055*np.maximum(linear, 0)**(1/2.4)-.055)
        return (np.clip(color, 0, 1)*255+.5).astype(np.uint8)

    def surface(self, poses):
        poses = np.asarray(poses)
        if poses.shape != (22, 7) or not np.isfinite(poses).all():
            raise ValueError('expected 22 finite physics body poses')
        r = Rotation.from_quat(poses[:, 3:]).as_matrix()
        t = poses[:, :3]-np.einsum('jcd,jd->jc', r, self.joints)
        blended = np.einsum('vj,jcd->vcd', self.weights, r)
        vertices = np.einsum('vcd,vd->vc', blended, self.rest)+self.weights @ t
        normals = np.einsum('vcd,vd->vc', blended, self.rest_normals)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
        return vertices.astype(np.float32), normals.astype(np.float32)

    def vertices(self, poses):
        return self.surface(poses)[0]


class ClipBehavior:
    """Blend external idle/walk/wave references; pelvis remains assisted."""
    def __init__(self, human, distance=2.8):
        if not np.isfinite(distance) or not 0 < distance <= 3.:
            raise ValueError('task.distance must be in (0, 3] metres')
        self.human = human
        self.distance = float(distance)
        self.start_y = 1.4
        self.height = human.pelvis_height

    @staticmethod
    def phase(t):
        if t < .6: return 'stand'
        if t < 6.6: return 'walk'
        if t < 7.4: return 'turn'
        if t < 10.4: return 'wave'
        return 'stand_finished'

    def _clip(self, name, time):
        data = self.human.data
        rows = data[name+'_q']
        duration = (len(rows)-1)/float(data[name+'_fps'])
        frame = (time % duration)*float(data[name+'_fps'])
        lo = min(int(frame), len(rows)-2)
        amount = frame-lo
        q = rows[lo]*(1-amount)+rows[lo+1]*amount
        bob = data[name+'_bob']
        return q.copy(), float(bob[lo]*(1-amount)+bob[lo+1]*amount)

    def sample(self, t):
        progress = np.clip((t-.6)/6., 0., 1.)
        distance = self.distance*(progress-np.sin(2*np.pi*progress)/(2*np.pi))
        walk_amount = smooth((t-.6)/.55)*(1-smooth((t-6.05)/.55))
        idle, idle_bob = self._clip('idle', t)
        walk, walk_bob = self._clip('walk', distance/.68)
        q = idle*(1-walk_amount)+walk*walk_amount
        bob = idle_bob*(1-walk_amount)+walk_bob*walk_amount
        if t > 7.4:
            wave, wave_bob = self._clip('wave', max(t-7.4, 0.))
            amount = smooth((t-7.4)/.45)*(1-smooth((t-10.)/.4))
            q = q*(1-amount)+wave*amount
            bob = bob*(1-amount)+wave_bob*amount
        q[:3] = (0., self.start_y-distance, self.height+bob)
        q[5] += .45*smooth((t-6.6)/.8)
        return q.astype(np.float32)
