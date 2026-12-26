"""SMPL/SMPL-H numeric adapter; model parameters remain external inputs.

SMPL: Loper et al., ACM TOG 2015. SMPL+H: Romero et al., ACM TOG 2017.
This implementation evaluates shape/pose blend shapes and linear blend skinning
from a user's existing numeric NPZ, without importing a reconstruction stack.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

# SMPL is Y-up/+Z forward. Public simulation coordinates are Z-up/-Y forward.
SMPL_TO_WORLD = np.array(((1., 0., 0.), (0., 0., -1.), (0., 1., 0.)))
BODY_NAMES = (
    'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee',
    'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot',
    'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder',
    'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist',
)


class HumanModel:
    def __init__(self, path: Path, betas=()):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(
                f'Human model not found: {self.path}. Set assets.model or '
                'LITCHISIM_SMPL_MODEL to an existing licensed numeric SMPL/SMPL-H NPZ.'
            )
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        with np.load(self.path, allow_pickle=False) as data:
            required = {'v_template', 'shapedirs', 'posedirs', 'weights',
                        'J_regressor', 'kintree_table', 'f'}
            if not required.issubset(data.files):
                raise ValueError(f'missing SMPL arrays: {sorted(required-set(data.files))}')
            template = np.asarray(data['v_template'], dtype=np.float64)
            shapedirs = np.asarray(data['shapedirs'], dtype=np.float64)
            self.posedirs = np.asarray(data['posedirs'], dtype=np.float64)
            self.weights = np.asarray(data['weights'], dtype=np.float64)
            regressor = np.asarray(data['J_regressor'], dtype=np.float64)
            tree = np.asarray(data['kintree_table'], dtype=np.int64)
            self.faces = np.asarray(data['f'], dtype=np.int32)
        n = len(template)
        count = self.weights.shape[1]
        if count not in (24, 52) or template.shape != (n, 3):
            raise ValueError('expected a numeric SMPL (24) or SMPL-H (52) model')
        if (shapedirs.ndim != 3 or shapedirs.shape[:2] != (n, 3)
                or self.posedirs.shape != (n, 3, (count-1)*9)
                or self.weights.shape != (n, count)
                or regressor.shape != (count, n) or tree.shape != (2, count)):
            raise ValueError('inconsistent SMPL array dimensions')
        coefficients = np.asarray(betas, dtype=float)
        if coefficients.ndim != 1 or len(coefficients) > shapedirs.shape[2]:
            raise ValueError('betas must fit the model shape basis')
        if not all(np.isfinite(a).all() for a in
                   (template, shapedirs, self.posedirs, self.weights, regressor, coefficients)):
            raise ValueError('SMPL inputs must contain finite numeric values')
        if (self.faces.ndim != 2 or self.faces.shape[1] != 3
                or self.faces.min() < 0 or self.faces.max() >= n
                or not np.allclose(self.weights.sum(1), 1., atol=1e-5)):
            raise ValueError('invalid SMPL topology or skinning weights')
        self.parents = tree[0].copy()
        self.parents[0] = -1
        if not np.array_equal(tree[1], np.arange(count)) or any(
                not 0 <= self.parents[j] < j for j in range(1, count)):
            raise ValueError('SMPL joints must be in parent-before-child order')
        self.vertices_smpl = template + np.einsum(
            'vck,k->vc', shapedirs[:, :, :len(coefficients)], coefficients)
        joints_smpl = regressor @ self.vertices_smpl
        self.joints = (joints_smpl-joints_smpl[0]) @ SMPL_TO_WORLD.T
        self.rest = (self.vertices_smpl-joints_smpl[0]) @ SMPL_TO_WORLD.T
        self.count = count
        self.pelvis_height = -float(self.rest[:, 2].min()) - .018
        self.colors = self._colors()

    def _colors(self):
        """Simple clothing colors on the body surface, not a clothing simulation."""
        dominant = self.weights.argmax(1)
        colors = np.tile((.60, .35, .23), (len(self.rest), 1))
        colors[np.isin(dominant, (0, 1, 2, 4, 5))] = (.085, .105, .15)
        colors[np.isin(dominant, (3, 6, 9, 13, 14, 16, 17))] = (.055, .25, .32)
        colors[np.isin(dominant, (7, 8, 10, 11))] = (.04, .045, .055)
        # Hair covers the crown and back; the face keeps the model's geometry.
        head = dominant == 15
        head_points = self.rest[head]
        if len(head_points):
            top = head_points[:, 2].max()
            colors[head & ((self.rest[:, 2] > top-.065)
                          | ((self.rest[:, 1] > self.joints[15, 1]+.012)
                             & (self.rest[:, 2] > top-.16)))] = (.045, .025, .018)
        return colors.astype(np.float32)

    def vertices(self, body_poses: np.ndarray):
        """Skin from actual physics joint frames, including SMPL pose correctives.

        The first 22 joints come from Newton. Hand/finger joints follow their
        wrists at their rest local rotations; fingers are not physical actuators.
        """
        body_poses = np.asarray(body_poses)
        if body_poses.shape != (22, 7) or not np.isfinite(body_poses).all():
            raise ValueError('expected 22 finite Newton body poses in xyz/xyzw order')
        rotation = np.empty((self.count, 3, 3))
        position = np.empty((self.count, 3))
        rotation[:22] = Rotation.from_quat(body_poses[:, 3:]).as_matrix()
        position[:22] = body_poses[:, :3]
        for j in range(22, self.count):
            p = self.parents[j]
            rotation[j] = rotation[p]
            position[j] = position[p]+rotation[p] @ (self.joints[j]-self.joints[p])
        local = np.tile(np.eye(3), (self.count-1, 1, 1))
        for j in range(1, self.count):
            local[j-1] = SMPL_TO_WORLD.T @ rotation[self.parents[j]].T @ rotation[j] @ SMPL_TO_WORLD
        corrective = np.einsum('vcp,p->vc', self.posedirs, (local-np.eye(3)).ravel())
        posed = self.rest + corrective @ SMPL_TO_WORLD.T
        transform_t = position-np.einsum('jcd,jd->jc', rotation, self.joints)
        blended_r = np.einsum('vj,jcd->vcd', self.weights, rotation)
        return (np.einsum('vcd,vd->vc', blended_r, posed)
                + self.weights @ transform_t).astype(np.float32)
