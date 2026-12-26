"""The spoon's planned path: smooth keyframed bowl poses in the cup frame (the robot follows it by IK)."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation


class SpoonPath:
    """Monotone cubic (C1, no overshoot) interpolation of ``spoon_path.keys``.

    Each key is ``[t, s, l, z, pitch_deg, roll_deg]``: ``s`` along the drag direction (the spoon tip's heading,
    world yaw ``spoon_path.yaw_deg``) and ``l`` to its left, both from the cup axis, ``z`` above the cup base; pitch
    turns the tip down, roll turns the bowl about its long axis.
    """

    def __init__(self, cfg):
        spec = cfg['spoon_path']
        keys = np.asarray(spec['keys'], float)
        if keys.ndim != 2 or keys.shape[1] != 6 or np.any(np.diff(keys[:, 0]) <= 0):
            raise ValueError('spoon_path.keys must be rows [t, s, l, z, pitch, roll] with increasing t')
        self.t0, self.t1 = float(keys[0, 0]), float(keys[-1, 0])
        self.curve = PchipInterpolator(keys[:, 0], keys[:, 1:], axis=0)
        yaw = np.deg2rad(spec['yaw_deg'])
        self.heading = Rotation.from_euler('z', yaw)
        self.origin = np.asarray(cfg['cup']['position'], float)

    def pose(self, t):
        s, l, z, pitch, roll = self.curve(np.clip(t, self.t0, self.t1))
        T = np.eye(4)
        rotation = self.heading*Rotation.from_euler('y', pitch, degrees=True)*Rotation.from_euler('x', roll, degrees=True)
        T[:3, :3] = rotation.as_matrix()
        T[:3, 3] = self.origin+self.heading.apply([s, l, 0.])+[0., 0., z]
        return T
