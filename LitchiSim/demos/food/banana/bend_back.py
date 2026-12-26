"""Retarget the stock pinch onto the source arm's seven revolute joints."""
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.spatial.transform import Rotation


def _joint_axes_and_pivots(scene, start):
    tracks = scene.arrays["transforms"]
    metadata = scene.meta["rigid_controller_info"]["controllers"]
    axes, pivots = [], []
    for joint in range(1, 8):
        name = f"Link-{joint}.001"
        child = scene.objects[name]["controller"]
        parent = scene.objects[f"Link-{joint-1}.001"]["controller"]
        parent_rotation = Rotation.from_matrix(tracks[:, parent, :3, :3])
        child_rotation = Rotation.from_matrix(tracks[:, child, :3, :3])
        relative = parent_rotation.inv() * child_rotation
        increments = (relative[0].inv() * relative).as_rotvec()
        # A revolute joint has a single axis in its link frame. Use the
        # best-resolved recorded increment and a consistent sign for the keyframes.
        axis = increments[np.linalg.norm(increments, axis=1).argmax()].copy()
        length = np.linalg.norm(axis)
        if length < 1e-4:
            raise ValueError(f"no measurable rotation for {name}")
        axis *= np.sign(axis[np.abs(axis).argmax()]) / length
        position, quat = scene.prescribed_pose(name, start)
        rotation = Rotation.from_quat(quat)
        axes.append(rotation.apply(axis))
        pivots.append(position + rotation.apply(metadata[str(child)]["origin_m"]))
    return np.asarray(axes), np.asarray(pivots)


def _joint_motion(times, angles):
    """Pass through intermediate poses and come to rest at the two ends."""
    # The shape-preserving slopes stop only a reversing joint. Shorter
    # tangents keep the stock fingertips close to their clearance-checked path.
    slopes = PchipInterpolator(times, angles, axis=0).derivative()(times)
    slopes *= 0.48
    slopes[[0, -1]] = 0.
    return CubicHermiteSpline(times, angles, slopes, axis=0)


def install_bend_back(scene, start, keyframes, rig):
    """Drive the arm and closed hand with native joint angles and optional tangents."""
    samples = np.asarray(keyframes, dtype=float)
    if (samples.ndim != 2 or samples.shape[1] not in (8, 15) or len(samples) < 2
            or not np.isfinite(samples).all() or np.any(samples[0, :8] != 0)
            or np.any(np.diff(samples[:, 0]) <= 0)):
        raise ValueError("expected increasing times, seven angles from rest and optional joint velocities")
    times = samples[:, 0]
    angles = np.deg2rad(samples[:, 1:8])
    if samples.shape[1] == 15:
        velocities = np.deg2rad(samples[:, 8:])
        if np.any(velocities[[0, -1]] != 0.):
            raise ValueError("the first and last poses must be at rest")
        motion = CubicHermiteSpline(times, angles, velocities, axis=0)
    else:
        motion = _joint_motion(times, angles)
    axes, pivots = _joint_axes_and_pivots(scene, start)

    @lru_cache(maxsize=2)
    def frames(t):
        elapsed = np.clip(t - start, 0., times[-1])
        offset = motion(elapsed)
        rotations = Rotation.from_rotvec(axes * offset[:, None]).as_matrix()
        cumulative = np.eye(4)
        poses = [(np.zeros(3), Rotation.identity())]
        for rotation, pivot in zip(rotations, pivots):
            hinge = np.eye(4)
            hinge[:3, :3] = rotation
            hinge[:3, 3] = pivot - rotation @ pivot
            cumulative = cumulative @ hinge
            poses.append((cumulative[:3, 3], Rotation.from_matrix(cumulative[:3, :3])))
        return poses

    for name, obj in scene.objects.items():
        if name.startswith("Link-") and name.endswith(".001"):
            joint = int(name.split("-")[1].split(".")[0])
        elif obj.get("rig") == rig:
            joint = 7
        else:
            continue
        position, quat = scene.prescribed_pose(name, start)
        rotation = Rotation.from_quat(quat)

        def pose(t, position=position, rotation=rotation, joint=joint):
            offset, delta = frames(t)[joint]
            return offset + delta.apply(position), (delta * rotation).as_quat()

        scene.pose_overrides[name] = pose
