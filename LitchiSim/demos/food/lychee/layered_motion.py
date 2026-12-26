"""Prescribed double-precision inputs for the scanned-rind scene."""
import math

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp


@wp.struct
class _Track:
    relative: wp.array[wp.mat33d]
    shift: wp.array[wp.vec3d]
    acceleration: wp.array[wp.vec3d]
    rotation: wp.array[wp.mat33d]
    offset: wp.array[wp.vec3d]
    pads: wp.array2d[wp.vec4d]
    orientations: wp.array2d[wp.mat33d]
    phase: wp.array2d[int]
    grip: wp.array2d[wp.float64]


@wp.kernel
def _drive(
    track: _Track, sample: int,
    q: wp.array[wp.vec3d], v: wp.array[wp.vec3d], mass: wp.array[wp.float64],
    force: wp.array[wp.vec3d], rotation: wp.array[wp.mat33d], offset: wp.array[wp.vec3d],
    pads: wp.array[wp.vec4d], orientations: wp.array[wp.mat33d],
    phase: wp.array[int], grip: wp.array[wp.float64],
):
    i = wp.tid()
    if i < q.shape[0]:
        if sample > 0:
            q[i] = track.relative[sample] * q[i] + track.shift[sample]
            v[i] = track.relative[sample] * v[i]
        force[i] = mass[i] * track.acceleration[sample]
    if i == 0:
        rotation[0] = track.rotation[sample]
        offset[0] = track.offset[sample]
    if i < pads.shape[0]:
        pads[i] = track.pads[sample, i]
        orientations[i] = track.orientations[sample, i]
        phase[i] = track.phase[sample, i]
        grip[i] = track.grip[sample, i]


def _times(task):
    duration = float(task.cfg["sim"]["duration"])
    if not math.isfinite(duration) or duration <= 0.:
        raise ValueError("positive finite duration required")
    # Accumulate in the same order as DeviceLayeredFEM.step. Multiplication
    # by a frame number can move capture or release across a boundary.
    times = [0.]
    for _ in range(math.ceil(duration / task.dt)):
        count = task.step_subdivisions(times[-1])
        for _ in range(count):
            times.append(times[-1] + task.dt / count)
    return np.asarray(times, dtype=np.float64)


def _poses(scene, name, times):
    positions, quaternions = zip(*(scene.pose(name, t) for t in times))
    return np.asarray(positions), Rotation.from_quat(np.asarray(quaternions))


def prepare(task):
    """Sample only exogenous inputs. Patch ownership and forces use live state."""
    times = _times(task)
    centers, current = _poses(task.scene, "ke", times)
    inverse = current.inv()
    relative = np.concatenate((np.eye(3)[None], (inverse[1:] * current[:-1]).as_matrix()))
    shift = np.vstack((np.zeros(3), inverse[1:].apply(centers[:-1] - centers[1:])))
    p = task.parameters
    acceleration = inverse.apply(np.asarray(p.get("gravity_m_s2", [0., 0., 0.]), dtype=float))
    release = float(p["release_s"])
    factor = np.ones(len(times))
    if task.release_ramp > 0.:
        u = np.clip((release - times) / task.release_ramp, 0., 1.)
        factor = u * u * (3. - 2. * u)
    pads = np.empty((len(times), len(task.pad_ids), 4))
    rotations = np.empty((*pads.shape[:2], 3, 3))
    phases = np.empty(pads.shape[:2], dtype=np.int32)
    grip = np.ones(pads.shape[:2])
    for j, (name, point, pad) in enumerate(zip(task.pad_names, task.pad_centers, task.pad_ids, strict=True)):
        position, rotation = _poses(task.scene, name, times)
        pads[:, j, :3] = inverse.apply(rotation.apply(point) + position - centers)
        pads[:, j, 3] = p["pad_radius_m"]
        rotations[:, j] = (inverse * rotation).as_matrix()
        phases[:, j] = np.where(times <= p["capture_until_s"], 1, 2)
        if pad.startswith("peel_"):
            phases[times >= release, j] = 3
            grip[:, j] = factor

    track = _Track()
    with wp.ScopedDevice(task.solver.device):
        track.relative = wp.array(relative, dtype=wp.mat33d)
        track.shift = wp.array(shift, dtype=wp.vec3d)
        track.acceleration = wp.array(acceleration, dtype=wp.vec3d)
        track.rotation = wp.array(current.as_matrix(), dtype=wp.mat33d)
        track.offset = wp.array(centers, dtype=wp.vec3d)
        track.pads = wp.array(pads, dtype=wp.vec4d)
        track.orientations = wp.array(rotations, dtype=wp.mat33d)
        track.phase = wp.array(phases, dtype=int)
        track.grip = wp.array(grip, dtype=wp.float64)
        if task.environment is None:
            target = (wp.empty(1, dtype=wp.mat33d), wp.empty(1, dtype=wp.vec3d))
        else:
            target = (task.environment.rotation, task.environment.offset)
    return track, target


def drive(task, sample):
    solver = task.solver
    track, target = task.motion
    if not 0 <= sample < len(track.offset):
        raise IndexError("requested a motion sample beyond the configured episode")
    wp.launch(_drive, max(len(solver.q), len(solver.pads)), inputs=[
        track, sample, solver.q, solver.v, solver.mass, solver.external_force, *target,
        solver.pads, solver.pad_rotation, solver.pad_phase, solver.grip_scale,
    ], device=solver.device)
