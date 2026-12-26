"""Feedback for the approved tear. Visual poses are reconstructed only on request."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from litchisim.engine.robot.workcell.fr3_device import Arm, D, Joints, arm_from_carrier, forward, solve

wp.set_module_options({"enable_backward": False})


@wp.struct
class Track:
    arm: Arm
    target: wp.array(dtype=wp.transformd)
    blend: wp.array(dtype=wp.vec3d)
    moving: wp.array(dtype=int)
    samples: wp.array(dtype=int)
    measured: wp.array(dtype=int)
    corrections: wp.array(dtype=wp.vec3d)
    aim: wp.vec3d
    cap: D
    tab: wp.array(dtype=int)
    average: int
    hold: wp.array(dtype=int)
    choice: wp.array(dtype=int)
    threshold: D
    joints: wp.array(dtype=Joints)
    flange: wp.array(dtype=wp.transformd)
    failed: wp.array(dtype=int)


@wp.kernel
def _update(track: Track, frame: int, points: wp.array2d(dtype=wp.vec3),
            force: wp.array(dtype=float), count: wp.array(dtype=int),
            contacts: wp.array2d(dtype=D)):
    # Match the force resolution used for the original hold decision (N).
    for i in range(3):
        contacts[frame, i * 2] = wp.round(D(force[i]) * D(100.0)) / D(100.0)
        contacts[frame, i * 2 + 1] = D(count[i])
    pads = contacts[frame, 2]
    if (track.hold[0] < 0 and track.choice[frame] != 0 and pads >= D(3.0)
            and pads + contacts[frame, 4] >= track.threshold):
        track.hold[0] = frame

    sample = track.samples[frame]
    if sample >= 0:
        start = wp.max(frame + 1 - track.average, 0)
        real = wp.vec3()
        for t in range(start, frame + 1):
            center = wp.vec3()
            for k in range(track.tab.shape[0]):
                center = center + points[t, track.tab[k]]
            real = real + center / float(track.tab.shape[0])
        delta = wp.vec3d(real / float(frame + 1 - start)) - track.aim
        if wp.length(delta) > track.cap:
            delta = wp.normalize(delta) * track.cap
        track.corrections[sample] = delta
        track.measured[0] = sample + 1

    # A new sample has zero blend at this frame. Recompute both upcoming
    # interpolation endpoints, including the next one for clock round-off.
    for f in range(frame + 1, wp.min(frame + 3, track.target.shape[0])):
        offset = wp.vec3d()
        prev = wp.vec3d()
        for i in range(3):
            where = track.corrections[i]
            if i < track.measured[0]:
                offset = offset + (where - prev) * track.blend[f][i]
            prev = where
        q = track.joints[f]
        if track.moving[f] != 0 or wp.length_sq(offset) > D(0.0):
            target = track.target[f]
            shifted = wp.transformd(wp.transform_get_translation(target) + offset,
                                    wp.transform_get_rotation(target))
            q, ok = solve(track.arm, shifted, track.joints[f - 1], 900)
            if not ok:
                track.failed[0] = f
        track.joints[f] = q
        flange, jac = forward(track.arm, q)
        track.flange[f] = flange


@wp.kernel
def _pose(track: Track, frame: int, indices: wp.array2d(dtype=int), right: wp.array(dtype=int),
          local: wp.array2d(dtype=wp.transformd), preroll: int, poses: wp.array2d(dtype=wp.transform)):
    k, i = wp.tid()
    f = frame + 1 + k
    if f >= track.joints.shape[0]:
        return
    choice = int(0)
    if track.hold[0] >= 0:
        choice = track.choice[track.hold[0]]
    value = track.flange[f] * local[indices[choice, f], i]
    poses[preroll + f, right[i]] = wp.transform(wp.vec3(wp.transform_get_translation(value)),
                                                wp.quat(wp.transform_get_rotation(value)))


@wp.kernel
def _record(q: wp.array(dtype=wp.vec3), records: wp.array2d(dtype=wp.vec3), frame: int,
            invalid: wp.array(dtype=int)):
    i = wp.tid()
    records[frame, i] = q[i]
    if not wp.isfinite(q[i]):
        wp.atomic_min(invalid, 0, frame)


def _hand_tables(kin, solids, closing, build_hand, fps):
    """Tabulate commanded finger positions relative to the right flange.

    Each distinct pre-release closing is eligible for the force latch.
    Compress repeated postures across frames and choices.
    """
    eligible = (closing > 0.0) & (np.arange(len(closing)) / fps < 3.0)
    levels, ids = np.unique(closing[eligible], return_inverse=True)
    choice = np.zeros(len(closing), np.int32)
    choice[eligible] = ids + 1
    commands = np.stack([build_hand(x) for x in np.r_[1., levels]])
    postures, indices = np.unique(commands.reshape(-1, commands.shape[-1]), axis=0, return_inverse=True)
    indices = indices.reshape(commands.shape[:2]).astype(np.int32)
    right = np.array([i for i, s in enumerate(solids) if s.side == "right"], dtype=np.int32)
    if not len(right) or any(solids[i].source != "right_hand_geom" for i in right):
        raise ValueError("expected right Wave hand meshes")
    data, link = kin.carrier_data, kin.right_link8_id
    base = Rotation.from_matrix(data.xmat[link].reshape(3, 3)).inv()
    origin = data.xpos[link].copy()
    local = np.empty((len(postures), len(right), 7))
    for j, q in enumerate(postures):
        kin.set_right_hand_q(q)
        for k, i in enumerate(right):
            rot, pos = kin.solid_pose(solids[i])
            local[j, k, :3] = base.apply(pos - origin)
            local[j, k, 3:] = (base * Rotation.from_matrix(rot)).as_quat()
    return commands, choice, right, indices, local

class DeviceShot:
    """Frame-to-frame CUDA controller and recorder for the workcell on the box."""

    def __init__(self, sim, n, left_hand, closing, build_hand, targets, moving,
                 look_frames, blend, tab, aim, limit, average, threshold):
        self.sim, self.n, self.dev = sim, n, sim.device
        if not self.dev.is_cuda:
            raise ValueError("the animated courier shot requires CUDA")
        self.chor = sim.chor
        kin = self.chor.cell.kin
        self.left_hand = left_hand
        self.closing = closing
        self.p = self.chor.preroll
        self.commands, self.choice, right, indices, local = _hand_tables(
            kin, self.chor.solids, closing, build_hand, sim.fps)
        self.indices = wp.array(indices, dtype=int, device=self.dev)
        self.right = wp.array(right, dtype=int, device=self.dev)
        self.local = wp.array(local, dtype=wp.transformd, device=self.dev)
        samples = np.full(len(targets), -1, np.int32)
        samples[look_frames] = np.arange(3)
        if not len(tab) or not np.isfinite(aim).all() or len(np.unique(look_frames)) != 3:
            raise ValueError("invalid tab measurement or frame rate")
        self.track = t = Track()
        t.arm = arm_from_carrier(kin, "right", self.dev)
        t.target = wp.array(targets, dtype=wp.transformd, device=self.dev)
        t.moving = wp.array(moving, dtype=int, device=self.dev)
        t.blend = wp.array(blend, dtype=wp.vec3d, device=self.dev)
        t.samples = wp.array(samples, dtype=int, device=self.dev)
        t.measured = wp.zeros(1, dtype=int, device=self.dev)
        t.corrections = wp.zeros(3, dtype=wp.vec3d, device=self.dev)
        t.aim = wp.vec3d(*aim)
        t.cap = float(limit)
        t.tab = wp.array(tab, dtype=int, device=self.dev)
        t.average = average
        t.choice = wp.array(self.choice, dtype=int, device=self.dev)
        t.hold = wp.full(1, -1, dtype=int, device=self.dev)
        t.threshold = float(threshold)
        t.joints = wp.array(self.chor.joints[self.p:, 7:], dtype=Joints, device=self.dev)
        t.failed = wp.full(1, -1, dtype=int, device=self.dev)
        t.flange = wp.empty(len(targets), dtype=wp.transformd, device=self.dev)
        self.invalid = wp.full(1, n, dtype=int, device=self.dev)
        self.points = wp.empty((n, sim.model.particle_count), dtype=wp.vec3, device=self.dev)
        self.damage = wp.empty((n, len(sim.damage)), dtype=float, device=self.dev)
        self.contacts = wp.empty((n, 6), dtype=D, device=self.dev)
        self.surface_normal_n = wp.empty((n, 3), dtype=float, device=self.dev)
        self.surface_count = wp.empty((n, 3), dtype=int, device=self.dev)
        self.surface_reaction_n = wp.empty((n, 3), dtype=wp.vec3, device=self.dev)
        self.frames = 0
        sim.device_track = True

    def advance(self, f):
        sim = self.sim
        if f != sim.frame or f != self.frames or f >= self.n:
            raise ValueError("courier frames must advance in order after preroll")
        wp.launch(_record, sim.model.particle_count, inputs=[sim.state[0].particle_q, self.points,
                  f, self.invalid], device=self.dev)
        wp.copy(self.damage[f], sim.damage)
        sim.measure_loads(surface=(self.surface_normal_n[f], self.surface_count[f], self.surface_reaction_n[f]))
        wp.launch(_update, 1, inputs=[self.track, f, self.points, sim._squeeze,
                  sim._touching, self.contacts], device=self.dev)
        wp.launch(_pose, (2, len(self.right)), inputs=[self.track, f, self.indices,
                  self.right, self.local, self.p, sim._body_poses], device=self.dev)
        if f < self.n - 1:
            sim._advance()
        self.frames += 1
        return True

    def validate(self):
        invalid, failed = int(self.invalid.numpy()[0]), int(self.track.failed.numpy()[0])
        if invalid < self.frames:
            raise FloatingPointError(f"non-finite particle at frame {invalid}")
        if failed >= 0:
            raise RuntimeError(f"right arm IK failed at frame {failed}")

    def _visual(self, start, end):
        # Rendering and final export only. Reconstruct all visual transforms
        # from the recorded joints, never feed them back to the controller.
        q = self.track.joints.numpy()[start:end]
        picked = int(self.track.hold.numpy()[0])
        kin = self.chor.cell.kin
        for f in range(start, end):
            row = self.p + f
            choice = self.choice[picked] if 0 <= picked < f else 0
            self.chor.joints[row, 7:] = q[f - start]
            kin.set_dual_arm_q(self.chor.joints[row, :7], q[f - start])
            kin.set_dual_hand_q(self.left_hand, self.commands[choice, f])
            for k, part in enumerate(self.chor.parts):
                p, rot = kin.visual_pose(part)
                self.chor.visual[row, k, :3, :3] = Rotation.from_quat(rot).as_matrix()
                self.chor.visual[row, k, :3, 3] = p
        return self.chor.visual[self.p + start:self.p + end]

    def display(self, f):
        self.validate()
        return self._visual(f, f + 1)[0]

    def trace(self):
        self.validate()
        n = self.frames
        sim = self.sim
        sim.preroll_broken = int((sim.initial_damage.numpy() >= 1.0).sum())
        q = self.points.numpy()[:n]
        picked = int(self.track.hold.numpy()[0])
        hold = None if picked < 0 else (picked, float(self.closing[picked]))
        self.chor.solid_q[self.p:self.p + n] = sim._body_poses.numpy()[self.p:self.p + n]
        self._visual(0, n)
        return (q[:, sim.film0:], q[:, :sim.film0], self.damage.numpy()[:n],
                self.contacts.numpy()[:n], hold)
