"""Check the two-way CUDA glue coupling using the real workcell and a metered slab."""
import time
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
import yaml

from demos.industrial.glue_two_boards.device_motion import Arm, D, Joints, forward, _track
from demos.industrial.glue_two_boards.scene import Shot
from litchisim.engine.backend.custom.device import cuda_device


def frame_check(stage, time):
    c = stage.cell
    r, g, x = c.gpu, stage.glue, stage.coupling
    r.observe()
    ids = ([r.s.lower] if c.release_vise else []) + [c.board]
    imposed = np.array([[.2, .1, -.3, .002, .003, -.003], [.1, .05, -.15, .001, .002, -.001]], np.float32)
    r.loads.assign(imposed)
    x.prepare(time)
    first = 0 if c.release_vise else 1
    body_pose, free = g.body_q.numpy(), g.body_qd.numpy()
    velocity_error = 0.
    for i, body in enumerate(ids):
        j = len(ids)-1-i
        pos, rot = c.body_pose(body)
        inertia = rot.as_matrix() @ np.diag(1./c.model.body_inertia[body]) @ rot.as_matrix().T
        linear, angular = c.body_velocity(body)
        expected = np.r_[linear - g.dt*imposed[j, :3]/c.model.body_mass[body],
                         angular - g.dt*(inertia@imposed[j, 3:])]
        velocity_error = max(velocity_error, float(np.max(np.abs(expected - free[first+i]))))
        np.testing.assert_allclose(expected, free[first+i], rtol=1.e-6, atol=1.e-7)
        np.testing.assert_allclose(pos, body_pose[first+i, :3], rtol=0., atol=2.e-7)
    # Reapply the same reaction. Net change should be zero on both bodies.
    force = np.zeros((g.n_bodies, 3), dtype=np.float32)
    force[first:first+len(ids)] = imposed[:len(ids), :3][::-1]
    g._f.assign(force)
    force[first:first+len(ids)] = imposed[:len(ids), 3:][::-1]
    g._t.assign(force)
    x.react()
    for i, body in enumerate(ids):
        linear, angular = c.body_velocity(body)
        np.testing.assert_allclose(np.r_[linear, angular], g.body_qd.numpy()[first+i], rtol=1.e-6, atol=1.e-7)
    if c.release_vise:
        cfg = stage.cfg
        np.testing.assert_allclose(body_pose[2, 0], cfg["jaw_open_m"]*.5, atol=1.e-8)
        np.testing.assert_allclose(free[2, 0], 1.875*cfg["jaw_open_m"]/cfg["release_s"], atol=1.e-7)
    else:
        np.testing.assert_allclose(body_pose[0, :3], stage.film.c, rtol=0., atol=2.e-7)
        np.testing.assert_array_equal(free[[0, 2]], 0.)
        np.testing.assert_array_equal(g.collider_mass.numpy()[[0, 2]], 0.)
        frame = x.data.frame.numpy()[0]
        for target, key in zip(c.tip(), ("nozzle", "axis", "flow_velocity"), strict=True):
            np.testing.assert_allclose(target, frame[key], rtol=1.e-6, atol=2.e-7)
    r.loads.zero_()
    g._f.zero_()
    g._t.zero_()
    return velocity_error


def transfer_check(stage, time, task, *, allow_empty=False):
    g = stage.glue
    assign = wp.array.assign

    def forbid(*args, **kwargs):
        raise AssertionError("readback or host rigid solve during coupled tick")

    def local(dst, src, *args, **kwargs):
        if dst.device.is_cuda and (not isinstance(src, wp.array) or src.device != dst.device):
            raise AssertionError("host feedback during coupled tick")
        return assign(dst, src, *args, **kwargs)

    with (patch.object(wp.array, "numpy", forbid), patch.object(wp.array, "assign", local),
          patch.object(mujoco, "mj_step", forbid), patch.object(mujoco, "mj_forward", forbid)):
        stage.coupling.step(time)
    stage.coupling.observe()
    c = stage.cell
    if (c.gpu.p.fault.numpy()[0] or (not g.active and not allow_empty)
            or g.active != int(np.count_nonzero(g.model.particle_flags.numpy()))):
        raise AssertionError(f"invalid {task} MPM stage or reservoir totals")
    return dict(live=g.active, emitted=g.emitted, allocated=g.allocated)


@wp.kernel
def _reference_targets(arm: Arm, targets: wp.array(dtype=wp.transformd)):
    i = wp.tid()
    q = arm.reference
    fraction = D(i+1)/D(targets.shape[0])
    q[3] += D(.004)+D(.016)*fraction
    q[5] -= D(.008)*fraction
    pose, jac = forward(arm, q)
    targets[i] = pose


@wp.kernel
def _feedback(arm: Arm, targets: wp.array(dtype=wp.transformd),
              goals: wp.array(dtype=Joints), errors: wp.array(dtype=D)):
    i = wp.tid()
    q, err = _track(arm, targets[i], arm.reference)
    goals[i] = q
    errors[i] = err


def bench_ik(shot, n):
    """Measure a single warm-started TCP tracking update per independent target."""
    arm = shot.controller.arm
    dev = shot.cell.gpu.device
    targets = wp.empty(n, dtype=wp.transformd, device=dev)
    goals = wp.empty(n, dtype=Joints, device=dev)
    errors = wp.empty(n, dtype=D, device=dev)
    wp.launch(_reference_targets, n, device=dev, inputs=[arm, targets])
    runs = []
    for width in (10, 64, 64, 64, 64, 64):
        wp.synchronize_device(dev)
        start = time.perf_counter()
        for _ in range(width):
            wp.launch(_feedback, n, device=dev, inputs=[arm, targets, goals, errors])
        wp.synchronize_device(dev)
        runs.append(time.perf_counter()-start)
    q = goals.numpy()
    e = errors.numpy()
    if (not np.isfinite(q).all() or not np.isfinite(e).all() or e.max() > .001
            or (q < np.array(arm.lower)-1.e-9).any() or (q > np.array(arm.upper)+1.e-9).any()):
        raise AssertionError("invalid bounded TCP trajectory")
    if len(np.unique(q, axis=0)) != n:
        raise AssertionError("duplicate solutions for distinct TCP targets")
    # Validate a subset against the actual MuJoCo kinematics and a separately
    # dispatched one-element solve. The objective permits multiple joint poses.
    reference = targets.numpy()
    fk_max = 0.
    q_ref = shot.cell.target.copy()
    link = shot.cell.ik
    for j in set((0, n//2, n-1)):
        q_ref[shot.cell.arm["left"]] = q[j]
        link._forward(q_ref)
        pose = link._pose("left")
        rot = Rotation.from_quat(reference[j, 3:]) * Rotation.from_quat(pose[3:]).inv()
        delta = float(np.linalg.norm(reference[j, :3]-pose[:3]) + .05*rot.magnitude())
        np.testing.assert_allclose(delta, e[j], atol=1.e-12, rtol=1.e-6)
        fk_max = max(fk_max, delta)
        wp.launch(_feedback, 1, device=dev, inputs=[arm, targets[j:j+1], goals[:1], errors[:1]])
        np.testing.assert_allclose(q[j], goals[:1].numpy()[0], rtol=0., atol=1.e-12)
    median = float(np.median(runs[1:]))
    return dict(num_envs=n, device=dev.name, warmup=10, warmup_s=runs[0], window=64,
                windows_s=runs[1:], median_env_steps_s=64*n/median, median_batch_ms=1000.*median/64,
                output_peak_error_m=float(e.max()), checked_tcp_error_m=fk_max,
                input_output_bytes=n*(7+7+1)*8, peak_warp_pool_bytes=wp.get_mempool_used_mem_high(dev),
                scope="left FR3 bounded IK only, distinct TCP targets, no contacts or MPM")


def check_empty_reservoir(shot):
    """A film can take the last live particle before an outlet emits again."""
    from demos.industrial.glue_two_boards.device_coupling import _counts

    g, link = shot.glue, shot.coupling
    dev, store = g.model.device, link.exchange.s
    # Isolate the count update from geometry using a prescribed retirement.
    removed = g.active
    store.change.assign(np.array([[removed, 0, 0]], dtype=np.int32))
    wp.launch(_counts, 1, device=dev, inputs=[link.data, store, 0, g.spec.capacity])
    g.model.particle_flags.zero_()
    for buf in (g.state_0, g.state_1):
        buf.particle_q.fill_(wp.vec3(*g.park))
        buf.particle_qd.zero_()
    g._notify()
    g._tick = int(np.flatnonzero(g._program[1] == 0)[0])
    empty = transfer_check(shot, g._tick*g.dt, "empty", allow_empty=True)
    assert empty["live"] == 0 and empty["allocated"] == removed
    np.testing.assert_array_equal(g._f.numpy(), 0.)
    np.testing.assert_array_equal(g._t.numpy(), 0.)
    g._tick = int(np.flatnonzero(g._program[1])[1])
    resumed = transfer_check(shot, g._tick*g.dt, "refill")
    assert resumed["allocated"] == removed + resumed["live"]
    return dict(empty=empty, refill=resumed)


def run():
    cfg = yaml.safe_load(Path("configs/glue_two_boards.yaml").read_text())
    shot = Shot(cfg)
    glue = shot.glue
    outcome = dict(pressed_error=frame_check(shot, 0.))
    outcome['ik_only'] = [bench_ik(shot, n) for n in (1, 64, 512, 4096)]
    # Exercise the first nonzero pressure input without playing the approach.
    glue._tick = int(np.flatnonzero(glue._program[1])[0])
    outcome["press"] = transfer_check(shot, glue._tick*glue.dt, "press")
    if glue.active != glue.emitted:
        raise AssertionError("unexpected capture while boards are separated")
    outcome["exchange"] = check_empty_reservoir(shot)
    lift = shot.wet_lift
    # Exercise the command that is actually consumed at the phase boundary.
    shot.controller.begin(0.)
    previous = shot.cell.gpu
    last = previous.s.reference.numpy()[-1]
    mass = glue.collider_mass.numpy()
    assert mass[0] == mass[2] == 0. and mass[1] > 0.
    ledger = shot.coupling.data.ledger
    def forbid(*args, **kwargs):
        raise AssertionError("host transfer during vise release")

    with (patch.object(wp.array, "numpy", forbid), patch.object(wp.array, "assign", forbid),
          patch.object(mujoco, "mj_step", forbid), patch.object(mujoco, "mj_forward", forbid)):
        for control in (lift, shot.dry_lift):
            control.activate(shot.cell, ledger)
    for control in (lift, shot.dry_lift):
        c = control.controller
        qmap, vmap = (a.numpy() for a in c.maps)
        np.testing.assert_array_equal(c.rigid.data.qpos.numpy()[0, qmap], previous.data.qpos.numpy()[0])
        np.testing.assert_array_equal(c.rigid.data.qvel.numpy()[0, vmap], previous.data.qvel.numpy()[0])
        np.testing.assert_array_equal(c.inputs.start.numpy(), last)
        control.cell.ik._forward(last[:, 0].astype(float))
        ref = control.cell.ik._pose("left")
        actual = c.state.numpy()[0]["lift_start"]
        np.testing.assert_allclose(actual[:3], ref[:3], atol=2.e-7, rtol=0.)
        assert abs(actual[3:] @ ref[3:]) > 1. - 1.e-10
    np.testing.assert_array_equal(lift.coupling.data.ledger.numpy(), ledger.numpy())
    np.testing.assert_allclose(glue.collider_mass.numpy()[:2], lift.mass, rtol=1.e-6)
    np.testing.assert_allclose(glue.collider_inv_i.numpy()[0], np.linalg.inv(lift.inertia[0]), rtol=1.e-6)
    outcome["release"] = dict(joints=len(qmap), velocities=len(vmap), wet_and_dry=True)
    outcome["released_error"] = frame_check(lift, .5*cfg["lift"]["release_s"])
    outcome["lift"] = transfer_check(lift, 0., "release")
    return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    wp.config.use_precompiled_headers = False
    wp.init()
    wp.set_device(cuda_device(args.device))
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result)
