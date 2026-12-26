"""Check CUDA tab tracking and the force latch on the published courier shot.

Run with python -m benchmarks.check_courier from the LitchiSim directory.
Check the published trace, the limited thumb trajectory and live VBD readings.
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
import yaml

from demos.household.courier_bag.device import _pose, _update
from demos.household.courier_bag.tools.physics_anim import _pinch_limit, make_shot


def check():
    for opening in (0.40, 0.55, 0.80):
        np.testing.assert_allclose((1.0 - _pinch_limit(opening)) * opening, 0.06424, atol=1.e-12)
    assert _pinch_limit(0.55) == 0.8832
    with np.testing.assert_raises(ValueError):
        _pinch_limit(0.05)
    cfg = yaml.safe_load(Path("configs/courier_bag.yaml").read_text())
    with np.load(cfg["render"]["look"]["record"]) as data:
        reference = data["solid_q"]
        readings = data["held"]
        points = np.concatenate([data["shirt"], data["film"]], axis=1)
    shot = make_shot(cfg["shot"]["anim"], cfg)
    a = shot.controller
    track = a.track
    assert a.dev.is_cuda and a.points.shape == points.shape[:2] and a.n == len(reference)
    a.points.assign(points)
    force = wp.array(np.ascontiguousarray(readings[:, ::2]), dtype=float, device=a.dev)
    count = wp.array(np.ascontiguousarray(readings[:, 1::2]), dtype=int, device=a.dev)

    def sample(f):
        wp.launch(_update, 1, inputs=[track, f, a.points, force[f], count[f], a.contacts], device=a.dev)
        wp.launch(_pose, (2, len(a.right)), inputs=[track, f, a.indices, a.right, a.local, a.p,
                  shot.sim._body_poses], device=a.dev)

    for frame in range(a.n):
        sample(frame)
    a.validate()
    np.testing.assert_array_equal(a.contacts.numpy(), readings)
    assert int(track.hold.numpy()[0]) == 65 and int(track.measured.numpy()[0]) == 3
    actual = shot.sim._body_poses.numpy()[a.p:]
    # Only the right thumb closes differently from the published motion. Check it
    # independently against the MJCF hand, retaining the trace for every other link.
    assert np.all(np.diff(a.closing[62:72]) > 0.) and .883 < a.closing[71] <= .8832
    expected = reference.copy()
    thumb = [k for k, body in enumerate(a.chor.solids) if body.side == "right" and "thumb" in body.name]
    kin, joints = a.chor.cell.kin, track.joints.numpy()
    for f in range(63, a.n):
        kin.set_dual_arm_q(a.chor.joints[a.p + f, :7], joints[f])
        kin.set_dual_hand_q(a.left_hand, a.commands[a.choice[65], f])
        for k in thumb:
            rot, pos = kin.solid_pose(a.chor.solids[k])
            expected[f, k, :3] = pos
            expected[f, k, 3:] = Rotation.from_matrix(rot).as_quat()
    assert np.linalg.norm(expected[65, thumb, :3] - reference[65, thumb, :3], axis=1).max() > .001
    distance = np.linalg.norm(actual[:, :, :3] - expected[:, :, :3], axis=2).max()
    x, y = (Rotation.from_quat(x[:, :, 3:].reshape(-1, 4)) for x in (actual, expected))
    angle = (x.inv() * y).magnitude().max()
    print("published controller with limited thumb", distance, angle)
    assert distance < 5.e-7 and angle < 2.e-6

    # A high load off the pads must not latch. An earlier pad contact must
    # change the closure and keep it latched even when the contact unloads.
    track.hold.fill_(-1)
    altered = np.zeros_like(readings[:, ::2])
    altered[60:62] = [[0., 2., 13.], [0., 7., 4.]]
    force.assign(altered)
    sample(60)
    assert int(track.hold.numpy()[0]) == -1
    sample(61)
    sample(62)
    assert int(track.hold.numpy()[0]) == 61
    assert a.closing[61] < a.closing[65]
    assert np.max(np.abs(shot.sim._body_poses.numpy()[a.p + 63, :, :3] - reference[63, :, :3])) > 1.e-5
    # Replay two saved configurations through collision detection and the controller.
    # No sensor values from the trace are injected into this check.
    sim = shot.sim
    state = sim.state[0]
    track.hold.fill_(-1)
    for f in (60, 65):
        state.particle_q.assign(points[f])
        state.body_q.assign(reference[f])
        sim.solver.rebuild_bvh(state)
        sim.pipeline.collide(state, sim.contacts)
        surface = (a.surface_normal_n[f], a.surface_count[f], a.surface_reaction_n[f])
        sim.measure_loads(surface=surface)
        wp.launch(_update, 1, inputs=[track, f, a.points, sim._squeeze, sim._touching, a.contacts], device=a.dev)
        current = a.contacts.numpy()[f]
        np.testing.assert_allclose(current[::2], surface[0].numpy(), atol=.006, rtol=1.e-5)
        np.testing.assert_array_equal(current[1::2], surface[1].numpy())
        assert np.isfinite(surface[2].numpy()).all()
        assert int(track.hold.numpy()[0]) == (-1 if f == 60 else f)
    print("PASS courier force and tab controller")


if __name__ == "__main__":
    check()
