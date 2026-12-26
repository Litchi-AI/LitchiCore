"""Check the two-arm grip controller against the calibrated source FK.

This benchmark isolates control and kinematics. The input poses, load
signals and initial joint positions are fixtures, not a cutting episode.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
import yaml

from demos.food.wax_apple_cut import scene
from demos.food.wax_apple_cut.device_control import Controller
from litchisim.engine.backend.custom.device import cuda_device


def fixture(cfg, dev):
    kin = scene.DualFr3SharpaKinematics(cfg["robot"])
    center = np.asarray(cfg["fruit"]["position"])
    m = scene._build_motion(cfg, kin, center)
    kin.set_dual_arm_q(m.default_left_q, m.knife_approach_q)
    kin.set_dual_hand_q(m.open_hand_q, m.knife_open_hand_q)
    options = cfg["knife"]
    mesh = scene._local_visual_mesh(scene._scene_mesh(Path(cfg["assets"]["knife"])),
                                   rotation_xyz_deg=tuple(options.get("mesh_rotation_xyz_deg", (0.,)*3)),
                                   scale=tuple(options.get("mesh_scale", (.45, .85, .55))))
    mesh.apply_scale(options.get("aligned_mesh_scale", (1.,)*3))
    mesh = scene._ergonomic_knife_handle(mesh, options)
    parts = {f"left_{j}": (j, None) for j in range(kin.hand.ngeom)}
    tools = {f"right_{j}": (j, None) for j in range(kin.right_hand.ngeom)}
    w = SimpleNamespace(kin=kin, driven_names=list(parts)+list(tools), hand_parts=parts, tool_parts=tools,
                        knife_mesh=mesh, cfg=cfg, dt=cfg["sim"]["dt"], options=cfg["contact"],
                        interval=SimpleNamespace(device=dev), initial_center=center)
    return w, m


def poses_for(w, m, n):
    # Use the measured controller's initial wrist-to-tool calibration.
    pose = w.kin.right_tcp_pose()
    world = scene._pose_matrix(pose[:3], pose[3:]) @ m.knife_from_tcp
    q = Rotation.from_matrix(world[:3, :3]).as_quat()
    rows = np.zeros((2*n, 7), np.float32)
    rows[::2, :3] = w.initial_center
    rows[::2, -1] = 1.
    rows[1::2, :3] = world[:3, 3]
    rows[1::2, 3:] = q
    rows[::2, 0] += np.linspace(0., 1.e-4, n)
    return rows


def reference(kin, states, target):
    pos_error = angle_error = 0.
    stiff = target.reshape(len(states)//2, 2, -1, 7)
    for i in sorted({0, len(stiff)//2, len(stiff)-1}):
        hands = states[2*i:2*i+2]
        kin.set_dual_arm_q(*hands["arm"])
        kin.set_dual_hand_q(*hands["q"])
        for k, geom in enumerate((kin.hand_geom_pose, kin._right_hand_geom_pose)):
            values = stiff[i, k]
            poses = [geom(j) for j in range(len(values))]
            x, q = map(np.stack, zip(*poses, strict=True))
            error = np.linalg.norm(values[:, :3]-x, axis=1)
            rot = Rotation.from_quat(values[:, 3:])*Rotation.from_quat(q).inv()
            pos_error = max(pos_error, float(error.max()))
            angle_error = max(angle_error, float(rot.magnitude().max()))
    if pos_error > 1.e-10 or angle_error > 1.e-10:
        raise AssertionError((pos_error, angle_error))
    return pos_error, angle_error


def check_observations(w, policy, bodies):
    from demos.food.wax_apple_cut.device_observe import HandGeometry
    from demos.food.wax_apple_cut.device import _record_pose

    # The reference above leaves the host mirror at the last measured pose.
    dev = policy.device
    rng = np.random.default_rng(91)
    vertices = np.asarray(w.initial_center + rng.normal(size=(83, 3))*.02, dtype=np.float32)
    w.volume = SimpleNamespace(device_vertices=wp.array(vertices, dtype=wp.vec3, device=dev))
    w.solver = SimpleNamespace(_body_indices=[0, 1], state_0=SimpleNamespace(body_q=bodies))
    w.fruit_indices, w.knife_index = [0], 1
    w.origins = [w.initial_center]
    w.separated = False
    edge = np.asarray(w.cfg["knife"]["cutting_edge_local"], dtype=np.float32)
    pose = bodies.numpy()[1]
    rot = Rotation.from_quat(pose[3:])
    current = (rot.apply(edge) + pose[:3]).astype(np.float32)
    previous = current + np.array([.002, -.001, .002], dtype=np.float32)
    sensors = HandGeometry(w, policy, edge, previous, .001, .0018)
    row = sensors.measure(w)
    expected = scene._blade_left_hand_proximity(w.kin, previous, current, edge_radius=.0018)
    np.testing.assert_allclose(row["gap"], expected.clearance, atol=2.e-8)
    centers = np.stack(list(w.kin.tactile_centers().values()))
    points = (vertices-w.initial_center+bodies.numpy()[0, :3]).astype(np.float32)
    left = np.linalg.norm(centers[:, None]-points[None], axis=-1).min(axis=1)
    np.testing.assert_allclose(row["left"], left, atol=1.e-12)
    pads = np.stack(list(w.kin.right_tactile_centers().values()))
    local = rot.inv().apply(pads-pose[:3])
    right = np.linalg.norm(local[:, None]-w.knife_mesh.vertices[None], axis=-1).min(axis=1)
    np.testing.assert_allclose(row["right"], right, atol=1.e-12)
    packed = wp.empty((2, 4), dtype=wp.float64, device=dev)
    wp.launch(_record_pose, 1, inputs=[bodies, 1, 0, packed], device=dev)
    got = packed.numpy()
    np.testing.assert_array_equal(np.r_[got[0, :3], got[1]], pose)
    from demos.food.wax_apple_cut.device_visibility import SurfaceContact
    gate = SurfaceContact(w, policy.nodes, edge)
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rot.as_matrix(), pose[:3]
    direction = current[1] - current[0]
    alpha = np.clip((points-current[0]) @ direction / (direction @ direction), 0., 1.)
    expected_near = np.linalg.norm(points-current[0]-alpha[:, None]*direction, axis=1).min()
    np.testing.assert_allclose(row["edge_gap"], expected_near, rtol=1.e-6, atol=1.e-7)
    gaps = []
    # One distant cloud, a visible surface sample and a small displacement.
    # Convert the visual frame through the measured free-body transform.
    local = np.asarray(w.knife_mesh.vertices)
    near = local[np.argsort(np.linalg.norm(local-edge.mean(0), axis=1))[:len(vertices)]]
    for cloud in (vertices, *(rot.apply(near+[dx, 0., 0.])+pose[:3] for dx in (0., .0001))):
        material = (cloud - bodies.numpy()[0, :3] + w.initial_center).astype(np.float32)
        w.volume.device_vertices.assign(material)
        view = (material-w.initial_center+bodies.numpy()[0, :3]).astype(np.float32)
        reference_gap = scene._visible_blade_gap(w.knife_mesh, edge, matrix, view)
        actual_gap = gate.distance(w)
        np.testing.assert_allclose(actual_gap, reference_gap, rtol=1.e-6, atol=1.e-7)
        gaps.append(actual_gap)
    assert gaps[1] < 1.e-6 and gaps[0] > 1.e-4
    print("triangle contact verified", gaps)
    return abs(float(row["gap"])-expected.clearance)


def run(cfg, dev, n):
    w, m = fixture(cfg, dev)
    policy = Controller(w, m, count=n)
    bodies = wp.array(poses_for(w, m, n), dtype=wp.transform, device=dev)
    out = wp.empty(n*len(w.driven_names), dtype=wp.transformd, device=dev)
    loads = np.zeros((n, 12, 4))
    # A force below target and an empty grasp can both reach the
    # closure limit. Drive the first thumb past the target so that
    # regulating it and continuing to close are distinguishable.
    limit = w.options["target_finger_force_N"]
    loads[:, 0, 0] = np.linspace(limit + .6, limit + .2, n)
    loads[:, 1, 0] = -.8
    loads[:, 6:10, 0] = -1.
    loads[:, 10, 0] = 4.
    if n > 1:
        loads[-1] = 0.
    reactions = wp.array(loads.reshape(-1, 4), dtype=wp.float64, device=dev)
    actions = [policy.action(m.knife_staging-.70, [0., 0., i*.0002], {})[0] for i in (-1., 1.)]
    for i, act in enumerate(actions):
        act.center = wp.vec3d(*m.knife_staging_center) + wp.vec3d(0., 0., (2*i-1)*.0002)

    def pair():
        for cmd in actions:
            policy.boundaries(cmd, bodies, 0, 1, out)
            policy.feedback(reactions)

    # Pre-shape both hands as in the approach before requesting a pinch.
    for tick in range(round((m.support_reach-.45)/w.dt)):
        cmd = policy.action(tick*w.dt, np.zeros(3), {})[0]
        policy.boundaries(cmd, bodies, 0, 1, out)
    for _ in range(6):
        pair()
    wp.synchronize_device(dev)
    state = policy.states.numpy()
    if state["failed"].any():
        raise AssertionError("unreachable wrist fixture")
    if not state["loaded"][:2].all() or (n > 1 and state["loaded"][-2:].any()):
        raise AssertionError("grip feedback crossed worlds")
    x, q = reference(w.kin, state, out.numpy())
    gap_error = check_observations(w, policy, bodies) if n == 1 else None
    with wp.ScopedCapture(device=dev) as cap:
        pair()
    trial = []
    wp.capture_launch(cap.graph)
    wp.synchronize_device(dev)
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(8):
            wp.capture_launch(cap.graph)
        wp.synchronize_device(dev)
        trial.append(time.perf_counter()-t)
    state = policy.states.numpy()
    if state["failed"].any() or not np.isfinite(out.numpy()).all():
        raise AssertionError("invalid controller output")
    y, r = reference(w.kin, state, out.numpy())
    if n > 1:
        if not state["loaded"][:-2].all() or state["loaded"][-2:].any():
            raise AssertionError("grip feedback crossed worlds during replay")
        if not state["closure"][0, 0] < state["closure"][-2, 0]:
            raise AssertionError("a loaded thumb above its force target must back off")
        if np.array_equal(state["q"][0], state["q"][-2]):
            raise AssertionError("force regulation did not change the finger joints")
    return dict(worlds=n, boundaries_per_pair=len(w.driven_names), vertices=len(policy.nodes), window=16, windows_s=trial,
                box_error_m=gap_error, max_position_error_m=max(x, y), max_angle_error_rad=max(q, r),
                median_env_steps_s=n*16/float(np.median(trial)), batch_ms=float(np.median(trial))*1000/16,
                peak_warp_pool_bytes=wp.get_mempool_used_mem_high(dev))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    wp.config.use_precompiled_headers = False
    wp.init()
    configuration = yaml.safe_load(Path("configs/wax_apple_cut.yaml").read_text())
    results = {}
    with wp.ScopedDevice(cuda_device(args.device)):
        for size in (1, 64, 512, 4096):
            results[size] = run(configuration, wp.get_device(), size)
            print(size, results[size], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
