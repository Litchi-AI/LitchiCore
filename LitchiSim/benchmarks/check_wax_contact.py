"""Compare CUDA hand sweeps and fragment damping with the original CPU arithmetic."""
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from demos.food.wax_apple_cut.device import _drive, _load, _material_edge
from litchisim.engine.backend.newton_rigid import _damp_unbounded


def check_material_edge(rng):
    profile = rng.uniform(-.06, .06, size=(8, 3)).astype(np.float32)
    last = rng.uniform(-.1, .1, size=profile.shape).astype(np.float32)
    origin = rng.uniform(-.1, .1, size=3)
    current = wp.array(last, dtype=wp.vec3)
    local = wp.array(profile, dtype=wp.vec3d)
    edges = wp.empty((2, len(profile)), dtype=wp.vec3)
    for _ in range(25):
        pose = np.column_stack((rng.uniform(-.1, .1, size=(2, 3)), Rotation.random(2, random_state=rng).as_quat()))
        pose = pose.astype(np.float32)
        data = wp.array(pose, dtype=wp.transform)
        reference = []
        for row in range(2):
            if row:
                last = (Rotation.from_quat(pose[1, 3:]).apply(profile) + pose[1, :3]).astype(np.float32)
            point = Rotation.from_quat(pose[0, 3:]).inv().apply(last - pose[0, :3]) + origin
            reference.append(point.astype(np.float32))
            wp.launch(_material_edge, len(profile), inputs=[data, 0, 1, wp.vec3d(*origin), local, current, row, edges])
        np.testing.assert_allclose(edges.numpy(), reference, rtol=0., atol=3.e-8)


def main():
    wp.init()
    wp.set_device("cuda:0")
    rng = np.random.default_rng(725)
    n = 4096
    dt = .005
    initial = rng.normal(size=(n, 7))
    target = rng.normal(size=(n, 7))
    target[0] = initial[0]
    target[1, 3:] = -initial[1, 3:]
    target[2] = initial[2] + 1.e-11
    center = rng.normal(size=(n, 3)) * .005
    a = wp.array(initial, dtype=wp.transformd)
    b = wp.empty_like(a)
    b.assign(target)
    offsets = wp.array(center, dtype=wp.vec3d)
    poses = wp.empty((n, 7), dtype=float)
    velocities = wp.empty((n, 6), dtype=float)
    start = Rotation.from_quat(initial[:, 3:])
    end = Rotation.from_quat(target[:, 3:])
    rotvec = (end * start.inv()).as_rotvec()
    for sub in range(4):
        t = (sub + 1) / 4
        wp.launch(_drive, n, inputs=[a, b, offsets, t, dt, poses, velocities])
        pos = initial[:, :3] + (target[:, :3] - initial[:, :3]) * t
        rot = Rotation.from_rotvec(rotvec * t) * start
        omega = rotvec / dt
        linear = (target[:, :3] - initial[:, :3]) / dt + np.cross(omega, rot.apply(center))
        np.testing.assert_allclose(poses.numpy(), np.c_[pos, rot.as_quat()].astype(np.float32), atol=1.e-7)
        np.testing.assert_allclose(velocities.numpy(), np.c_[linear, omega].astype(np.float32), atol=2.e-6)
    values = rng.normal(size=13).astype(np.float32)
    q = wp.array(values)
    scales = [float(np.exp(-x * dt)) for x in (.6, 1.1)]
    wp.launch(_damp_unbounded, 6, inputs=[q, 2, *scales])
    values[2:5] *= scales[0]
    values[5:8] *= scales[1]
    np.testing.assert_array_equal(q.numpy(), values)
    loads = wp.zeros((1, 4), dtype=wp.float64)
    forces = rng.normal(size=(4, 7, 2, 3)).astype(np.float32)
    result = np.zeros(4)
    for matrix in forces:
        pairs = matrix.reshape(-1, 3)
        wp.launch(_load, 1, inputs=[wp.array(matrix, dtype=wp.vec3), 0, 4, loads])
        result[:3] += pairs.sum(0)/4
        result[3] += np.linalg.norm(pairs, axis=1).sum()/4
    np.testing.assert_allclose(loads.numpy()[0], result, atol=3.e-6)
    check_material_edge(rng)
    print("PASS material polylines, Sharpa interpolation, COM velocities, pair-force accumulation and fragment damping")


if __name__ == "__main__":
    main()
