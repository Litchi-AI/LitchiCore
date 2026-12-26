"""Run TacMap geometry and derivative regression checks with python -m."""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from litchisim.sensor.tactile.tacmap import (
    build_curved_pad_grid_from_mesh,
    build_primitive_surface_mesh,
    compute_penetration_depth_numpy,
    gaussian_kernel_1d,
    load_calibrated_pad_grid,
    load_sharpa_tacmap_npy_dir,
    transform_pad_grid_to_body_frame,
)
def _make_flat_pad(height=11, width=11, half_span=0.01):
    us = np.linspace(-half_span, half_span, width, dtype=np.float32)
    vs = np.linspace(-half_span, half_span, height, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs, indexing="xy")
    pts = np.stack([uu, vv, np.zeros_like(uu)], axis=-1)[None]
    nrm = np.zeros_like(pts)
    nrm[..., 2] = 1.0
    mask = np.ones((1, height, width), dtype=np.float32)
    return pts, nrm, mask


class TacMapGeometryTest(unittest.TestCase):
    def test_curved_pad_grid_on_hemisphere_mesh_has_outward_normals(self):
        verts, inds = build_primitive_surface_mesh("ELLIPSOID", np.array([0.009, 0.007, 0.004]))
        pts, nrm, mask = build_curved_pad_grid_from_mesh(
            verts,
            inds,
            height=13,
            width=13,
            surface_offset_m=0.001,
            normal_axis=np.array([0.0, 0.0, 1.0]),
            elliptical_mask=True,
        )
        self.assertEqual(pts.shape, (13, 13, 3))
        self.assertEqual(nrm.shape, (13, 13, 3))
        self.assertEqual(mask.shape, (13, 13))
        valid = mask > 0.5
        self.assertGreater(int(valid.sum()), 40)
        # All valid normals must be unit-length and point toward +Z.
        norms = np.linalg.norm(nrm[valid], axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)
        self.assertTrue(np.all(nrm[valid, 2] > 0.0))
        # Center point should be at top of ellipsoid (0.004) + surface_offset (0.001) = 0.005.
        self.assertAlmostEqual(float(pts[6, 6, 2]), 0.005, places=3)

    def test_exact_sphere_penetration_matches_cherry_tomato_contact(self):
        pts, nrm, mask = _make_flat_pad(height=11, width=11, half_span=0.01)
        # Cherry tomato radius 16 mm pressed 2 mm into z=0 pad -> center at z = 14 mm.
        depth = compute_penetration_depth_numpy(
            pts,
            nrm,
            mask,
            [{
                "geo_type": "SPHERE",
                "pos": [0.0, 0.0, 0.014],
                "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                "scale": [0.016, 0.016, 0.016],
            }],
            max_depth_m=0.005,
        )
        self.assertEqual(depth.shape, (1, 1, 11, 11))
        # Exact center depth = 2.0 mm.
        self.assertAlmostEqual(float(depth[0, 0, 5, 5]), 0.002, places=6)
        # At x = 6 mm, y = 0 mm: sqrt(16^2 - 6^2) - 14 = sqrt(220) - 14 = 0.832397 mm.
        expected_x6 = math.sqrt(0.016 ** 2 - 0.006 ** 2) - 0.014
        self.assertAlmostEqual(float(depth[0, 0, 5, 8]), expected_x6, places=6)
        # Corners (10 mm, 10 mm) -> r = 14.14 mm, outside contact circle (r_contact = sqrt(60) = 7.75 mm).
        self.assertEqual(float(depth[0, 0, 0, 0]), 0.0)

    def test_primitives_and_closed_mesh_penetration_and_behind_rejection(self):
        pts, nrm, mask = _make_flat_pad(height=5, width=5, half_span=0.005)
        # Box half-extents (0.01, 0.01, 0.01) centered at z = 0.0075 -> 2.5 mm indentation.
        d_box = compute_penetration_depth_numpy(
            pts, nrm, mask,
            [{"geo_type": "BOX", "pos": [0.0, 0.0, 0.0075], "quat_xyzw": [0, 0, 0, 1], "scale": [0.01, 0.01, 0.01]}],
            max_depth_m=0.005,
        )
        self.assertAlmostEqual(float(d_box[0, 0, 2, 2]), 0.0025, places=6)

        # Same box represented as a closed triangle mesh must match exact analytic box depth.
        box_v, box_i = build_primitive_surface_mesh("BOX", np.array([1.0, 1.0, 1.0]))
        d_mesh = compute_penetration_depth_numpy(
            pts, nrm, mask,
            [{
                "geo_type": "MESH",
                "pos": [0.0, 0.0, 0.0075],
                "quat_xyzw": [0, 0, 0, 1],
                "scale": [0.01, 0.01, 0.01],
                "vertices": box_v,
                "indices": box_i,
            }],
            max_depth_m=0.005,
        )
        np.testing.assert_allclose(d_mesh, d_box, atol=1e-5)

        # An object located *behind* the pad (z = -0.02, outside the surface) must produce 0 depth!
        d_behind = compute_penetration_depth_numpy(
            pts, nrm, mask,
            [{
                "geo_type": "MESH",
                "pos": [0.0, 0.0, -0.02],
                "quat_xyzw": [0, 0, 0, 1],
                "scale": [0.01, 0.01, 0.01],
                "vertices": box_v,
                "indices": box_i,
            }],
            max_depth_m=0.005,
        )
        self.assertEqual(float(d_behind.max()), 0.0)

        # Cylinder and Capsule exact center indentation checks.
        d_cyl = compute_penetration_depth_numpy(
            pts, nrm, mask,
            [{"geo_type": "CYLINDER", "pos": [0.0, 0.0, 0.008], "quat_xyzw": [0, 0, 0, 1], "scale": [0.02, 0.01, 0.0]}],
            max_depth_m=0.005,
        )
        self.assertAlmostEqual(float(d_cyl[0, 0, 2, 2]), 0.002, places=6)

        d_cap = compute_penetration_depth_numpy(
            pts, nrm, mask,
            [{"geo_type": "CAPSULE", "pos": [0.0, 0.0, 0.018], "quat_xyzw": [0, 0, 0, 1], "scale": [0.01, 0.01, 0.0]}],
            max_depth_m=0.005,
        )
        # Bottom tip of capsule is at z = 0.018 - (0.01 + 0.01) = -0.002 -> 2 mm indentation.
        self.assertAlmostEqual(float(d_cap[0, 0, 2, 2]), 0.002, places=6)

    def test_rigid_transform_invariance_on_curved_pad(self):
        verts, inds = build_primitive_surface_mesh("SPHERE", np.array([0.008, 0.008, 0.008]))
        pts, nrm, mask = build_curved_pad_grid_from_mesh(
            verts, inds, height=9, width=9, surface_offset_m=0.001, normal_axis=np.array([0.0, 0.0, 1.0])
        )
        obj_pos = np.array([0.002, -0.001, 0.021], dtype=np.float32)
        ref = compute_penetration_depth_numpy(
            pts[None], nrm[None], mask[None],
            [{"geo_type": "SPHERE", "pos": obj_pos, "quat_xyzw": [0, 0, 0, 1], "scale": [0.015, 0.015, 0.015]}],
            max_depth_m=0.005,
        )
        self.assertGreater(float(ref.max()), 0.001)

        # Rotate and translate both pad and sphere by the exact same SE(3) rigid transform.
        angle = 0.73
        axis = np.array([1.0, -2.0, 0.5])
        axis /= np.linalg.norm(axis)
        q = np.array([*(axis * math.sin(angle / 2)), math.cos(angle / 2)], dtype=np.float32)
        t = np.array([0.35, -0.12, 0.48], dtype=np.float32)
        pts_t, nrm_t = transform_pad_grid_to_body_frame(pts, nrm, t, q)
        obj_pos_t, _ = transform_pad_grid_to_body_frame(obj_pos[None, None], np.array([[[0.0, 0.0, 1.0]]]), t, q)

        moved = compute_penetration_depth_numpy(
            pts_t[None], nrm_t[None], mask[None],
            [{"geo_type": "SPHERE", "pos": obj_pos_t[0, 0], "quat_xyzw": q, "scale": [0.015, 0.015, 0.015]}],
            max_depth_m=0.005,
        )
        np.testing.assert_allclose(moved, ref, atol=1e-5)

    def test_calibrated_grid_loader_and_gaussian_kernel(self):
        k = gaussian_kernel_1d(1.0)
        self.assertAlmostEqual(float(k.sum()), 1.0, places=6)
        self.assertEqual(len(k) % 2, 1)

        with tempfile.TemporaryDirectory() as td:
            grid_path = Path(td) / "sharpa_grid.npz"
            pts = np.zeros((8, 8, 3), dtype=np.float32)
            nrm = np.zeros((8, 8, 3), dtype=np.float32)
            nrm[..., 2] = 1.0
            np.savez(grid_path, points=pts, normals=nrm)
            loaded_p, loaded_n, loaded_m = load_calibrated_pad_grid(
                grid_path, num_pads=5, height=8, width=8, surface_offset_m=0.002
            )
            self.assertEqual(loaded_p.shape, (5, 8, 8, 3))
            np.testing.assert_allclose(loaded_p[..., 2], 0.002, atol=1e-6)
            np.testing.assert_allclose(loaded_n[..., 2], 1.0, atol=1e-6)
            np.testing.assert_allclose(loaded_m, 1.0)

            # Test official Sharpa NPY directory loader (mm -> m, thumb vs 4F routing, zero-normal masking).
            th_pts = np.zeros((24, 24, 3), dtype=np.float32)
            th_nrm = np.zeros((24, 24, 3), dtype=np.float32)
            th_pts[4:20, 4:20, 2] = 5.0  # 5 mm
            th_nrm[4:20, 4:20, 2] = 1.0
            ff_pts = np.zeros((24, 24, 3), dtype=np.float32)
            ff_nrm = np.zeros((24, 24, 3), dtype=np.float32)
            ff_pts[6:18, 6:18, 2] = 3.0  # 3 mm
            ff_nrm[6:18, 6:18, 2] = 1.0
            np.save(Path(td) / "tactileSensor_map_TH_point.npy", th_pts)
            np.save(Path(td) / "tactileSensor_map_TH_normal.npy", th_nrm)
            np.save(Path(td) / "tactileSensor_map_4F_point_origin.npy", ff_pts)
            np.save(Path(td) / "tactileSensor_map_4F_normal_origin.npy", ff_nrm)
            sp, sn, sm = load_sharpa_tacmap_npy_dir(
                td,
                ["right_thumb_elastomer", "right_index_elastomer"],
                resolution_step=2,
                correction_scale=1.0e-3,
                surface_offset_m=0.001,
            )
            self.assertEqual(sp.shape, (2, 12, 12, 3))
            self.assertEqual(float(sm[0, 0, 0]), 0.0)
            self.assertEqual(float(sm[0, 4, 4]), 1.0)
            self.assertAlmostEqual(float(sp[0, 4, 4, 2]), 0.006, places=6)
            self.assertAlmostEqual(float(sp[1, 4, 4, 2]), 0.004, places=6)


class TacMapNativeWarpTest(unittest.TestCase):
    def test_warp_kernel_matches_numpy_reference(self):
        import warp as wp
        from litchisim.sensor.tactile.tacmap import _get_warp_kernel

        wp.init()
        devices = ["cpu"]
        if wp.is_cuda_available():
            devices.append("cuda:0")
        pts, nrm, mask = _make_flat_pad(height=9, width=9, half_span=0.008)
        box_v, box_i = build_primitive_surface_mesh("BOX", np.array([1.0, 1.0, 1.0]))
        expected = compute_penetration_depth_numpy(
            pts,
            nrm,
            mask,
            [
                {"geo_type": "SPHERE", "pos": [0.0, 0.0, 0.014], "quat_xyzw": [0, 0, 0, 1], "scale": [0.016, 0.016, 0.016]},
                {"geo_type": "MESH", "pos": [0.004, 0.0, 0.008], "quat_xyzw": [0, 0, 0, 1], "scale": [0.005, 0.005, 0.010], "vertices": box_v, "indices": box_i},
            ],
            max_depth_m=0.005,
        )
        for device in devices:
            with self.subTest(device=device):
                wp_mesh = wp.Mesh(
                    points=wp.array(box_v, dtype=wp.vec3, device=device),
                    indices=wp.array(box_i, dtype=wp.int32, device=device),
                )
                body_q = wp.array(
                    [
                        wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
                        wp.transform(wp.vec3(0.0, 0.0, 0.014), wp.quat_identity()),
                        wp.transform(wp.vec3(0.004, 0.0, 0.008), wp.quat_identity()),
                    ],
                    dtype=wp.transform,
                    device=device,
                )
                shape_body = wp.array([1, 2], dtype=int, device=device)
                shape_xform = wp.array(
                    [wp.transform_identity(), wp.transform_identity()], dtype=wp.transform, device=device
                )
                shape_scale = wp.array(
                    [wp.vec3(0.016, 0.016, 0.016), wp.vec3(0.005, 0.005, 0.010)],
                    dtype=wp.vec3,
                    device=device,
                )
                out_wp = wp.zeros((1, 1, 9, 9), dtype=float, device=device)
                wp.launch(
                    kernel=_get_warp_kernel(),
                    dim=(1, 1, 9, 9),
                    inputs=[
                        body_q,
                        shape_body,
                        shape_xform,
                        shape_scale,
                        wp.array([[0]], dtype=int, device=device),
                        wp.array(pts, dtype=wp.vec3, device=device),
                        wp.array(nrm, dtype=wp.vec3, device=device),
                        wp.array(mask, dtype=float, device=device),
                        wp.array([[0, 1]], dtype=int, device=device),
                        wp.array([[0, 5]], dtype=int, device=device),
                        wp.array([[0, int(wp_mesh.id)]], dtype=wp.uint64, device=device),
                        wp.array([[0.03, 0.03]], dtype=float, device=device),
                        2,
                        0.005,
                        out_wp,
                    ],
                    device=device,
                )
                np.testing.assert_allclose(out_wp.numpy()[0, :, None, :, :], expected, atol=1e-5)


class TacMapCalibrationTest(unittest.TestCase):
    def test_world_selectors(self):
        from .tacmap import _match_shapes_per_world
        names = ["a/pad", "b/pad", "shared/ball", "a/ball", "b/ball"]
        worlds = np.array([1, 0, -1, 1, 0])
        pads, _ = _match_shapes_per_world(names, worlds, 2, ["*/pad"], expect_one_per_pattern=True)
        targets, _ = _match_shapes_per_world(names, worlds, 2, ["*/ball"], expect_one_per_pattern=False)
        np.testing.assert_array_equal(pads, [[1], [0]])
        np.testing.assert_array_equal(targets, [[2, 4], [2, 3]])

    def test_pose_derivative_and_step_cache(self):
        import newton
        import torch
        import warp as wp
        from .tacmap import NewtonTacMapSensor
        devices = ["cpu"]
        if wp.is_cuda_available():
            devices.append("cuda:0")
        for device in devices:
            with self.subTest(device=device):
                builder = newton.ModelBuilder()
                for z in (0.018, 0.011, 0.030):
                    builder.begin_world()
                    pad = builder.add_body()
                    builder.add_shape_box(pad, hx=.01, hy=.01, hz=.005, label="pad")
                    ball = builder.add_body(xform=wp.transform((0., 0., z), wp.quat_identity()))
                    builder.add_shape_sphere(ball, radius=.015, label="ball")
                    builder.end_world()
                model = builder.finalize(device=device)
                state = model.state()
                sensor = NewtonTacMapSensor(model, state, 3, device, dict(
                    sensing_shapes=["*pad"], counterpart_shapes=["*ball"], height=5, width=5,
                    normal_axes=[0,0,1], u_axes=[1,0,0], surface_offset_m=0., decimation=2))
                poses = wp.to_torch(state.body_q).detach().clone().requires_grad_()
                def center(q):
                    return sensor.evaluate_image(q)[:,0,0,2,2]
                g, = torch.autograd.grad(center(poses).sum(), poses)
                delta = torch.zeros_like(poses)
                delta[1::2,2] = 1e-5
                fd = (center(poses.detach()+delta)-center(poses.detach()-delta))/(2e-5)
                np.testing.assert_allclose(g[1::2,2].cpu().numpy(), [-1,0,0], atol=2e-4)
                np.testing.assert_allclose(g[1::2,2].cpu().numpy(), fd.cpu().numpy(), atol=2e-4)
                first = sensor.sample(step=0).clone()
                wp.to_torch(state.body_q)[1,2] += .001
                torch.testing.assert_close(sensor.sample(step=1), first)
                torch.testing.assert_close(sensor.sample(step=1), first)
                self.assertLess(float(sensor.sample(step=2)[0,0,0,2,2]), float(first[0,0,0,2,2]))
                sensor.close()


if __name__ == "__main__":
    unittest.main()
