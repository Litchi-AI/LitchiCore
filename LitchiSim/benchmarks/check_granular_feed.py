"""GPU admission checks at native bag resolution, with the first pour moved forward."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from demos.laboratory.granular_bag.geometry import build_bag, GeometrySpec
from demos.laboratory.granular_bag.motion import MotionSpec
from demos.laboratory.granular_bag.mpm_vbd import CouplingSpec, MPMVBDBagSystem
from demos.laboratory.granular_bag.physics import PhysicsSpec
from litchisim.engine.backend.custom.device import cuda_device


def check_wall(device, geometry, spec, coupling):
    """Verify the selected bag clearance and impulse against a static floor."""
    s = MPMVBDBagSystem(geometry, replace(spec, grain_count=2), coupling, device=device)
    floor = geometry.rest_vertices_world_m[:, 2].min()
    wall = coupling.grain_wall_radius_m
    s.emit([0, 1], [[-.01, 0., floor + wall - .0005],
                    [.01, 0., floor + wall + .0005]], [[0., 0., -1.]] * 2)
    s.wall_projection.project(s.state_0, s.dt)
    ids = s.material_ids[:2]
    z = s.state_0.particle_q.numpy()[ids, 2] - floor
    vz = s.state_0.particle_qd.numpy()[ids, 2]
    force = s.wall_projection.reaction_forces.numpy()[:s.cloth_count].sum(axis=0)
    mass = (2 * spec.radius_m) ** 3 * spec.grain_density_kg_m3
    np.testing.assert_allclose(z, [wall, wall + .0005], atol=1.e-7)
    np.testing.assert_allclose(vz, [0., -1.], atol=1.e-6)
    np.testing.assert_allclose(force * s.dt, [0., 0., -mass], atol=1.e-9)


def check(device):
    cfg = yaml.safe_load(Path("demos/laboratory/granular_bag/config_mpm_vbd.yaml").read_text())
    geometry = build_bag(GeometrySpec(**cfg["geometry"]))
    recording = cfg["recording"]
    spec = PhysicsSpec(**cfg["physics"], dt_s=1 / (recording["fps"] * recording["substeps"]))
    motion = replace(MotionSpec(**cfg["motion"]), fill_start_s=spec.dt_s)
    s = MPMVBDBagSystem(geometry, spec, CouplingSpec(**cfg["coupling"]), device=device)
    s.inlet.configure(motion, 74)
    assert not s.active.any()
    # A blocked outlet, two simultaneous arrivals at the same position,
    # then a separated pair. None of the queries may commit a birth.
    assert not s.available_births([0], geometry.rest_vertices_world_m[:1]).size
    same = np.array(((0., 0., .5),) * 2)
    np.testing.assert_array_equal(s.available_births([0, 1], same), [0])
    same[1, 0] = .01
    np.testing.assert_array_equal(s.available_births([0, 1], same), [0, 1])
    assert not s.active.any()
    with patch.object(wp.array, "numpy", side_effect=AssertionError("scheduled step readback")):
        for _ in range(64):
            s.step()
    snap = s.snapshot()
    assert np.isfinite(snap.cloth_positions).all() and np.isfinite(snap.grain_positions).all()
    assert 0 < snap.active.sum() < spec.grain_count
    ids = s.material_ids
    model = s.inlet.native
    for flags in (s.model.particle_flags, s.inlet.view.particle_flags,
                  model.material_particle_flags, model.particle_flags):
        np.testing.assert_array_equal(flags.numpy()[ids] != 0, snap.active)
    np.testing.assert_array_equal(model.material_particle_volume.numpy()[ids] > 0, snap.active)
    detector = s.vbd_solver.trimesh_collision_detector
    assert detector.model.particle_count == s.cloth_count
    assert s.model.particle_count == s.cloth_count + spec.grain_count
    assert not detector.vertex_colliding_triangles_count.numpy()[s.cloth_count:].any()
    assert not s.grip.released.numpy().any()
    left = geometry.grip_left_vertex_ids
    right = geometry.grip_right_vertex_ids
    command = wp.array([0., spec.grip_normal_n], dtype=float, device=device)
    with patch.object(wp.array, "numpy", side_effect=AssertionError("grip readback")):
        for _ in range(10):
            s.step(grip_normal_n=command)
    np.testing.assert_array_equal(s.grip.released.numpy(), [1, 0])
    for view in (s.model, s.vbd_solver.model, s.mpm_solver.model):
        mass = view.particle_mass.numpy()
        assert np.all(mass[left] > 0.) and not mass[right].any()
    q = s.state_0.particle_q.numpy()
    target = s._pin_positions.numpy()
    assert np.max(np.abs(q[left]-target[:len(left)])) > 1.e-6
    np.testing.assert_allclose(q[right], target[len(left):], atol=1.e-6)
    check_wall(device, geometry, spec, s.coupling)
    print(f"PASS native feed, blockage, priority, material masks and wall impulse ({snap.active.sum()} admitted)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--kernel-cache-dir", type=Path)
    args = parser.parse_args()
    if args.kernel_cache_dir:
        wp.config.kernel_cache_dir = str(args.kernel_cache_dir.resolve())
    wp.config.use_precompiled_headers = False
    check(cuda_device(args.device))
