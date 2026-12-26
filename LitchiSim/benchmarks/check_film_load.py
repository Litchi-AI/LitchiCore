"""Exercise VBD diagnostic loads on analytic and full-surface contacts."""

import argparse

import newton
import numpy as np
import warp as wp

from litchisim.engine.backend.custom.thin_film_vbd.contact_load import measure_normal_load


def check(device):
    builder = newton.ModelBuilder()
    builder.add_shape_box(-1, hx=0.10, hy=0.10, hz=0.01,
                          cfg=newton.ModelBuilder.ShapeConfig(ke=2000.0))
    tip = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.026), wp.quat_identity()),
                           mass=0.0, is_kinematic=True)
    builder.add_shape_mesh(tip, mesh=newton.Mesh.create_box(0.05, 0.05, 0.01, compute_inertia=False),
                           cfg=newton.ModelBuilder.ShapeConfig(ke=6000.0, margin=0.001))
    builder.add_cloth_grid(pos=wp.vec3(-0.031, -0.029, 0.013), rot=wp.quat_identity(), vel=wp.vec3(),
                           dim_x=2, dim_y=2, cell_x=0.03, cell_y=0.03, mass=0.01, particle_radius=0.005)
    model = builder.finalize(device=device)
    model.soft_contact_ke = 4000.0
    state = model.state()
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=0.01,
                                        include_static_kinematic_pairs=False,
                                        enable_rigid_soft_full_surface_contact=True)
    c = pipeline.contacts()
    pipeline.collide(state, c)
    group = wp.array([0, 1], dtype=int, device=device)
    load = wp.empty(2, dtype=float, device=device)
    count = wp.empty(2, dtype=int, device=device)
    deepest = wp.empty(2, dtype=float, device=device)
    measure_normal_load(model, state, c, group, load, count, deepest=deepest)
    # The nine vertices, sixteen edges and eight faces see the static desk. Above the
    # sheet the mesh keeps just nine vertex and seven edge contacts for the solver.
    n = int(c.soft_contact_count.numpy()[0])
    assert n < c.soft_contact_max and (c.soft_contact_shape.numpy()[:n] == 1).sum() > 16
    np.testing.assert_array_equal(count.numpy(), [33, 16])
    # 2 mm overlap at 3000 N/m below, 3 mm at 5000 N/m above, including the 1 mm skin.
    np.testing.assert_allclose(load.numpy(), [33 * 6., 16 * 15.], rtol=1.e-5)
    np.testing.assert_allclose(deepest.numpy(), [-0.003, -0.002], atol=1.e-7)

    # Courier excludes the shirt, ignores unassigned shapes and requests no depth.
    group.assign(np.array([-1, 1], dtype=np.int32))
    measure_normal_load(model, state, c, group, load, count, first=9)
    np.testing.assert_array_equal(count.numpy(), [0, 0])
    np.testing.assert_array_equal(load.numpy(), [0., 0.])
    measure_normal_load(model, state, c, group, load, count)
    np.testing.assert_array_equal(count.numpy(), [0, 16])
    np.testing.assert_allclose(load.numpy(), [0., 16 * 15.], rtol=1.e-5)
    group.assign(np.array([0, 1], dtype=np.int32))
    normals, contacts = wp.empty_like(load), wp.empty_like(count)
    reaction = wp.empty(2, dtype=wp.vec3, device=device)
    measure_normal_load(model, state, c, group, load, count, surface=(normals, contacts, reaction))
    np.testing.assert_array_equal(count.numpy(), [33, 16])
    np.testing.assert_array_equal(contacts.numpy(), [33, 16])
    np.testing.assert_allclose(load.numpy(), [198., 240.], rtol=1.e-5)
    np.testing.assert_allclose(normals.numpy(), [198., 240.], rtol=1.e-5)
    np.testing.assert_allclose(reaction.numpy()[:, 2], [-198., 240.], rtol=1.e-5)
    print("PASS VBD film loads, right controller signals and surface reactions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    check(parser.parse_args().device)
