"""Device-only moving-stock regression. Run python -m benchmarks.check_moving_stock."""

import argparse
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.moving_stock import MovingStock
from litchisim.engine.backend.custom.stock_topology import SLOTS


def slab():
    pitch = 0.002
    dims = (17, 15, 13)
    origin = -0.5 * (np.array(dims) - 1) * pitch
    xyz = origin + np.indices(dims).reshape(3, -1).T * pitch
    body = np.min([0.013, 0.011, 0.009] - np.abs(xyz), axis=1).astype(np.float32)
    cells = np.flatnonzero(body > 0.0)
    return SimpleNamespace(
        pitch=pitch,
        dims=dims,
        origin=origin,
        body=body,
        cells=cells.astype(np.int32),
        xyz=xyz[cells],
        count=len(body),
        nodes=len(cells),
    )


def check(worlds):
    g = slab()
    placements = np.array([[0.0, 0.0, 0.0], [0.08, 0.0, 0.0]])
    if worlds > 1:
        placements = np.tile(placements, (worlds, 1, 1))
        placements[:, :, 0] += np.linspace(0.0, 0.02, worlds)[:, None]
    solver = MovingStock(
        worlds,
        stock=g,
        placement=placements,
        span=0.04,
        fracture_scale=np.ones(g.nodes, dtype=np.float32),
        toughness=25.0,
        young=100000.0,
        mu=0.6,
    )
    starts = np.broadcast_to(placements, (worlds, 2, 3)).astype(np.float32)
    np.testing.assert_array_equal(
        solver.p0.numpy(), np.repeat(starts.reshape(-1, 3), SLOTS, axis=0)
    )
    v, b = solver.v, solver.b
    initial = b.mass.numpy().reshape(worlds, 2, SLOTS).sum(2)
    lanes = np.arange(worlds)
    enabled = lanes % 3 != 2
    side = lanes % 2
    v.mask.assign(enabled.astype(np.int32))

    # The first and second stocks are cut alternately. Every third lane
    # disables cutting. All blade locations are prescribed static inputs.
    tips = np.zeros((31, 2 * worlds, 7), dtype=np.float32)
    tips[:, :, 6] = 1.0
    tips[:, ::2, 0] = starts[lanes, side, 0] + 0.0001 * np.sin(lanes)
    tips[:, ::2, 2] = np.linspace(0.015, -0.015, len(tips))[:, None]
    path = wp.array(tips, dtype=wp.transform)
    first, second = wp.empty_like(path[0]), wp.empty_like(path[0])
    with patch.object(
        wp.array, "numpy", side_effect=AssertionError("host read in capture")
    ):
        with wp.ScopedCapture() as capture:
            solver.carve(first, second)
            solver.relabel()
    for i in range(len(tips) - 1):
        wp.copy(first, path[i])
        wp.copy(second, path[i + 1])
        wp.capture_launch(capture.graph)

    field = v.phi.numpy().reshape(worlds, 2, *g.dims)
    owner = v.owner.numpy().reshape(field.shape)
    uncut = g.body.reshape(g.dims) > 0.0
    expected = np.broadcast_to(uncut, field.shape).copy()
    expected[lanes[enabled], side[enabled], g.dims[0] // 2] = False
    np.testing.assert_array_equal(field > 0.0, expected)
    np.testing.assert_array_equal(owner >= 0, expected)
    # Cross-world ownership and stale anchors can otherwise look visually correct.
    expected_stock = 2 * lanes[:, None] + np.arange(2)
    stock = expected_stock[:, :, None, None, None]
    assert np.all((owner < 0) | (owner // SLOTS == stock))
    active = np.zeros((worlds, 2), dtype=bool)
    active[lanes[enabled], side[enabled]] = True
    np.testing.assert_array_equal(v.counts.numpy()[:, 1].reshape(worlds, 2), 1 + active)
    work = v.work.numpy().reshape(worlds, 2, 3)
    np.testing.assert_array_equal(work[:, :, 0] > 0.0, active)
    np.testing.assert_allclose(work[:, :, 0], work[:, :, 1], rtol=2.0e-5)
    np.testing.assert_allclose(
        b.mass.numpy().reshape(worlds, 2, SLOTS).sum(2), initial, rtol=2.0e-6
    )
    assert not v.flags.numpy()[:, 1].any()
    assert not v.remaining.numpy()[0]
    assert (v.surface_count.numpy() <= g.nodes).all()

    solver.reset()
    np.testing.assert_array_equal(v.phi.numpy(), np.broadcast_to(g.body, solver.full))
    np.testing.assert_allclose(
        b.mass.numpy().reshape(worlds, 2, SLOTS).sum(2), initial, rtol=2.0e-6
    )
    assert not v.work.numpy().any()
    assert not v.flags.numpy().any()
    print(
        f"PASS {worlds} pairs of moving stocks, field, isolation, mass, work and reset"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=4)
    args = parser.parse_args()
    wp.init()
    wp.set_device("cuda:0")
    check(args.num_envs)
