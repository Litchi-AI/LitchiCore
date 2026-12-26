"""CUDA regression for six-face material labels and native curved cuts.

Run python -m benchmarks.check_voxel. With --mask, also time connectivity
alone on the given scan (uint8 mask in an NPZ), with independent cuts.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import time

import numpy as np
from scipy import ndimage
import trimesh
import warp as wp

from litchisim.engine.backend.custom.voxel_components import VoxelComponents
from litchisim.engine.backend.custom.voxel_cut import VoxelSweeps, WarpRigidCut


def reference(mask, minimum):
    expected, count = ndimage.label(mask > 0)
    ids = expected.ravel()
    sizes = np.bincount(ids, minlength=count + 1)
    roots = np.full(count + 1, mask.size, dtype=int)
    np.minimum.at(roots, ids, np.arange(mask.size))
    roots[0] = -1
    selected = sorted((roots[i], sizes[i]) for i in range(1, count + 1) if sizes[i] >= minimum)
    return roots[ids], np.asarray(selected).reshape(-1, 2)


def check(mask, minimum):
    worlds = len(mask)
    shape = mask.shape[1:]
    w = VoxelComponents(shape, worlds=worlds, capacity=mask[0].size)
    out = wp.empty_like(w.tree)
    field = wp.array(mask.reshape(w.shape))
    for trial in (mask, mask[::-1]):
        field.assign(np.ascontiguousarray(trial.reshape(w.shape)))
        w.compute(field, min_voxels=minimum)
        w.labels(out)
        labels = out.numpy()
        for i, row in enumerate(trial):
            ids, pairs = reference(row, minimum)
            np.testing.assert_array_equal(labels[i], ids)
            actual = w.read(i)
            np.testing.assert_array_equal(actual[actual[:, 0].argsort()], pairs)


def tests():
    rng = np.random.default_rng(6331)
    for shape in [(1, 1, 1), (1, 3, 10), (5, 13, 1), (12, 13, 17)]:
        mask = rng.random((14, *shape)) < .43
        mask[0] = True
        mask[1] = False
        check(mask.astype(np.uint8), 1)
        check((mask.astype(np.float32) - .5), 5)
    # Shortest path winding through the occupied rows is longer than
    # nx + ny + nz. Corner and row-wrap neighbours must stay disconnected.
    wind = np.zeros((3, 1, 31, 48), np.uint8)
    wind[0, 0, ::2] = 1
    wind[0, 0, 1::4, -1] = 1
    wind[0, 0, 3::4, 0] = 1
    wind[1, 0, 0, -1] = wind[1, 0, 1, 0] = wind[1, 0, 2, 1] = 1
    wind[2, 0] = np.indices((31, 48)).sum(0) % 2
    check(wind, 1)
    limited = VoxelComponents(wind.shape[1:], worlds=3, capacity=2)
    limited.compute(wp.array(wind.reshape(limited.shape)))
    assert int(limited.count.numpy()[2]) == int(wind[2].sum())
    try:
        limited.read(2)
    except OverflowError:
        pass
    else:
        raise AssertionError("truncation must be observable")

    box = trimesh.creation.box(extents=[.022, .026, .024])
    separate, grouped = (WarpRigidCut(box, .001) for _ in range(2))
    edge = np.array([[0, -.020, .0002], [0, -.005, .0005], [0, .007, 0],
                     [0, .020, 0], [0, .05, 0]])
    live = WarpRigidCut(box, .001)
    edges = wp.empty((2, len(edge)), dtype=wp.vec3)
    batch = VoxelSweeps(live._body_field, live.dimensions, live.bounds_lower, live.voxel_size, worlds=3)
    source = wp.empty((3, 2, len(edge)), dtype=wp.vec3)
    replay = None
    last = edge + [0, 0, .018]
    for z in np.linspace(.015, -.018, 12):
        curr = edge + [0, 0, z]
        count = sum(separate.apply_blade_sweep(last[i:i+2], curr[i:i+2], radius=.0012)
                    for i in range(len(curr)-1))
        assert count == grouped.apply_polyline_sweep(last, curr, radius=.0012)
        track = np.stack((last, curr)).astype(np.float32)
        edges.assign(track)
        paths = np.stack((track, track + np.float32(.2), track))
        if replay is None:
            paths[2, 1, -1, 2] = np.nan
        source.assign(paths)
        with patch.object(wp.array, "numpy", side_effect=AssertionError("read in voxel solve")), \
                patch.object(wp.array, "assign", side_effect=AssertionError("upload in voxel solve")):
            if replay is None:
                with wp.ScopedCapture() as capture:
                    batch.advance(source, radius=.0012)
                replay = capture.graph
            wp.capture_launch(replay)
        assert batch.status.numpy()[:, 2].tolist() == [0, 0, 1]
        assert batch.status.numpy()[:, 0].tolist() == [count, 0, 0]
        expected_fields = np.stack((grouped._combined_field.numpy(), live.initial_body_field, live.initial_body_field))
        np.testing.assert_array_equal(batch.combined.numpy(), expected_fields)
        assert batch.removed.numpy().tolist() == [grouped.removed_voxel_count, 0, 0]
        with patch.object(wp.array, "assign", side_effect=AssertionError("host sweep upload")):
            assert count == live.apply_device_polyline_sweep(edges, radius=.0012)
        np.testing.assert_array_equal(live._combined_field.numpy(), grouped._combined_field.numpy())
        np.testing.assert_array_equal(live._cut_distance.numpy(), grouped._cut_distance.numpy())
        assert live.removed_voxel_count == grouped.removed_voxel_count
        if count:
            assert not {"vertices", "faces", "vertex_colors"}.intersection(vars(grouped))
            vertices, indices = grouped.device_vertices, grouped._marching_cubes.indices
            np.testing.assert_array_equal(grouped.vertices, vertices.numpy())
            np.testing.assert_array_equal(grouped.faces, indices.numpy().reshape(-1, 3))
            assert len(grouped.vertex_colors) == len(vertices)
            assert grouped.vertices is grouped.vertices and grouped.vertex_colors is grouped.vertex_colors
        np.testing.assert_array_equal(separate._cut_distance.numpy(), grouped._cut_distance.numpy())
        field = grouped._combined_field.numpy()
        np.testing.assert_array_equal(separate._combined_field.numpy(), field)
        expected = (grouped.initial_body_field > 0) & (grouped._cut_distance.numpy() < 0)
        assert separate.removed_voxel_count == grouped.removed_voxel_count == expected.sum()
        a = grouped.components(min_voxels=1)
        assert a == separate.components(min_voxels=1)
        ids, counts = reference(field.reshape(grouped.dimensions), 1)
        np.testing.assert_array_equal(ids, grouped._labels.numpy())
        assert sorted((c.label, c.voxel_count) for c in a) == list(map(tuple, counts))
        last = curr
    batch.reset()
    assert not batch.status.numpy().any() and not batch.removed.numpy().any()
    np.testing.assert_array_equal(batch.combined.numpy(), np.tile(live.initial_body_field, (3, 1)))
    # A rejected final point must not leave a partially applied polyline.
    invalid = np.stack((last, last + [.004, 0, .030])).astype(np.float32)
    invalid[-1, -1, -1] = np.nan
    edges.assign(invalid)
    try:
        live.apply_device_polyline_sweep(edges, radius=.0012)
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite device polyline accepted")
    np.testing.assert_array_equal(live._cut_distance.numpy(), grouped._cut_distance.numpy())
    assert len(grouped.surface_components()[0]) == 2
    assert grouped.activate_piece_dynamics()
    start = grouped.vertices.copy()
    colors = grouped.vertex_colors.copy()
    with patch.object(wp.array, "numpy", side_effect=AssertionError("read in piece step")), \
            patch.object(wp.array, "assign", side_effect=AssertionError("upload in piece step")):
        grouped.step_piece_dynamics(.005, board_top=-.04)
    assert not np.array_equal(start, grouped.vertices)
    np.testing.assert_array_equal(grouped.vertices, grouped.device_vertices.numpy())
    np.testing.assert_array_equal(colors, grouped.vertex_colors)
    print("PASS voxel labels, winding paths, isolation, reset, capacity and curved sweep")


@wp.kernel(enable_backward=False)
def _instances(mask: wp.array(dtype=wp.uint8), ny: int, nz: int, mid: int,
               out: wp.array2d(dtype=wp.uint8)):
    e, i = wp.tid()
    x = i // (ny * nz)
    z = i % nz
    v = mask[i]
    if x == mid + (e % 9) - 4 and (e % 2 == 0 or z >= nz // 2):
        v = wp.uint8(0)
    out[e, i] = v


def run(mask, worlds):
    nx, ny, nz = mask.shape
    minimum = 64
    w = VoxelComponents(mask.shape, worlds=worlds, capacity=32)
    field = wp.empty(w.shape, dtype=wp.uint8)
    wp.launch(_instances, w.shape, inputs=[wp.array(mask.ravel()), ny, nz, nx//2, field])
    w.compute(field, min_voxels=minimum)
    with wp.ScopedCapture() as capture:
        w.compute(field, min_voxels=minimum)
    for _ in range(3):
        wp.capture_launch(capture.graph)
    wp.synchronize_device()
    times = []
    repeat = {1: 100, 64: 10, 512: 3}.get(worlds, 1)
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(repeat):
            wp.capture_launch(capture.graph)
        wp.synchronize_device()
        times.append(time.perf_counter() - start)
    sizes = w.count.numpy()
    all_pairs = w.pairs.numpy()
    cache = []
    for i in range(min(18, worlds)):
        x = mask.copy()
        x[nx//2 + (i % 9) - 4, :, (nz//2 if i%2 else 0):] = 0
        cache.append(reference(x, minimum)[1])
    for i, size in enumerate(sizes):
        pairs = all_pairs[i, :size]
        assert size == len(cache[i % 18])
        np.testing.assert_array_equal(pairs[pairs[:, 0].argsort()], cache[i % 18])
    elapsed = float(np.median(times)) / repeat
    return dict(num_envs=worlds, dimensions=mask.shape, median_env_steps_s=worlds/elapsed,
                median_batch_ms=elapsed*1e3, windows_s=times, window=repeat, failure_count=0,
                peak_warp_pool_bytes=wp.get_mempool_used_mem_high(w.device), min_voxels=minimum,
                split_environments=int(np.count_nonzero(sizes > 1)),
                scope="Six-face connectivity, compact sizes, independent intact and split regions. No rigid physics.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mask", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    wp.init()
    wp.set_device("cuda:0")
    tests()
    if args.mask:
        mask = np.ascontiguousarray(np.load(args.mask)["mask"], dtype=np.uint8)
        results = []
        for worlds in (1, 64, 512, 4096):
            results.append(run(mask, worlds))
            print(results[-1])
            if args.output:
                args.output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
