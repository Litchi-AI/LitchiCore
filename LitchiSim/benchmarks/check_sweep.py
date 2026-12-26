"""CUDA preview of a finite moving kerf against independent deforming cards."""
import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import warp as wp
import yaml

from demos.industrial.scissors_cutting.sheet import ElasticSheet
from litchisim.engine.backend.custom.swept_area import SweptArea


def reference(sheet, x, points):
    origin = points.mean(0)
    planes = np.unique(np.round(ConvexHull(points-origin).equations, 12), axis=0)
    normals = planes[:, :3]
    sheet.x = x
    return sheet.cut(normals, normals @ origin-planes[:, 3], commit=False)


def trial(sheet, n, device):
    p = SweptArea(n, 2, device=device)
    p.topology(sheet.uv, sheet.faces)
    ref = np.column_stack([sheet.uv, np.zeros(len(sheet.uv))])
    x = np.repeat(ref[None], n, axis=0)
    offset = np.linspace(0., 1., n)
    x[:, :, 1] *= 1.+.04*offset[:, None]
    x[:, :, 2] += .0001*np.sin(x[:, :, 0]*180+offset[:, None])
    box = np.array(list(product((-1., 1.), repeat=3))) * [.009, .00015, .00004]
    start = box + [0., -.001, 0.]
    end = Rotation.from_euler('z', .02).apply(box) + [.003, .002, 0.]
    points = np.stack((np.vstack((start, end)), np.vstack((end, end))))
    corners = np.repeat(points[None], n, axis=0)
    corners[:, :, :, 0] += .023*offset[:, None, None]
    pose = Rotation.from_rotvec([.03, .5, .27]).as_matrix()
    x = x @ pose.T + [.05, -.22, .5]
    corners = corners @ pose.T + [.05, -.22, .5]
    p.hulls.corners.assign(corners.reshape(-1, 16, 3))
    positions = wp.array(x, dtype=wp.vec3d, device=device)
    p.measure(positions)
    with wp.ScopedCapture(device=device) as capture:
        p.measure(positions)
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    p.validate()
    elapsed = []
    iterations = 20 if n <= 512 else 5
    for _ in range(5):
        begin = time.perf_counter()
        for _ in range(iterations):
            wp.capture_launch(capture.graph)
        wp.synchronize_device(device)
        elapsed.append(time.perf_counter()-begin)
    actual = p.hulls.area.numpy().reshape(n, 2)
    p.validate()
    if not np.isfinite(actual).all() or (actual < 0.).any() or actual[0, 0] <= 0.:
        raise AssertionError("invalid areas")
    ids = np.linspace(0, n-1, min(n, 24), dtype=int)
    expected = np.array([[reference(sheet, x[i], piece) for piece in corners[i]] for i in ids])
    np.testing.assert_allclose(actual[ids], expected, atol=2.e-13, rtol=1.e-8)
    p.active.fill_(0)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(p.hulls.area.numpy(), 0.)
    p.active.fill_(1)
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(p.hulls.area.numpy().reshape(n, 2), actual, atol=1.e-17, rtol=1.e-10)
    return dict(worlds=n, pieces=2, triangles=len(sheet.faces), sweeps_per_window=iterations,
                windows_s=elapsed, median_world_steps_s=n*iterations/float(np.median(elapsed)),
                batch_ms=1000*float(np.median(elapsed))/iterations, checked_ids=ids.tolist(),
                peak_warp_pool_bytes=wp.get_mempool_used_mem_high(device),
                maximum_error_m2=float(np.max(np.abs(actual[ids]-expected))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True, type=Path)
    opts = parser.parse_args()
    wp.config.use_precompiled_headers = False
    wp.init()
    wp.set_device(opts.device)
    cfg = yaml.safe_load(Path("configs/scissors_cutting.yaml").read_text())
    material = ElasticSheet(cfg["material"], np.zeros(3), np.eye(3),
                            cfg["sim"]["dt"]/cfg["sim"]["substeps"], device=opts.device)
    data = {}
    for count in (1, 64, 512, 4096):
        data[count] = trial(material, count, opts.device)
        print(count, data[count]["median_world_steps_s"], data[count]["maximum_error_m2"], flush=True)
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    opts.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
