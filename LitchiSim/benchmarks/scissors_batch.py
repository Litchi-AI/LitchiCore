"""Native scissors throughput, intervention/reset and finite-kerf regressions.

Run one size per process. Keep all measurements and asset caches under an
explicit output root. Only complete, successful episodes get a task rate.
"""
import argparse
from contextlib import contextmanager
from itertools import product
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import warp as wp
import yaml

from demos.industrial.scissors_cutting.scene import build
from litchisim.engine.backend.custom.device import cuda_device


@contextmanager
def device_only():
    """Audit Python-visible transfers separately from throughput."""
    copy = wp.copy

    def transfer(dest, src, *args, **kwargs):
        if not src.device.is_cuda or src.device != dest.device:
            raise AssertionError(f"unexpected copy from {src.device} to {dest.device}")
        return copy(dest, src, *args, **kwargs)

    with (patch.object(wp, "copy", transfer),
          patch.object(wp.array, "numpy", side_effect=AssertionError("Warp host read")),
          patch.object(torch.Tensor, "cpu", side_effect=AssertionError("Torch host read")),
          patch.object(torch.Tensor, "item", side_effect=AssertionError("Torch scalar read"))):
        yield


def contact_check(b, sheet):
    """Test coupled unilateral reactions, a tensile removal and a retry."""
    from demos.industrial.scissors_cutting.device_contact import _solve, contact_buffers

    c = contact_buffers(b.n)
    c.stiffness = sheet.cfg["contact_stiffness_N_m"]
    ids = sheet.free[::5].astype(np.int32)
    width = len(ids)
    slot = np.zeros(c.vertex.shape, np.int32)
    slot[:, :width] = ids
    c.vertex.assign(slot)
    c.key.assign(slot)
    normal = np.zeros((*slot.shape, 3))
    normal[:, :, 2] = 1.
    c.normal.assign(normal)
    c.count.fill_(width)
    b.op.active.fill_(1)
    compliance = b.op.compliance.numpy()[:, ids][:, :, ids]
    maximum = 0.
    for k in range(3):
        depth = np.zeros(slot.shape)
        depth[:, :width] = np.linspace(1.e-5, 1.e-4, b.n)[:, None]
        if k == 1:
            depth[1::2, :width] *= -1.
        if k == 2:
            depth[:, :width:2] *= -1.
        c.depth.assign(depth)
        wp.launch(_solve, (b.n, 512), block_dim=512, inputs=[b.op, c, 0])
        f = c.force.numpy()[:, :width]
        gap = depth[:, :width] - np.einsum("bij,bj->bi", compliance, f)
        expected = sheet.cfg["contact_stiffness_N_m"]*np.maximum(gap, 0.)
        np.testing.assert_allclose(f, expected, rtol=0., atol=2.e-8)
        if b.op.failed.numpy().any() or not np.isfinite(f).all() or np.any(f < 0.) or not f.any():
            raise AssertionError("missing or invalid sheet reaction")
        maximum = max(maximum, float(abs(f-expected).max()))
    return maximum


def support_check():
    """Two overlapping candidates. Compliance at the first lifts the second."""
    from demos.industrial.scissors_cutting.device_contact import _solve, contact_buffers
    from litchisim.engine.backend.custom.sheet_batch import Operator

    op = Operator()
    op.active = wp.ones(1, dtype=int)
    op.failed = wp.zeros(1, dtype=int)
    op.compliance = wp.array([[[.1, .09], [.09, .1]]], dtype=wp.float64)
    c = contact_buffers(1)
    c.stiffness = 100.
    c.count.fill_(2)
    c.vertex[0, :2].assign(np.array([0, 1], dtype=np.int32))
    c.key[0, :2].assign(np.array([0, 1], dtype=np.int32))
    c.depth[0, :2].assign(np.array([.001, .00001]))
    wp.launch(_solve, (1, 512), block_dim=512, inputs=[op, c, 1])
    np.testing.assert_array_equal(op.failed.numpy(), 0)
    np.testing.assert_allclose(c.force.numpy()[0, :2], [.001/.11, 0.], rtol=1.e-12, atol=0.)


def seam_check(card):
    """Three samples straddling a shared wedge boundary should each see one blade face."""
    from demos.industrial.scissors_cutting.device_contact import _contacts, contact_buffers
    from litchisim.engine.backend.custom.sheet_batch import Operator
    from litchisim.engine.backend.custom.sheet_topology import Counts, Mesh

    contact = card.contact
    body = card.bottom
    origin = contact.data.xpos[0, body:body+1].numpy()[0]
    basis = contact.data.xmat[0, body:body+1].numpy()[0]
    points = np.zeros((3, 3))
    points[:, 0] = card.edge_x[2]+np.asarray([-2.e-6, 0., 2.e-6])
    points[:, 2] = .001+card.face_gap*.5
    info = Counts()
    info.vertices = len(points)
    m = Mesh()
    m.info = wp.array([info], dtype=Counts)
    m.x = wp.array((origin+points@basis.T)[None], dtype=wp.vec3d)
    m.fixed = wp.zeros(m.x.shape, dtype=int)
    op = Operator()
    op.active = wp.ones(1, dtype=int)
    op.failed = wp.zeros(1, dtype=int)
    op.normal = wp.array(np.tile(basis[:, 2], (1, len(points), 1)), dtype=wp.vec3d)
    c = contact_buffers(1)
    c.radius, c.skin = contact.params.radius, contact.params.skin
    c.count.zero_()
    wp.launch(_contacts, (1, len(contact.geometry[0]), len(points)),
              inputs=[m, op, c, *contact.geometry])
    np.testing.assert_array_equal(op.failed.numpy(), 0)
    n = int(c.count.numpy()[0])
    lower = c.body.numpy()[0, :n] == body
    np.testing.assert_array_equal(np.sort(c.vertex.numpy()[0, :n][lower]), np.arange(len(points)))
    np.testing.assert_allclose(c.normal.numpy()[0, :n][lower]@basis[:, 2], -1., rtol=1.e-5)


def geometry(cfg):
    """Two separate angled cuts, a closed interior hole and a missed stroke."""
    from benchmarks.check_sheet import reference
    from demos.industrial.scissors_cutting.sheet import ElasticSheet
    from litchisim.engine.backend.custom import sheet_topology as topology
    from litchisim.engine.backend.custom.sheet_batch import SheetBatch
    from litchisim.engine.backend.custom.swept_area import SweptArea

    mat, sim = cfg["material"], cfg["sim"]
    s = ElasticSheet(mat, np.zeros(3), np.eye(3), sim["dt"]/sim["substeps"], device=sim["device"])
    n = 4
    b = SheetBatch(s, n, mat["vertex_capacity"], np.zeros((n, 3)), clamp_y=.032-1.e-10,
                   detached_fraction=.15)
    t = wp.zeros(n, dtype=float)
    b.reset(t)
    b.step()
    predicted = reference(s, s.x, s.v)
    error = np.max(np.abs(b.mesh.x.numpy()[:, :len(s.x)]-predicted))
    if error >= 2.e-8:
        raise AssertionError(f"uncut elastic mismatch {error}")
    b.reset(t)
    reaction_error = contact_check(b, s)
    support_check()
    m = b.mesh
    debit = wp.empty(n, dtype=wp.float64)
    sweep = SweptArea(n, 1, device=sim["device"])
    corners = np.array(list(product([-1., 1.], repeat=3)))
    angles = np.array([.27, -.18, .35, 0.])
    rotation = Rotation.from_euler("z", angles[:, None]).as_matrix()
    size = np.array([[.025, .00004, .001], [.025, .00007, .001], [.004, .00004, .001], [.005, .001, .001]])
    box = (corners*size[:, None]) @ rotation.transpose(0, 2, 1)
    target = np.r_[mat["width_m"]*2*size[:2, 1]/np.cos(angles[:2]), 4*np.prod(size[2, :2]), 0.]
    peak = 0.
    for i in range(2):
        points = box.copy()
        points[:, :, 1] += -.0062+.014*i
        points[-1, :, 0] += .1
        sweep.hulls.corners.assign(np.tile(points, (1, 2, 1)))
        topology.measure(sweep, m)
        sweep.validate()
        wp.launch(topology.subtract, n, inputs=[m, sweep.hulls, sweep.active, 1, debit])
        b.rebuild(t)
        info = m.info.numpy()
        if info["invalid"].any() or b.op.failed.numpy().any():
            raise AssertionError(f"failed rebuild {info}")
        peak = max(peak, float(np.max(np.abs(target-debit.numpy()))))
        np.testing.assert_allclose(debit.numpy(), target, rtol=0., atol=2.e-12)
        np.testing.assert_array_equal(info["components"], [2+i, 2+i, 1, 1])
        np.testing.assert_array_equal(info["changes"], [1+i, 1+i, 1+i, 0])
        expected = (s.initial_area-info["removed"])*mat["density_kg_m3"]*mat["thickness_m"]
        mass = m.mass.numpy()
        np.testing.assert_allclose(np.where(np.arange(mass.shape[1]) < info["vertices"][:, None],
                                            mass, 0.).sum(axis=1), expected, atol=2.e-14, rtol=0.)
    b.step()
    x = m.x.numpy()
    np.testing.assert_allclose(x[3, :len(s.x)], predicted, atol=2.e-8, rtol=0.)
    if b.op.failed.numpy().any():
        raise AssertionError("nonfinite remeshed dynamics")
    b.reset(t)
    np.testing.assert_array_equal(m.info.numpy()["changes"], 0)
    np.testing.assert_array_equal(m.faces.numpy()[:, :len(s.faces)], np.broadcast_to(s.faces, (n, *s.faces.shape)))
    return dict(contact_max_error_N=reaction_error, elastic_max_error_m=float(error), area_max_error_m2=peak, changes=info["changes"].tolist(),
                components=info["components"].tolist(), reset=True)


def describe(values):
    return dict(min=float(np.min(values)), median=float(np.median(values)), max=float(np.max(values)))


def native(args, cfg, result):
    n, device = args.num_envs, cfg["sim"]["device"]
    if args.controls and (n < 2 or args.probe_steps):
        raise ValueError("use at least two worlds and complete episodes for controls")
    actions = np.zeros((n, 4), dtype=np.float32)
    actions[:, 0] = 1.
    if args.controls:
        actions[1::2, 0] = 0.
    elif not args.nominal:
        actions[:, 1] = np.linspace(0., 8.e-5, n)
    result["target_dx_m"] = describe(actions[:, 1])
    start = time.perf_counter()
    setup = build(cfg)
    w = setup.runtime_backend
    try:
        action = wp.array(actions, dtype=float, device=device)
        rigid = w.servo.cuda
        if rigid.data.nworld != n or w.card.batch.mesh.x.device != rigid.device:
            raise AssertionError("scene is missing independent CUDA state")
        wp.synchronize_device(device)
        result["setup_s"] = time.perf_counter()-start
        print("setup", result["setup_s"], flush=True)
        total = round(setup.duration/setup.dt)
        ticks = args.probe_steps or total
        if not 6 <= ticks <= total:
            raise ValueError("need 6 to one complete episode of scene steps")
        warm = min(50, ticks//6)
        width, remainder = divmod(ticks-warm, 5)
        warm += remainder
        inputs = {"scissors_action": action}

        def advance(count):
            start = time.perf_counter()
            for _ in range(count):
                setup.step(rigid.steps*w.h, inputs)
            wp.synchronize_device(device)
            return time.perf_counter()-start

        initial_q = rigid.data.qpos.numpy().copy()
        result.update(dt=w.dt, substeps=w.substeps, warmup=warm, steps=ticks, window=width)
        if args.controls:
            seam_check(w.card)
            # Capture on the nominal actions, then switch the commands on
            # the already running graphs before the closing stroke.
            inputs["scissors_action"] = w.servo.default_action
            with device_only():
                advance(warm)
            inputs["scissors_action"] = action
            early_q = rigid.data.qpos.numpy().copy()
        else:
            result["warmup_s"] = advance(warm)
        windows = []
        for i in range(5):
            if args.controls:
                with device_only():
                    advance(width)
            else:
                windows.append(advance(width))
                print("window", i+1, windows[-1], flush=True)
        result["windows_s"] = windows
        result["peak_warp_pool_bytes"] = wp.get_mempool_used_mem_high(device)
        result["peak_torch_bytes"] = torch.cuda.max_memory_allocated(device)
        if rigid.steps != ticks*w.substeps:
            raise AssertionError("incomplete advance")
        scores = w.scores()
        result["ranges"] = {k: describe(x) for k, x in scores.items() if k not in ("valid", "success", "severed")}
        result["invalid_ids"] = np.flatnonzero(~scores["valid"]).tolist()
        result["failed_ids"] = np.flatnonzero(~scores["success"]).tolist() if ticks == total else None
        result["passed"] = int(scores["success"].sum()) if ticks == total else None
        result["complete_episode"] = ticks == total
        result["iteration_limit_flags"] = int((scores["rigid_overflow"] & rigid.iteration_flags != 0).sum())
        if result["invalid_ids"]:
            raise AssertionError("invalid trajectory or storage overflow")
        if args.controls:
            expected = actions[:, 0] > 0
            graph = rigid.graph
            # Reset only a successful world after fracture. Check both the
            # intact neighbors and any other detached worlds before resuming.
            mask = np.arange(n) == 0
            select = wp.array(mask, dtype=wp.bool, device=device)
            saved_q = rigid.data.qpos.numpy().copy()
            mesh = w.card.batch.mesh
            saved_x = mesh.x.numpy().copy()
            saved_faces = mesh.faces.numpy().copy()
            with device_only():
                w.reset(select)
            partial = w.scores()
            for key in ("changes", "removed_area_m2", "fracture_work_J", "cut_work_J",
                        "peak_strain", "peak_grip_N", "peak_contact_N"):
                np.testing.assert_array_equal(partial[key][~mask], scores[key][~mask])
                np.testing.assert_array_equal(partial[key][mask], 0.)
            np.testing.assert_array_equal(rigid.data.qpos.numpy()[~mask], saved_q[~mask])
            np.testing.assert_array_equal(rigid.data.qpos.numpy()[mask], initial_q[mask])
            np.testing.assert_array_equal(mesh.x.numpy()[~mask], saved_x[~mask])
            np.testing.assert_array_equal(mesh.faces.numpy()[~mask], saved_faces[~mask])
            result["selective_reset"] = True
            with device_only():
                w.reset()
            np.testing.assert_array_equal(rigid.data.qpos.numpy(), initial_q)
            zeros = w.scores()
            for field in ("changes", "removed_area_m2", "fracture_work_J", "cut_work_J", "peak_strain",
                          "peak_contact_N", "peak_brake_Nm", "peak_drift_m", "peak_grip_N"):
                np.testing.assert_array_equal(zeros[field], 0.)
            np.testing.assert_array_equal(zeros["components"], 1)
            inputs["scissors_action"] = w.servo.default_action
            with device_only():
                advance(warm)
            result["reset_max_qpos_error"] = float(np.max(abs(early_q-rigid.data.qpos.numpy())))
            np.testing.assert_allclose(early_q, rigid.data.qpos.numpy(), rtol=0., atol=1.e-4)
            if rigid.graph is not graph:
                raise AssertionError("step graph changed across reset")
            result["replayed"] = warm
            np.testing.assert_array_equal(scores["success"], expected)
            np.testing.assert_array_equal(scores["changes"][~expected], 0)
            np.testing.assert_array_equal(scores["fracture_work_J"][~expected], 0.)
            return
        if ticks == total:
            result["visible_world"] = setup.verify()
        else:
            result["scope"] = "partial trajectory, no task acceptance"
        result.update(median_env_steps_s=float(n*width/np.median(windows)),
                      aggregate_env_steps_s=float(n*width*5/sum(windows)),
                      median_batch_ms=float(1000*np.median(windows)/width),
                      rate_range=describe(n*width/np.asarray(windows)))
    finally:
        setup.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe-steps", type=int, default=0)
    parser.add_argument("--vertex-capacity", type=int, help="Override storage only, keep the mesh pitch")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--controls", action="store_true")
    mode.add_argument("--nominal", action="store_true")
    mode.add_argument("--geometry", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = cuda_device(args.device)
    wp.set_device(device)
    cfg = yaml.safe_load(Path("configs/scissors_cutting.yaml").read_text())
    cfg["sim"].update(num_envs=args.num_envs, device=str(device))
    cfg["assets"]["cache_dir"] = str(args.output.with_suffix(".assets"))
    if args.vertex_capacity is not None:
        cfg["material"]["vertex_capacity"] = args.vertex_capacity
    result = dict(device=device.name, warp=wp.__version__, torch=torch.__version__,
                  vertex_capacity=cfg["material"]["vertex_capacity"],
                  num_envs=4 if args.geometry else args.num_envs, nominal=args.nominal,
                  scope="geometry" if args.geometry else "controls" if args.controls else "native")
    try:
        if args.geometry:
            result.update(geometry(cfg))
        else:
            native(args, cfg, result)
    except Exception as exc:
        result["error"] = repr(exc)
        raise
    finally:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("PASS", result.get("median_env_steps_s", result["scope"]), flush=True)


if __name__ == "__main__":
    main()
