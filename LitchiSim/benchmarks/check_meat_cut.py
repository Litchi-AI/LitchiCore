"""Check local blade work, incomplete cuts and isolation in the native VBD scene."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from demos.food.meat_cutting.geometry import make_meat
from demos.food.meat_cutting.physics import _release
from demos.food.meat_cutting.run import DEFAULT_CONFIG
from demos.food.meat_cutting.scene import build


# Each row perturbs only the drive, after the CUDA graph has already been captured.
CASES = ("default", "shifted", "disabled", "miss", "shallow")
OFFSETS = np.array([[0, 0, 0], [-.014, 0, 0], [0, 0, 0], [0, 0, .070], [-.045, 0, .0292]], np.float32)


@contextmanager
def device_only():
    copy = wp.copy

    def checked_copy(dest, src, *args, **kwargs):
        if not (src.device.is_cuda and dest.device == src.device):
            raise AssertionError(f"step transfer from {src.device} to {dest.device}")
        return copy(dest, src, *args, **kwargs)

    with patch.object(wp.array, "numpy", side_effect=AssertionError("host readback")), \
            patch.object(wp, "copy", checked_copy):
        yield


def advance(setup, count):
    with device_only():
        for _ in range(count):
            setup.step(setup.runtime_backend.time, {})


def check_work(device):
    """One quadrature point under load, airborne, co-moving or lightly loaded."""
    with wp.ScopedDevice(device):
        speed = np.zeros((4, 6), np.float32)
        speed[:, 1] = .02
        v = np.zeros((8, 3), np.float32)
        v[4:6, 1] = .02
        dt = .002
        force = wp.zeros(8, dtype=wp.vec3)
        reaction = wp.zeros(4, dtype=wp.vec3)
        travel = wp.zeros(4, dtype=float)
        # Choose G*A = 1.2 mJ, giving a 1 N saturated traction.
        wp.launch(_release, (4, 1), [
            wp.array(v, dtype=wp.vec3), force, wp.array(speed, dtype=wp.spatial_vector), reaction,
            wp.array([[0, 1]], dtype=wp.vec2i), wp.ones(4), wp.ones(4),
            wp.array([.0012], dtype=float), travel, wp.full(4, -1., dtype=float),
            wp.array([1., 0., 1., .02], dtype=float), wp.zeros(4), dt, 2,
            wp.ones(4, dtype=int), wp.ones(4), 1, wp.zeros((4, 1), dtype=int), wp.zeros(4, dtype=int),
        ])
        load = force.numpy().reshape(4, 2, 3).sum(axis=1)
        np.testing.assert_allclose(load, -reaction.numpy(), atol=1.e-7)
        work = travel.numpy()  # equivalent displacement times 1 N
        np.testing.assert_allclose(work[:3], [.02*dt, 0, 0], rtol=1.e-6)
        np.testing.assert_allclose(work, dt * load[:, 1] * (speed[:, 1] - v[::2, 1]), atol=1.e-10)
        if not 0 < work[3] < work[0]:
            raise AssertionError("local pressure must limit crack advance")
        return work.tolist()


def verify_controls(setup, order):
    w = setup.runtime_backend
    incomplete = {e for e, i in enumerate(order) if CASES[i] in ("miss", "shallow")}
    try:
        setup.verify()
    except RuntimeError:
        if w.invalid.numpy()[0] or set(w.failures) != incomplete:
            raise
    if set(w.failures) != incomplete or len(w.results) != w.n:
        raise AssertionError("only the air and shallow strokes should fail full-cut verification")

    for r in w.results:
        for check in ("finite", "positive_volume", "board_clearance", "mass_conserved"):
            if not r["checks"][check]:
                raise AssertionError((check, r))


def rollout(setup, order):
    w = setup.runtime_backend
    enabled = np.asarray([CASES[i] != "disabled" for i in order], np.int32)
    w.enabled.assign(enabled)
    w.control_offset.zero_()
    frames = round(setup.duration / setup.dt)

    advance(setup, 30)
    w.control_offset.assign(OFFSETS[order])
    advance(setup, 220)
    knife_x = w.state.body_q.numpy()[:, 0]
    early = w.cut_time.numpy().reshape(w.n, -1)
    advance(setup, frames - 250)
    cuts = w.cut_time.numpy().reshape(w.n, -1)
    np.testing.assert_array_equal(early[early >= 0], cuts[early >= 0])
    verify_controls(setup, order)

    mesh = w.mesh
    x = mesh.points[mesh.pairs[:, 0], 0]
    pitch = w.cfg["meat"]["size_m"][0] / w.cfg["meat"]["cells"][0]
    displacement = w.cut_travel.numpy().reshape(w.n, -1)
    stiffness = w.model.spring_stiffness.numpy().reshape(w.n, -1)
    np.testing.assert_array_equal(stiffness == 0, cuts >= 0)
    np.testing.assert_array_equal(w.samples.broken.numpy(), (cuts >= 0).reshape(w.n, -1, mesh.section_size).sum(axis=2))
    np.testing.assert_array_equal(w.samples.separated.numpy(), [int(i < 2) for i in order])
    results = {}
    for e, i in enumerate(order):
        r = w.results[e]
        name = CASES[i]
        hit = cuts[e] >= 0
        if name == "miss" or name == "disabled":
            if hit.any() or displacement[e].any() or (name == "miss" and r["max_blade_contacts"]):
                raise AssertionError((name, r))
        else:
            if not hit.any() or not np.all(np.abs(x[hit] - knife_x[e]) <= pitch / 2):
                raise AssertionError((name, "damage outside the engaged section", r))
            if name == "shallow" and not (0 < hit.sum() < mesh.section_size and
                                           r["max_blade_contacts"] and r["complete_sections"] == 0):
                raise AssertionError((name, r))
        results[name] = dict(cuts=int(hit.sum()), section_x_m=r["cut_section_x_m"],
                             knife_x_m=float(knife_x[e]), gap_m=r["median_slice_gap_m"],
                             contacts=r["max_blade_contacts"], min_volume_ratio=r["minimum_volume_ratio"],
                             indentation_m=r["peak_indentation_m"])
    if results["default"]["section_x_m"] == results["shifted"]["section_x_m"]:
        raise AssertionError("lateral shift broke the same section")
    return results, cuts[np.argsort(order)]


def second_stroke(setup, order):
    """Draw again in the shallow world without resetting any material."""
    w = setup.runtime_backend
    e = int(np.flatnonzero(order == CASES.index("shallow"))[0])
    before = w.cut_time.numpy().reshape(w.n, -1)
    # Restart just this drive after retraction. The other knives stay up.
    frames, offsets = w.frame.numpy(), w.control_offset.numpy()
    frames[e] = 0
    offsets[e, 0] = -.022
    w.frame.assign(frames)
    w.control_offset.assign(offsets)
    advance(setup, 380)
    verify_controls(setup, order)
    after = w.cut_time.numpy().reshape(w.n, -1)
    np.testing.assert_array_equal(before[before >= 0], after[before >= 0])
    new = (after >= 0) & (before < 0)
    if new.sum() != new[e].sum() or not new[e].any() or w.samples.separated.numpy()[e]:
        raise AssertionError("two incomplete strokes must leave both bridges intact")
    x = w.mesh.points[w.mesh.pairs[:, 0], 0]
    positions = np.unique(x[after[e] >= 0])
    if len(positions) != 2 or np.any(np.isin(x[new[e]], x[before[e] >= 0])):
        raise AssertionError("second stroke did not cut fresh stock")
    return dict(section_x_m=positions.tolist(), additional_cuts=int(new[e].sum()))


def check(device):
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    cfg["sim"].update(device=device, num_envs=len(CASES))
    setup = build(cfg)
    try:
        w = setup.runtime_backend
        work = check_work(w.device)
        other = make_meat(dict(cfg["meat"], slice_thickness_m=.05), w.board_z)
        for key in vars(other):
            np.testing.assert_array_equal(getattr(w.mesh, key), getattr(other, key))
        rest_mass = w.rest_det.astype(float).sum() * cfg["meat"]["density_kg_m3"] / 6
        np.testing.assert_allclose(w.mass, rest_mass, rtol=1e-6)
        order = np.arange(w.n)
        first, times = rollout(setup, order)
        graph = w.graph
        with device_only():
            w.reset()
        np.testing.assert_array_equal(w.state.particle_q.numpy(), w.model.particle_q.numpy())
        np.testing.assert_array_equal(w.model.spring_stiffness.numpy(), w.initial_stiffness.numpy())
        np.testing.assert_array_equal(w.model.spring_damping.numpy(), w.initial_damping.numpy())
        if (w.cut_time.numpy() >= 0).any() or any(buf.numpy().any() for buf in
                (w.edge_load, w.cut_travel, w.frame, w.clock, w.samples.separated, w.samples.broken)):
            raise AssertionError("reset retained contact or fracture state")
        swapped = np.roll(order, 2)
        second, replay = rollout(setup, swapped)
        if w.graph is not graph or graph is None:
            raise AssertionError("reset invalidated the integrated graph")
        np.testing.assert_array_equal(times >= 0, replay >= 0)
        return dict(contact_work_j=work, cases=first, permuted=second,
                    second_stroke=second_stroke(setup, swapped), max_cut_time_delta_s=float(np.max(abs(times-replay))),
                    mass_kg=w.mass, interfaces=len(w.mesh.pairs) // w.mesh.section_size)
    finally:
        setup.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(check(args.device), indent=2, allow_nan=False)
    print(result)
    if args.output:
        args.output.write_text(result + "\n")
