"""Check batched solvers against the original sparse equilibrium and scalar film on CUDA."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import warp as wp
import yaml
from benchmarks.beam_fixture import FlexureBatch, FlexureFixture
from litchisim.engine.backend.custom.surface_film import SurfaceFilm
from litchisim.engine.backend.custom.surface_film_batch import PadInputs


def check_beam(device):
    cfg = yaml.safe_load(Path(__file__).with_name("beam_fixture.yaml").read_text())
    for control in ("displacement", "force"):
        cfg["fixture"]["control"] = control
        model = FlexureFixture(cfg)
        with np.testing.assert_raises(ValueError):
            model.response.at_depth(-np.inf, unilateral=True)
        amplitudes = np.array([0.0, 0.2, 0.8, 1.0, 1.05]) * (
            model.stroke if control == "displacement" else model.max_load
        )
        batch = FlexureBatch(model, amplitudes, device=device)
        initial = batch.read().copy()
        peak = np.zeros(len(amplitudes))
        excursion = np.zeros(len(amplitudes))
        free = model.tare.deflection_m[model.mid]
        for k in range(round(cfg["sim"]["duration"] / model.dt)):
            batch.step()
            factor = model.load_fraction((k + 1) * model.dt)
            observed = batch.read()
            for j, a in enumerate(amplitudes):
                if control == "force":
                    load = model.gravity_load.copy()
                    force = a * factor
                    load[model.mid] += force
                    expected = model.beam.solve(load)
                    depth = expected.deflection_m[model.mid]
                else:
                    depth = free - model.clearance + a * factor
                    expected = (
                        model.beam.solve(model.gravity_load, prescribed=(model.mid, depth))
                        if depth > free
                        else model.tare
                    )
                    force = expected.constraint_force_n
                peak[j] = max(peak[j], force)
                excursion[j] = max(excursion[j], expected.deflection_m[model.mid] - free)
                ref = np.r_[
                    expected.deflection_m,
                    expected.rotation_rad,
                    expected.support_reactions_n,
                    depth,
                    force,
                    peak[j],
                    excursion[j],
                ]
                np.testing.assert_allclose(observed[j, :-1], ref, atol=5e-11, rtol=1e-10)
        batch.verify()
        assert np.max(observed[:, -1]) < 1e-9
        batch.reset()
        assert batch.steps == 0
        np.testing.assert_array_equal(batch.read(), initial)
        print("PASS full fixture cycle", control, "5 independent amplitudes")


def check_film(device, depth, dt=0.005):
    stress = depth > 0.001 and dt >= 0.005
    cfg = yaml.safe_load(Path("configs/mopping.yaml").read_text())
    # Unequal x/y spacings, nonuniform concentrations, and a tiny almost-full pad.
    spec = dict(cfg["film"], x_m=[-0.058, 0.057], y_m=[-0.04, 0.047], resolution_m=0.005)
    pad = dict(
        cfg["mop"], nx=3, ny=4, width_m=0.051, length_m=0.061, capacity_m3=2.0e-7, initial_water_m3=1.4e-7
    )
    rng = np.random.default_rng(13)
    base = SurfaceFilm(spec, pad, initial_depth=lambda x, y: rng.uniform(0, depth, x.shape))
    base.pigment *= rng.uniform(0.2, 2, base.h.shape)
    base.initial_dirt = base.dirt_total()
    with np.testing.assert_raises_regex(ValueError, "CUDA"):
        base.batch(1, device="cpu")
    n = 4
    worlds = [copy.deepcopy(base) for _ in range(n)]
    batch = base.batch(n, device=device)
    p = np.array([[0.0, 0.0, 0.0], [0.0, 0.02, 0.01], [0.04, -0.02, 0.0], [0.13, 0.1, 0.02]])
    a = np.arange(n) * 0.31
    r = np.tile(np.eye(3), (n, 1, 1))
    r[:, 0, 0] = r[:, 1, 1] = np.cos(a)
    r[:, 0, 1] = -np.sin(a)
    r[:, 1, 0] = np.sin(a)
    v = rng.uniform(-0.7, 0.7, (n, 3))
    force = rng.uniform(-0.5, 3, (n, base.cells))
    force[0] = 0.0
    # Lane 3 is out of contact and lane 0 exerts no load, despite overlapping geometry.
    for tick in range(30):
        absorb = tick >= 3
        p[1, 0] += 0.00045
        controls = PadInputs.from_numpy(p, r, force, v, device=device)
        batch.step(dt, controls, absorption=absorb)
        for j, w in enumerate(worlds):
            w.step(dt, p[j], r[j], force[j], v[j], absorption=absorb)
            state = batch.read_environment(j)
            for field, value in state.items():
                expected = getattr(w, field)
                if stress and tick >= 10:
                    # Four-mm puddles at 5 ms repeatedly hit the donor limiter.
                    # At dry fronts a cell can switch donors under a one-ULP
                    # perturbation. Bound the integrated discrepancy as well as
                    # the worst difference relative to the field maximum.
                    delta = np.abs(value - expected)
                    assert delta.sum() <= 1.0e-8 * np.abs(expected).sum() + 1.0e-15
                    assert delta.max() <= 1.0e-7 * np.abs(expected).max() + 1.0e-15
                else:
                    np.testing.assert_allclose(value, expected, rtol=2.0e-9, atol=1.0e-12)
            assert np.min(state["h"]) >= 0 and np.min(state["pigment"]) >= 0
            assert np.all(state["load"] <= base.capacity + 1.0e-15)
            if not absorb or j in (0, 3):
                np.testing.assert_array_equal(state["load"], base.load)
    if stress:
        np.testing.assert_allclose(worlds[1].load.max(), base.capacity.max(), atol=1.0e-17, rtol=0.0)
    assert batch.validate().max() < 1.0e-12
    batch.reset()
    for j in range(n):
        for field, value in batch.read_environment(j).items():
            np.testing.assert_array_equal(value, getattr(base, field))
    assert np.all(batch.validate() == 0.0)
    print(f"PASS {depth} m film at {dt} s, conservation, capacity, isolation, disabled uptake and reset")


def check_dry_front(device):
    """Wet cells must flow into a dry region. Clear sticky pad demand when uptake stops."""
    cfg = yaml.safe_load(Path("configs/mopping.yaml").read_text())
    spec = dict(cfg["film"], x_m=[-0.055, 0.055], y_m=[-0.045, 0.045], resolution_m=0.005)
    w = SurfaceFilm(spec, cfg["mop"], initial_depth=lambda x, y: 0.0007 * (x < -0.002))
    batch = w.batch(1, device=device)
    p, r, f, v = np.zeros(3), np.eye(3), np.ones(w.cells), np.array([0.35, -0.12, 0.0])
    pad = PadInputs.from_numpy(p[None], r[None], f[None], v[None], device=device)
    dry = w.h == 0.0
    for absorb in (True, False, False, True):
        previous = w.load.copy()
        w.step(0.005, p, r, f, v, absorption=absorb)
        batch.step(0.005, pad, absorption=absorb)
        state = batch.read_environment(0)
        for key, value in state.items():
            np.testing.assert_allclose(value, getattr(w, key), rtol=2.0e-9, atol=1.0e-12)
        assert np.any(state["h"][dry] > 0)
        if not absorb:
            np.testing.assert_allclose(state["load"], previous, rtol=0, atol=1.0e-17)
    assert batch.validate().max() < 1.0e-12
    print("PASS wet and dry boundary, finite uptake and disabling absorption mid-stroke")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    opts = p.parse_args()
    wp.init()
    check_beam(opts.device)
    check_film(opts.device, 0.0008)
    check_film(opts.device, 0.004, dt=0.00005)
    check_film(opts.device, 0.004)
    check_dry_front(opts.device)
