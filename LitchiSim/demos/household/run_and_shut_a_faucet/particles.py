"""Replay the measured discharge on CUDA, recording one SPH state per camera frame."""

import math

import numpy as np
import warp as wp

from litchisim.engine.backend.sph import _k_accel, _k_density, _k_integrate

from .aerator import RINGS, radii, sample
from .wall import interact, wall


def simulate(path, rates, step_dt, every, rated, device):
    """Use SI units. Group emissions by frame and activate them at their substep."""
    path.mkdir()
    wp.init()
    if not wp.get_device(device).is_cuda:
        raise ValueError("Faucet SPH requires a CUDA device")
    with wp.ScopedDevice(device):
        return _simulate(path, rates, step_dt, every, rated, device)


def _simulate(path, rates, step_dt, every, rated, device):
    # The inlet has an independent fixed rating, even at reduced supply pressure.
    volume, born, x0, v0, gas0, ids0 = sample(rates, step_dt, rated, 0.00118)
    phase0 = np.c_[np.full(len(born), -1.0), np.zeros((len(born), 2)), gas0[:, 1]]
    initial = (x0, v0, gas0, phase0)
    kinds = (wp.vec3, wp.vec3, wp.vec3, wp.vec4)
    substeps = math.ceil(step_dt / 0.0001)
    dt = step_dt / substeps
    stride = every * substeps
    spacing = volume ** (1 / 3)
    h = 2 * spacing
    rho = 998.0
    mass = rho * volume
    density = mass * 315 / (64 * math.pi * h**9)
    pressure = -45 * mass / (math.pi * h**6)
    viscosity = 45 * mass * 0.083 / (math.pi * h**6)
    gravity = wp.vec3(0.0, 0.0, -9.81)
    grid = wp.HashGrid(64, 64, 64, device=device)
    rings = wp.array(RINGS.astype("f"), dtype=wp.vec2)
    # The runner records frame zero after the first controller step.
    emitted = np.searchsorted(born, np.arange(len(rates) * substeps) * dt + step_dt)
    live = np.empty(0, np.int32)
    saved = [arr[:0] for arr in initial]
    injected = drained = direct = outer = 0
    history = []
    for frame, last in enumerate(range(0, len(emitted), stride)):
        upto = int(emitted[last])
        num = len(live)
        limit = num + upto - injected
        if limit:
            ids = np.r_[live, ids0[injected:upto]]
            x, v, gas, phase = [
                wp.array(np.vstack([prev, src[injected:upto]]).astype("f"), dtype=kind)
                for prev, src, kind in zip(saved, initial, kinds, strict=True)
            ]
            acc = wp.empty(limit, dtype=wp.vec3)
            dens = wp.empty(limit, dtype=float)
            grid.reserve(limit)
            for t in range(max(last - stride + 1, 0), last + 1):
                n = int(num + emitted[t] - injected)
                if not n:
                    continue
                grid.build(x[:n], h)
                wp.launch(_k_density, n, [grid.id, x, dens, h, density], device=device)
                wp.launch(
                    _k_accel,
                    n,
                    [
                        grid.id,
                        x,
                        v,
                        dens,
                        acc,
                        h,
                        rho,
                        42.0,
                        pressure,
                        viscosity,
                        gravity,
                    ],
                    device=device,
                )
                wp.launch(
                    interact,
                    n,
                    [grid.id, x, v, acc, phase, gas, h, dt, 3.4],
                    device=device,
                )
                wp.launch(_k_integrate, n, [x, v, acc, dt], device=device)
                wp.launch(
                    wall, n, [x, v, phase, rings, spacing, dt, 6.0], device=device
                )
            # Compact drained carriers only at a recording boundary.
            state = [a.numpy() for a in (x, v, gas, phase)]
            if not all(np.isfinite(a).all() for a in state):
                raise RuntimeError(f"Nonfinite faucet state at frame {frame}")
            keep = state[0][:, 2] > -1.0
            drained += int(np.count_nonzero(~keep))
            direct += int(np.count_nonzero((~keep) & (state[3][:, 0] < 0)))
            outer += int(np.count_nonzero((~keep) & (state[3][:, 1] > 0.098)))
            live = ids[keep]
            saved = [a[keep] for a in state]
            injected = upto
        if len(live) + drained != upto:
            raise RuntimeError(f"Lost water at frame {frame}")
        pos, _, _, phase_host = saved
        touched = phase_host[:, 0] >= 0
        history.append(
            {
                "frame": frame,
                "emitted": upto,
                "drained": drained,
                "particles": len(live),
                "contacted_ml": float(np.sum(touched) * volume * 1e6),
                "beyond_lip": int(np.sum((radii(pos) > 0.180) & (pos[:, 2] < 0.010))),
                "bypass": direct,
                "first_outer": outer + int(np.sum(phase_host[:, 1] > 0.098)),
                "jet_gas_ml": float(phase_host[~touched, 3].sum() * volume * 1e6),
                "settled_gas_ml": float(
                    phase_host[phase_host[:, 0] > 0.16, 3].sum() * volume * 1e6
                ),
            }
        )
        np.savez(path / f"{frame:03d}.npz", pos=pos, phase=phase_host, ids=live)

    return {
        "ml_per_particle": volume * 1e6,
        "emitted_ml": injected * volume * 1e6,
        "drained_ml": drained * volume * 1e6,
        "peak_contacted_ml": max(row["contacted_ml"] for row in history),
        "frames": history,
    }
