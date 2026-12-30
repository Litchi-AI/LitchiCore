"""Check free-beam CUDA modes against SciPy and optionally time fixture setup."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from scipy.linalg import eigh
import torch

from demos.household.play_a_chime_phrase import bars
from demos.household.pool_shot.sound import shaft
from litchisim.engine.backend.custom.beam import (
    _beam_stiffness,
    free_bending_modes,
    free_bending_modes_batch,
)


def check_mesh(x, count, device):
    material = dict(bending_rigidity_nm2=12., shear_rigidity_n=1.4e5,
                    line_mass_kg_m=.28, rotary_inertia_kg_m=.000026)
    batch = free_bending_modes_batch(x, count=count, device=device, **material)
    assert batch.unique_systems == 1
    assert all(t.device == device and t.dtype == torch.float64 for t in (
        batch.frequencies_hz, batch.transverse_shapes, batch.rotation_shapes))
    f = batch.frequencies_hz[0].cpu().numpy()
    q = np.empty((2 * len(x), count))
    q[::2] = batch.transverse_shapes[0].cpu().numpy()
    q[1::2] = batch.rotation_shapes[0].cpu().numpy()
    assert np.all(q[0] >= 0)
    ref = free_bending_modes(x, count=count, **material)
    np.testing.assert_allclose(f, ref.frequencies_hz, rtol=2.e-8)

    length = np.diff(x)
    weights = (np.r_[length, 0.] + np.r_[0., length]) / 2
    mass = np.outer(weights, [material["line_mass_kg_m"], material["rotary_inertia_kg_m"]]).ravel()
    k = _beam_stiffness(x, material["bending_rigidity_nm2"], material["shear_rigidity_n"]).toarray()
    _, modes = eigh(k, np.diag(mass))
    # Compare full modes in the mass inner product. The sign is arbitrary
    # and pure rotational modes have vanishing transverse displacement.
    overlap = modes.T @ (mass[:, None] * q)
    np.testing.assert_allclose(overlap[:2], 0., atol=2.e-8)
    np.testing.assert_allclose(abs(overlap[2:]), np.eye(len(mass) - 2, count), atol=2.e-8)
    np.testing.assert_allclose(q.T @ (mass[:, None] * q), np.eye(count), atol=1.e-11)
    force = (mass[:, None] * q) * (2 * np.pi * f)**2
    relative = np.linalg.norm(k @ q - force, axis=0) / np.linalg.norm(force, axis=0)
    assert relative.max() < 2.e-7, relative


def check_inputs(device):
    x = np.array([0., .019, .038, .091, .102, .15])
    props = dict(bending_rigidity_nm2=5., shear_rigidity_n=2.e5,
                 line_mass_kg_m=.5, rotary_inertia_kg_m=1.e-4)
    for changes in (dict(stations_m=x[::-1]), dict(stations_m=x[:2]), dict(count=True),
                    dict(count=11), dict(line_mass_kg_m=0.), dict(rotary_inertia_kg_m=np.nan),
                    dict(shear_rigidity_n=[1, 2], bending_rigidity_nm2=[1, 2, 3]),
                    dict(device="cpu")):
        with np.testing.assert_raises(ValueError):
            free_bending_modes_batch(**(dict(stations_m=x, device=device, **props) | changes))
    varied = props | dict(line_mass_kg_m=[.5, 2., .5], rotary_inertia_kg_m=[1.e-4, 4.e-4, 1.e-4])
    batch = free_bending_modes_batch(x, device=device, **varied)
    assert batch.unique_systems == 2
    torch.testing.assert_close(batch.frequencies_hz[0], 2 * batch.frequencies_hz[1])
    torch.testing.assert_close(batch.transverse_shapes[0], 2 * batch.transverse_shapes[1])
    batch.transverse_shapes[0].zero_()
    assert batch.transverse_shapes[2].abs().max().item() > 0
    # Change bending and shear independently on nonuniform meshes.
    other = props | dict(bending_rigidity_nm2=8., shear_rigidity_n=3.e5)
    mixed = free_bending_modes_batch(np.stack((x, 1.2 * x)), device=device, **(
        props | dict(bending_rigidity_nm2=[5., 8.], shear_rigidity_n=[2.e5, 3.e5])))
    for i, (grid, row) in enumerate(((x, props), (1.2 * x, other))):
        ref = free_bending_modes(grid, **row)
        np.testing.assert_allclose(mixed.frequencies_hz[i].cpu(), ref.frequencies_hz, rtol=2.e-8)


def check_fixtures(device):
    models, results = [], []
    for target in (None, device):
        spec = mujoco.MjSpec.from_file(str(Path(bars.__file__).with_name("fixture.xml")))
        results.append(bars.make_bars(spec, device=target))
        models.append(spec.compile())
    for key in ("geom_size", "geom_pos", "body_mass"):
        np.testing.assert_allclose(getattr(models[0], key), getattr(models[1], key), rtol=2.e-8)
    for (_, cpu), (_, gpu) in zip(*results, strict=True):
        np.testing.assert_allclose(cpu.frequencies_hz, gpu.frequencies_hz, rtol=2.e-8)
        # Physical strike participation is invariant under mode sign.
        a, b = cpu.transverse_shapes, gpu.transverse_shapes
        np.testing.assert_allclose(a * a[-1], b * b[-1], atol=1.e-6, rtol=2.e-8)

    radius = .00725
    area = np.pi * radius**2
    moment = area * radius**2 / 4
    rho = .115 / (.762 * area)
    cue = free_bending_modes_batch(
        np.linspace(0., .762, 65), bending_rigidity_nm2=12.e9 * moment,
        shear_rigidity_n=5. / 6 * 12.e9 * area / 2.6, line_mass_kg_m=rho * area,
        rotary_inertia_kg_m=rho * moment, count=12, device=device)
    ref = shaft()
    np.testing.assert_allclose(cue.frequencies_hz[0].cpu(), ref.frequencies_hz, rtol=2.e-8)
    np.testing.assert_allclose(cue.transverse_shapes[0, 0].cpu().numpy()**2,
                               ref.transverse_shapes[0]**2, rtol=2.e-8)


def measure(size, repeated, repeats, device):
    lengths = np.linspace(.09, .15, size)
    if repeated:
        lengths.fill(.12)

    cpu_times = []
    for _ in range(repeats):
        start = perf_counter()
        unique, inverse = np.unique(lengths, return_inverse=True)
        reference = [bars.modes(length) for length in unique]
        frequencies = np.stack([r.frequencies_hz for r in reference])[inverse]
        shapes = np.stack([r.transverse_shapes for r in reference])[inverse]
        cpu_times.append((perf_counter() - start) * 1000)

    # Warm initialization is separate from the measurements. Include host
    # preparation, deduplication, upload and CUDA solve, exclude result readback.
    bars.modes(lengths, device=device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = bars.modes(lengths, device=device)
        torch.cuda.synchronize(device)
        times.append((perf_counter() - start) * 1000)
    peak = torch.cuda.max_memory_allocated(device)
    assert result.unique_systems == len(unique)
    f = result.frequencies_hz.cpu().numpy()
    q = result.transverse_shapes.cpu().numpy()
    np.testing.assert_allclose(f, frequencies, rtol=2.e-8)
    aligned = q * np.sign((shapes * q).sum(1, keepdims=True))
    shape_errors = np.linalg.norm(aligned - shapes, axis=1) / np.linalg.norm(shapes, axis=1)
    assert shape_errors.max() < 2.e-8
    return dict(bars=size, unique_systems=len(unique), cuda_setup_ms=times,
                median_cuda_setup_ms=float(np.median(times)), scipy_setup_ms=cpu_times,
                median_scipy_setup_ms=float(np.median(cpu_times)),
                peak_torch_bytes=peak, max_relative_frequency_error=float(abs(f / frequencies - 1).max()),
                max_relative_shape_error=float(shape_errors.max()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--sizes", type=int, nargs="+", default=[])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.repeats < 1 or any(n < 1 for n in args.sizes):
        p.error("sizes and repeats must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None:
        p.error("select a CUDA device such as cuda:0")
    check_inputs(device)
    check_mesh(np.array([0., .1, .2]), 4, device)
    check_mesh(np.linspace(-.3, .3, 25), 7, device)
    check_mesh(np.cumsum(np.geomspace(.002, .024, 17)), 12, device)
    check_fixtures(device)
    print("PASS free modes, mass orthogonality, rigid exclusion, signs, isolation, chime and cue setup")
    runs = [measure(n, repeat, args.repeats, device)
            for n in args.sizes for repeat in ([True, False] if n > 1 else [False])]
    report = dict(scope="free beam fixture setup only", gpu=torch.cuda.get_device_name(device),
                  torch=torch.__version__, cuda=torch.version.cuda, runs=runs)
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(data + "\n")
    print(data)


if __name__ == "__main__":
    main()
