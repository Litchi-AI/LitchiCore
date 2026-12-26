"""Check the CUDA pour evaluator and optionally replay a measured, moving particle trace."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
from unittest.mock import patch

import h5py
import numpy as np
import warp as wp
import yaml

from demos.laboratory.thermal_partial_pour.accounting_device import DevicePourAccounting
from demos.laboratory.thermal_partial_pour.config import resolve_camera_response
from demos.laboratory.thermal_partial_pour.task import Acceptance, CupGeometry, PourAccounting
from demos.laboratory.thermal_partial_pour.wall_observation import CupWallObservation
from litchisim.engine.backend.custom.device import cuda_device


def controls(device):
    geometry = CupGeometry(.14, .04, .03, .01)
    acceptance = Acceptance()
    # Transfer one particle. The second world only meets the mean-temperature criterion.
    x = np.array([[.02, 0., .02], [.2, 0., .04], [.212, .01, .03]], dtype=np.float32)
    poses = np.array([[0., 0., 0., 0., 0., 0., 1.], [.2, 0., 0., 0., 0., 0., 1.]], dtype=np.float32)
    positions = wp.array(np.tile(x, (2, 1)), dtype=wp.vec3, device=device)
    body = wp.array(np.tile(poses, (2, 1)), dtype=wp.transform, device=device)
    values = np.array([[60., 34., 36.], [60., 30., 40.]], dtype=np.float32)
    temp = wp.array(values.ravel(), device=device)
    for criterion in ("mean_and_uniform", "mean_only"):
        reference = PourAccounting(geometry, replace(acceptance, temperature_criterion=criterion),
                                   source_count=2, masses_kg=np.full(3, .01))
        observer = DevicePourAccounting(reference, device=device, bodies=2, source=0, destination=1,
                                        fixed_pose=poses[1], worlds=2)
        with patch.object(wp.array, "numpy", side_effect=AssertionError("step readback")):
            observer.advance(0., body, positions, temp)
            observer.advance(.52, body, positions, temp)
        first, second = observer.snapshots()
        assert first["task_success"] and second["task_success"] == (criterion == "mean_only")
        assert first["holding_time_s"] == .52 and first["destination_std_temperature_c"] == 1.
        assert not second["diagnostic_checks"]["local_temperature"]
        assert observer.snapshots() == [first, second]
        bad = values.copy()
        bad[0, 1] = 12.
        temp.assign(bad.ravel())
        observer.advance(.6, body, positions, temp)
        temp.assign(values.ravel())
        observer.advance(.7, body, positions, temp)
        assert observer.snapshots()[0]["holding_time_s"] == 0.
        try:
            observer.advance(.5, body, positions, temp)
        except ValueError:
            pass
        else:
            raise AssertionError("decreasing time accepted")
        bad = np.tile(poses, (2, 1))
        bad[-1] = bad[-2]
        observer.advance(.8, wp.array(bad, dtype=wp.transform, device=device), positions, temp)
        observer.advance(.9, body, positions, temp)
        np.testing.assert_array_equal(observer.errors.numpy(), [0, 3])
        try:
            observer.snapshots()
        except ValueError:
            pass
        else:
            raise AssertionError("ambiguous interiors did not latch")
    print("CUDA accounting passed both protocols, hold reset, overlapping world and invalid cup controls")


@wp.kernel
def _stage(
    frames: wp.array2d[wp.vec3], field: wp.array2d[float], source: wp.array[wp.transform],
    index: int, pos: wp.array[wp.vec3], temp: wp.array[float], body: wp.array[wp.transform],
):
    e, j = wp.tid()
    i = e * frames.shape[1] + j
    pos[i] = frames[index, j]
    temp[i] = field[index, j] + float(e % 65) / 64.0
    if j == 0:
        body[e] = source[index]


def replay(capture, n, device):
    """Time observations on a fixed physical trajectory with independent temperature offsets."""
    with h5py.File(capture / "state.h5") as h:
        frames = [h["frames"][str(i)] for i in range(len(h["frames"]))]
        points = np.stack([f["positions"][:] for f in frames])
        temperatures = np.stack([f["temperature_c"][:] for f in frames])
        pose = np.stack([f["source_pose"][:] for f in frames])
        fixed = frames[0]["destination_pose"][:]
        assert all(np.array_equal(f["destination_pose"][:], fixed) for f in frames)
        masses, count = h["masses"][:], int(h.attrs["source_count"])
        ambient = float(h.attrs["ambient"])
        times = [float(f.attrs["time_s"]) for f in frames]
        last_wall = frames[-1]["wall"][:]
    if n < 1 or len(times) != 181:
        raise ValueError("expected a positive world count and the full 181-sample dual cup trace")
    cfg = yaml.safe_load((capture / "config.yaml").read_text())
    geometry = CupGeometry(**{k: cfg["cups"]["collision"][k] for k in CupGeometry.__dataclass_fields__})
    accounting = PourAccounting(geometry, Acceptance(**cfg["task"]["acceptance"]),
                                source_count=count, masses_kg=masses, spill_height_m=cfg["task"]["spill_height_m"])
    settings = dict(resolve_camera_response(cfg["sensors"]["thermal_camera"])["cup_wall_response"])
    settings["ambient_c"] = ambient
    wall = CupWallObservation(settings, geometry, np.zeros((1, 1), dtype=np.float32), device)
    evaluator = DevicePourAccounting(accounting, device=device, bodies=1, source=0, destination=-1,
                                      fixed_pose=fixed, wall=wall, worlds=n)
    width = len(masses)
    with wp.ScopedDevice(device):
        inputs = [wp.array(points, dtype=wp.vec3), wp.array(temperatures), wp.array(pose, dtype=wp.transform)]
        args = [wp.empty(n * width, dtype=wp.vec3), wp.empty(n * width, dtype=float), wp.empty(n, dtype=wp.transform)]

        def advance(i):
            wp.launch(_stage, (n, width), inputs=[*inputs, i], outputs=args, device=device)
            evaluator.advance(times[i], args[2], args[0], args[1])

        with patch.object(wp.array, "numpy", side_effect=AssertionError("host copy in step")):
            for i in range(51):
                advance(i)
            windows = []
            for j in range(5):
                wp.synchronize_device(device)
                t0 = time.perf_counter()
                for i in range(51 + 26 * j, 77 + 26 * j):
                    advance(i)
                wp.synchronize_device(device)
                windows.append(time.perf_counter() - t0)
        peak = wp.get_mempool_used_mem_high(device)
    records = evaluator.snapshots()
    reference = accounting.evaluate(times[-1], points[-1], temperatures[-1], pose[-1], fixed)
    offsets = np.arange(n) % 65 / 64.
    actual = np.array([r["destination_mean_temperature_c"] for r in records])
    error = float(np.max(np.abs(actual - offsets - reference["destination_mean_temperature_c"])))
    wall_error = float(np.max(np.abs(evaluator.camera.numpy()[:2] - last_wall)))
    for k, v in reference["mass_kg"].items():
        np.testing.assert_allclose([r["mass_kg"][k] for r in records], v, rtol=0., atol=1.e-10)
    if not (error < 1.e-5 and wall_error < 2.e-4):
        raise AssertionError((error, wall_error))
    return dict(status="passed", scope="moving trace replication, mass, temperature, hold and wall only",
                worlds=n, particles_per_world=width, frames=len(times), windows_s=windows,
                warmup=50, steps=26, rate=float(26 * n / np.median(windows)),
                max_mean_error_c=error, world_zero_wall_error_c=wall_error, peak_warp_pool_bytes=peak)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--capture", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--num-envs", type=int, default=4096)
    args = cli.parse_args()
    device = cuda_device(args.device)
    controls(device)
    if args.capture:
        result = replay(args.capture, args.num_envs, device)
        print(result)
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
