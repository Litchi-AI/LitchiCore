"""Capture both liquid-transfer tasks using the native scene builder and task checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import warp as wp
import yaml

from demos.laboratory.thermal_partial_pour.task import CupGeometry, rotation_xyzw

from .ovrtx_contract import validate_glass_exterior


def capture(path: Path, output: Path, device="cuda:0"):
    cfg = yaml.safe_load(path.read_text())
    validate_glass_exterior(cfg)
    thermal = cfg.get("sensors", {}).get("thermal", {}).get("enabled", False)
    if thermal:
        from demos.laboratory.thermal_partial_pour.scene import build
    else:
        from .scene import build
    if thermal and cfg["sim"].get("num_envs", 1) != 1:
        raise ValueError("film capture requires exactly one environment")
    cradle = cfg["motion"]["cradle"]
    cups = cfg["cups"]
    geometry = CupGeometry(
        **{
            field: cups["collision"][field]
            for field in CupGeometry.__dataclass_fields__
        }
    )
    output.mkdir(exist_ok=False, parents=True)
    (output / "config.yaml").write_bytes(path.read_bytes())
    records = []
    dt = cfg["sim"]["dt"]
    steps = round(cfg["sim"]["duration"] / dt)
    if steps % 2:
        raise ValueError("capture every other frame requires an even number of steps")
    with wp.ScopedDevice(device):
        setup = build(cfg)
        runtime = setup.runtime_backend
        native = runtime.readout if thermal else runtime
        try:
            mass = native.model.particle_mass.numpy().astype(float)
            if not np.all(mass == mass[0]) or mass[0] <= 0:
                raise ValueError(
                    "surface reconstruction requires equal positive masses"
                )
            with h5py.File(output / "states.h5", "w") as h5:
                h5["particle_mass_kg"] = mass
                carry = native.hand_motion
                h5.attrs["fps"] = 1 / (2 * dt)
                for i in range(steps + 1):
                    if i:
                        setup.step((i - 1) * dt, {})
                    state = native.state()
                    poses = state.body_q.numpy()
                    source = poses[native.source_cup_body]
                    target = (
                        poses[native.destination_cup_body]
                        if cups["dest"].get("external_pose")
                        else np.r_[cups["dest"]["pos_zup"], 0, 0, 0, 1]
                    )
                    points = state.particle_q.numpy()
                    values = {
                        "xyz": points,
                        "velocity": state.particle_qd.numpy(),
                        "source": source,
                        "target": target,
                    }
                    if native.stirrer_body >= 0:
                        values["stirrer"] = poses[native.stirrer_body]
                    if thermal:
                        values["temperature"] = (
                            native.thermal_sensor.temperature.numpy()
                        )
                    if not all(np.isfinite(v).all() for v in values.values()):
                        raise RuntimeError(f"nonfinite solver state at {i * dt}")
                    if not i % 2:
                        frame = h5.create_group(str(i // 2))
                        for key, value in values.items():
                            frame[key] = value
                    local = rotation_xyzw(source[3:])
                    if carry is not None:
                        position, orientation = carry.pose_at(i * dt)
                        error = float(np.linalg.norm(source[:3] - position))
                        if (
                            error > 1.0e-6
                            or abs(abs(float(np.dot(orientation, source[3:]))) - 1.0)
                            > 1.0e-6
                        ):
                            raise RuntimeError(
                                "MPM did not receive the measured free cup transform"
                            )
                    else:
                        axle = source[:3] + local[:, 2] * cradle["grip_height"]
                        error = float(
                            np.linalg.norm(
                                axle
                                - np.array(
                                    [
                                        *cfg["motion"]["offset_zup"][:2],
                                        cradle["shaft_height"],
                                    ]
                                )
                            )
                        )
                        if error > 1.0e-6:
                            raise RuntimeError("glass departed from the cradle")
                    row = {"t": i * dt, "pivot_error_m": error}
                    if thermal:
                        row.update(runtime.device_accounting.snapshots()[0])
                        row["heat_content_kg_c"] = float(mass @ values["temperature"])
                    else:
                        src = geometry.contains((points - source[:3]) @ local)
                        right = geometry.contains(points - target[:3])
                        left = geometry.contains(points - cups["second"])
                        if np.any((right & left) | (src & left) | (src & right)):
                            raise RuntimeError("overlapping glass volumes")
                        row.update(
                            source_g=1000.0 * mass[src].sum(),
                            right_g=1000.0 * mass[right].sum(),
                            left_g=1000.0 * mass[left].sum(),
                            outside_g=1000.0 * mass[~(left | right | src)].sum(),
                        )
                    records.append(row)
                    if i % 30 == 0:
                        print(
                            i,
                            row.get(
                                "destination_mean_temperature_c", row.get("right_g")
                            ),
                            row.get("destination_max_local_error_c", row.get("left_g")),
                            row.get("mass_kg", row.get("outside_g")),
                            flush=True,
                        )
                setup.verify()
                # Online hands finish recording only after the final physics step.
                if carry is not None:
                    h5["contact"] = carry.trace
                    h5.attrs["nq"] = carry.nq
                    h5.attrs["contact_rate_hz"] = carry.rate
                if thermal:
                    records[-1].update(runtime.snapshot())
        finally:
            setup.close()
    info = {
        "frames": steps // 2 + 1,
        "fps": 1 / (2 * dt),
        "particle_count": len(mass),
        "mass_kg": float(mass.sum()),
        "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "initial": records[0],
        "final": records[-1],
        "max_pivot_error_m": max(r["pivot_error_m"] for r in records),
        "native_verification": True,
    }
    if carry is not None:
        info["grasp"] = carry.report
    if thermal:
        initial = records[0]["heat_content_kg_c"]
        info.update(
            max_relative_heat_error=max(
                abs(r["heat_content_kg_c"] / initial - 1.0) for r in records
            )
        )
    for filename, payload in [("metrics.json", records), ("summary.json", info)]:
        (output / filename).write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    capture(args.config, args.output, args.device)
