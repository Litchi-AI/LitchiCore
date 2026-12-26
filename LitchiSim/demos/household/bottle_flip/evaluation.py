"""Validate the complete recorded throw independently of camera transforms."""

import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation


def audit(take):
    if not __debug__:
        raise RuntimeError("Run verification without Python optimization")
    data = take / "results.npz"
    cfg = json.loads((take / "measurements.json").read_text())
    with np.load(data) as a:
        q = a["trace"]
        j = a["arm"]
        ctrl = a["ctrl"]
        hz = cfg["hz"]
        w = a["contact_N"]
        others = a["other_N"]
        contacts = a["contacts_local"]
        pts = a["points"]
        volume = float(a["volume"])
        rate = int(a["rate"])
        wall = a["wall_wrench"]
    assert rate == 180 and hz % rate == 0
    assert len(w) == len(wall) == (len(q) - 1) * (hz // rate) + 1
    assert j.shape == ctrl.shape == (len(q), 29)
    assert w.shape[1] == 7 and q.shape[1] == 13 and pts.shape == (len(q), cfg["n_particles"], 3)
    assert all(np.isfinite(arr).all() for arr in [j, q, ctrl, w, pts, wall])
    assert not np.any(q[0, 7:]) and not cfg["other_hits"] and cfg["joint_violation"] < 1e-4
    assert cfg["motor_speed"] <= 1.0 and cfg["motor_effort"] <= 1.0
    assert cfg["momentum_error"] < 1.0e-4
    assert abs(volume - 160e-6) < 1.0e-10 and cfg["water"]["min_wall_clearance_mm"] >= 0
    # The first column is the desk, then palm, thumb, and the four fingers.
    time = np.arange(len(w)) / hz
    desk = w[:, 0] > 0.001
    hand = w[:, 1:].sum(1) > 0.001
    if cfg["action"].get("no_grasp") or cfg["action"].get("idle"):
        assert not hand.any() and not others.any()
        assert np.max(q[:, 2]) < 0.001 and np.max(np.linalg.norm(q[:, :2], axis=1)) < 0.002
        report = {
            "mode": "idle" if cfg["action"].get("idle") else "no_grasp",
            "peak_foot_height_m": float(q[:, 2].max()),
            "peak_hand_force_N": float(w[:, 1:].sum(1).max()),
            "peak_xy_displacement_m": float(np.max(np.linalg.norm(q[:, :2], axis=1))),
        }
        (take / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return report
    assert hand.any() and desk[time < 1.45].any() and desk[time > 1.65].any()
    last = np.where(hand)[0][-1]
    support = np.where(desk & (time < 1.45))[0][-1]
    impact = np.where(desk & (time > 1.65))[0][0]
    assert not others.any() and not w[:, [1, 4, 5, 6]].any()
    pinch = (w[:, 2] > 0.05) & (w[:, 3] > 0.05)
    loc = contacts[w[:, 2:4] > 0.05]
    assert loc[:, 2].min() > 0.1859 and loc[:, 2].max() < 0.2061
    cfg_a = cfg["action"]
    reversal = 1.11 + cfg_a["wind"]
    open_cmd = reversal + cfg_a["release"]
    c = int(np.ceil(open_cmd * hz))
    assert support < c < last and pinch[c] and 0.005 < time[last] - open_cmd < 0.05
    assert cfg["max_non_tip_or_non_cap_N"] == 0 and hand[time >= open_cmd + 0.05].sum() == 0
    assert support < last < impact
    assert hand[support : last + 1].all()
    assert not desk[support + 1 : impact].any() and not hand[last + 1 :].any()
    assert (pinch[support + 1 : last].sum() / hz) > 0.95 * (last - support) / hz
    assert time[impact] - time[last] > 0.35
    assert np.max(q[np.arange(len(q)) / rate < 0.65, 2]) < 0.001
    # The force rows are integrated at the rigid rate. Render states are 180 Hz.
    frames = np.arange(len(q)) / rate
    k = np.searchsorted(frames, time[last], side="right")
    z = Rotation.from_quat(q[:, 3:7])
    axis = z.as_matrix()[:, :, 2]
    tilt = np.degrees(np.arccos(np.clip(axis[:, 2], -1.0, 1.0)))
    air = (frames > time[last] + 1 / rate) & (frames < time[impact] - 1 / rate)
    # Track the center of the cap and count its direction changes after lift.
    cap = q[:, :3] + 0.196 * axis
    begin = round(1.11 * rate)
    back = begin + np.argmin(cap[begin:k, 0])
    rear = cap[begin, 0] - cap[back, 0]
    forward = cap[k, 0] - cap[back, 0]
    assert abs(frames[back] - reversal) < 0.055 and rear > 0.08 and forward > 0.13
    assert np.max(np.diff(cap[begin : back + 1, 0])) < 0.0004
    assert np.max(cap[back : k + 1, 0]) - cap[k, 0] < 0.045
    assert q[begin, 2] > 0.075
    # From the side, forward is +X. Measure the foot relative to the cap,
    # separately at the command and the last measured grasp contact.
    lead = q[:, 0] - cap[:, 0]
    clock = np.array([open_cmd, time[last]])
    edge = np.interp(clock, frames, lead)
    foot_speed = np.interp(clock, frames, q[:, 7])
    world_spin = z.apply(q[:, 10:13])
    spin = np.interp(clock, frames, world_spin[:, 1])
    assert min(edge) > 0.045 and min(foot_speed) > 0.45 and max(spin) < -3.0
    behind = begin + int(np.argmin(lead[begin:k]))
    assert lead[behind] < -0.075 and behind < k
    crossed = behind + np.flatnonzero(lead[behind:k] > 0)[0]
    assert frames[crossed] < open_cmd and np.min(np.diff(lead[crossed : k + 1])) > -0.002
    # Signed turn around the transverse axis in the robot's forward plane.
    idx = np.searchsorted(frames, time[impact], side="left")
    projected = np.unwrap(np.arctan2(axis[:, 0], axis[:, 2]))
    turns = (projected[-1] - projected[0]) / (np.pi * 2)
    assert abs(turns + 1) < 0.02 and max(tilt[air]) > 165.0
    # Combined center of mass in world coordinates, including internal slosh.
    m_water = 998.0 * volume
    com = (pts.mean(1, dtype="d") * m_water + [0.0, 0.0, 0.081 * 0.096]) / (m_water + 0.096)
    xyz = q[:, :3] + z.apply(com)
    assert np.max(np.diff(projected[k:idx])) < 0.0 and float(np.max(world_spin[air, 1])) < 0.0
    t = frames[air, None] - time[last]
    y = xyz[air] + 0.5 * t * t * [0.0, 0.0, 9.81]
    A = np.column_stack((np.ones(len(t)), t))
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    err = np.linalg.norm(y - A @ beta, axis=1)
    assert 1000.0 * max(err) < 0.5 and beta[1, 2] > 0.4
    assert max(tilt[-36:]) < 2.0 and cfg["last_speed"] < 0.02 and cfg["last_spin"] < 0.1
    # X is the mounted Panda's local forward direction. Compare flight, first
    # touchdown, and final rest separately. Desk slide must not count as flight.
    assert q[k, 2] > 0.20
    assert beta[1, 0] > 0.48 and abs(beta[1, 1]) < 0.42 * beta[1, 0]
    assert np.min(np.diff(xyz[air, 0])) > 0.0
    assert q[idx, 0] > 0.40 and abs(q[idx, 1]) < 0.4 * q[idx, 0]
    assert np.all(np.diff(xyz[k:idx, 0]) > 0.0)
    assert q[-1, 0] > 0.40 and abs(q[-1, 1]) < 0.4 * q[-1, 0]
    assert time[impact] - time[last] > 0.38
    with data.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    out = {
        "selected": take.name,
        "source_sha256": digest,
        "frames": len(q),
        "rate_hz": rate,
        "rigid_hz": hz,
        "water_particles": pts.shape[1],
        "forward_axis_xyz": [1, 0, 0],
        "com_forward_motion_in_air_m": float(beta[1, 0] * (impact - last - 1) / hz),
        "horizontal_heading_deg": float(np.degrees(np.arctan2(beta[1, 1], beta[1, 0]))),
        "first_touchdown_foot_xy_m": q[idx, :2].tolist(),
        "rest_foot_xy_m": q[-1, :2].tolist(),
        "max_foot_trail_m": float(-lead[behind]),
        "foot_crosses_cap_s": float(frames[crossed]),
        "foot_lead_at_command_and_release_m": edge.tolist(),
        "foot_forward_speed_at_command_and_release_m_s": foot_speed.tolist(),
        "spin_y_at_command_and_release_rad_s": spin.tolist(),
        "tilt_at_command_and_release_deg": np.degrees(np.interp(clock, frames, projected)).tolist(),
        "fastest_and_slowest_air_spin_y_rad_s": [
            float(np.min(world_spin[air, 1])),
            float(np.max(world_spin[air, 1])),
        ],
        "actuator_count": j.shape[1],
        "initial_payload_velocity": q[0, 7:].tolist(),
        "contact_height_range_mm": (1000 * np.array([loc[:, 2].min(), loc[:, 2].max()])).tolist(),
        "fingertip_contacts_only": True,
        "max_force_elsewhere_N": float(others.max()),
        "cap_reverse_time_s": float(frames[back]),
        "backswing_m": rear,
        "forward_before_release_m": forward,
        "back_tilt_deg": float(np.degrees(min(projected[begin:back]))),
        "release_command_s": open_cmd,
        "delay_to_separation_ms": 1000 * (time[last] - open_cmd),
        "normal_forces_at_open_command_N": w[c, 2:4].tolist(),
        "first_touch_s": float(time[hand][0]),
        "liftoff_s": float(time[support]),
        "release_s": float(time[last]),
        "desk_impact_s": float(time[impact]),
        "held_without_desk_s": (last - support - 1) / hz,
        "opposing_finger_contact_in_air_s": pinch[support + 1 : last].sum() / hz,
        "free_flight_s": (impact - last - 1) / hz,
        "release_foot_height_m": float(q[k, 2]),
        "combined_com_launch_m_s": beta[1].tolist(),
        "com_freeflight_error_mm": 1000.0 * max(err),
        "peak_tilt_deg": float(max(tilt[air])),
        "turns_projected": float(turns),
        "max_tilt_last_200ms_deg": float(max(tilt[-36:])),
        "last_speed_m_s": cfg["last_speed"],
        "last_angular_speed_rad_s": cfg["last_spin"],
        "final_translation_xy_m": float(np.linalg.norm(q[-1, :2] - q[0, :2])),
        "motor_speed_fraction": cfg["motor_speed"],
        "motor_torque_fraction": cfg["motor_effort"],
        "min_water_clearance_mm": cfg["water"]["min_wall_clearance_mm"],
        "fluid_balance_error_Ns": cfg["momentum_error"],
    }
    print(json.dumps(out, indent=2))
    (take / "audit.json").write_text(json.dumps(out, indent=2) + "\n")
    return out
