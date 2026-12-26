"""Validate continuous dual-hand load transfer from all CUDA ticks and the native trajectory."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.robot import sharpa_wave as wave

from .model import DOCK, P1, F, H, S


def runs(test, limit=0):
    i = np.flatnonzero(test)
    a = np.split(i, np.where(np.diff(i) > 1)[0] + 1)
    return [[int(v[0]), int(v[-1])] for v in a if len(v) > limit]


def evaluate(name):
    D = Path(name)
    name = D.name
    meta = json.loads((D / "episode.json").read_text())
    z = np.load(D / "ticks.npz")
    m = mj.MjModel.from_binary_path(str(D / "model.mjb"))
    assert m.nq == 76 and m.nv == 74 and m.nu == 59 and m.neq == 1 and m.nmocap == 0
    assert m.jnt_type[58] == m.jnt_type[61] == mj.mjtJoint.mjJNT_FREE and set(
        m.actuator_trnid[:, 0]
    ) == set(range(58)) | {63}
    assert set([int(m.eq_obj1id[0]), int(m.eq_obj2id[0])]) == {59, 60}
    q, l, r, v, u = [z[k].astype(float) for k in ("q", "load", "reaction", "v", "ctrl")]
    hz = meta["hz"]
    dt = 1.0 / hz
    weight = meta["mass"] * 9.81
    assert abs(m.opt.timestep - dt) < 1e-9 and len(q) == round(hz * 18.4) + 1
    rot = Rotation.from_quat(q[:, [62, 63, 64, 61]]).as_matrix()
    tilt = np.degrees(np.arctan2(-rot[:, 2, 1], rot[:, 2, 2]))
    pos = q[:, 58:61]
    bottom = (
        pos[:, 2] - abs(rot[:, 2, :]) @ [S, H, F + 0.000175] - 0.000175 * rot[:, 2, 2]
    )
    com = pos + rot @ m.body("work").ipos
    vc = v[:, 58:61] + np.einsum(
        "ijk,ik->ij", rot, np.cross(v[:, 61:64], m.body("work").ipos)
    )
    # Compute COM velocity including the moving passive screw and workpiece masses.
    TV = m.body("work").id
    tv_mass = m.body_subtreemass[TV]
    weight = 9.81 * tv_mass
    screw_loc = m.body("screw").pos + np.outer(q[:, 65], [0.0, 0.0, 1.0])
    vc_screw = v[:, 58:61] + np.einsum(
        "ijk,ik->ij",
        rot,
        np.cross(v[:, 61:64], screw_loc) + np.outer(v[:, 64], [0.0, 0.0, 1.0]),
    )
    vc = (vc * m.body_mass[TV] + vc_screw * m.body("screw").mass[0]) / tv_mass
    com = (pos + rot @ m.body("work").ipos) * m.body_mass[TV] / tv_mass + (
        pos + np.einsum("ijk,ik->ij", rot, screw_loc)
    ) * m.body("screw").mass[0] / tv_mass
    net = l[:, 12:16].sum(1) + l[:, 33]
    support = l[:, 10:12].sum(1) > 0.0
    pair = l[:, :10].reshape(-1, 2, 5).sum(2)
    both = (pair > 0.2).all(1)
    air = runs(~support, round(0.02 * hz))
    release = runs((l[:, 11] > 1.0) & (pair.sum(1) < 0.05), int(0.1 * hz))
    hold = runs(both, int(0.1 * hz))
    arms = np.r_[0:7, 29:36]
    np.r_[7:29, 36:58]
    spans = []
    for i, j in air:
        x = slice(i, j + 1)
        spans.append(
            dict(
                ticks=[i, j],
                duration_s=(j + 1 - i) * dt,
                frames_25fps=[int(np.ceil(i * 25 / hz)), int(np.floor(j * 25 / hz))],
                two_hand_fraction=both[x].mean(),
                left_right_mean_Fz_N=l[x, 12:14].mean(0).tolist(),
                min_normal_per_hand_N=pair[x].min(0).tolist(),
                peak_bottom_clearance_mm=1000.0 * bottom[x].max(),
                peak_center_height_mm=1000.0 * pos[x, 2].max(),
                support_N_max=l[x, 10:12].sum(1).max(),
            )
        )
    speeds = np.tile([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61] + [8.0] * 22, 2)
    limits = ET.parse(wave.PANDA_URDF).findall("joint")
    speeds[arms] = np.tile(
        [
            float(j.find("limit").get("velocity"))
            for j in limits
            if j.get("type") == "revolute"
        ],
        2,
    )
    speed = abs(v[:, :58]) / speeds
    torque = abs(u) / m.actuator_ctrlrange[:, 1]
    torque_arm = torque[:, :58]
    right = l[:, 21:26].sum(1)
    tool_free = (l[:, 28] == 0.0) & (right > 0.25)
    tool_off = runs(tool_free, int(0.12 * hz))
    drive = (q[:, 74] > 0.0004) & (u[:, 58] < -0.0001) & (l[:, 32] > 0.1)
    feed = -q[:, 65] * 1000.0
    angle = -q[:, 66]
    turns = angle / (np.pi * 2.0)
    tool_rotation = Rotation.from_quat(q[:, [71, 72, 73, 70]]).as_matrix()
    tip = q[:, 67:70] + tool_rotation[:, :, 2] * q[:, 74, None]
    screw = pos + np.einsum("ijk,ik->ij", rot, screw_loc)
    delta = np.einsum("ijk,ij->ik", rot, tip - screw)
    offset = 1000.0 * np.linalg.norm(delta[:, :2], axis=1)
    thread_error_mm = float(abs(feed - 1.5 * turns).max())
    stroke = q[:, 74] * 1000.0

    def active_range(mask):
        ids = np.flatnonzero(mask)
        return [int(ids[0]), int(ids[-1])] if len(ids) else []

    # Include the in-between ticks even if the blade briefly unloads the slot.
    # A powered-off spindle must still permit an independent test of the brace.
    contact = active_range((l[:, 31] > 0.1) | (l[:, 32] > 0.1))
    brace = slice(contact[0], contact[1] + 1) if contact else slice(0, 0)
    span_feed = active_range(
        (feed > 0.03) & (feed < 2.99) & (np.arange(len(feed)) < 10 * hz)
    )
    on_rack_after = (l[int(12.4 * hz) :, 28] > 0.1) & (right[int(12.4 * hz) :] < 0.1)
    tool_metrics = dict(
        taken_off_rack_ticks=tool_off,
        gripped_ticks=active_range(right > 0.25),
        seated_ticks=active_range(l[:, 31] > 0.1),
        driven_ticks=active_range(drive),
        driven_samples=int(drive.sum()),
        brace_window_ticks=contact,
        left_brace_min_N=float(pair[brace, 0].min()) if contact else None,
        brace_pad_min_N=float(l[brace, 11].min()) if contact else None,
        feed_window_ticks=span_feed,
        advance_mm=feed[-1],
        turns=turns[-1],
        angle_deg=np.degrees(angle[-1]),
        thread_error_m=thread_error_mm * 0.001,
        driven_lateral_offset_max_mm=float(offset[drive].max())
        if drive.any()
        else None,
        peak_slot_N=float(l[:, 32].max()),
        max_torque_Nm=float(np.max(abs(u[:, 58]))),
        tool_to_rack_final_error_mm=1000.0 * np.linalg.norm(q[-1, 67:70] - DOCK),
        final_sustained_docked=bool(on_rack_after.all()),
        tool_vertical_force_balance_error_N=float(
            np.max(abs(r[:, 68] - l[:, 26] - l[:, 29] + l[:, 33]))
        ),
    )
    legal = bool(
        np.max(speed) < 1.0 and np.max(torque) < 1.00001 and l[:, 18:20].max() == 0.0
    )
    checks = dict(
        legal=legal,
        driver_lift_and_return=bool(
            tool_off
            and max(b - a for a, b in tool_off) > 4 * hz
            and on_rack_after.all()
        ),
        left_brace_on_pad=bool(
            contact and (pair[brace, 0] > 0.2).all() and (l[brace, 11] > 1.0).all()
        ),
        passive_screw_advances=bool(
            abs(feed[-1] - 3) < 0.05
            and abs(turns[-1] - 2) < 0.02
            and drive.sum() > 100
            and thread_error_mm < 0.005
        ),
        twice_airborne=len(air) == 2
        and all(x["duration_s"] > 2 and x["two_hand_fraction"] == 1 for x in spans),
        above_90mm_lift=bool(pos[:, 2].max() - H > 0.090),
        lay_down_and_release=bool(
            len(release)
            and max(b - a for a, b in release) > hz
            and abs(tilt[round(4.8 * hz)]) < 0.5
            and abs(pos[round(4.8 * hz), 1] - P1[1]) < 0.003
        ),
        upright_and_unsupported_by_hands=bool(
            np.max(abs(tilt[-int(0.5 * hz) :] - 90.0)) < 0.2
            and pair[-int(0.5 * hz) :].max() < 1e-4
            and np.max(abs(l[-int(0.5 * hz) :, 10] - weight)) < 0.12
        ),
    )
    result = dict(
        name=name,
        hz=hz,
        dt=dt,
        ticks=len(l),
        source_sha256=hashlib.sha256((D / "ticks.npz").read_bytes()).hexdigest(),
        free_body="work",
        mass_kg=tv_mass,
        actuators=59,
        free_object_actuation_count=0,
        equality_count=1,
        only_equality="passive screw thread",
        tool=tool_metrics,
        checks=checks,
        passed=all(checks.values()),
        two_hand_normal_above_point2N_ticks=hold,
        fully_released_on_mat_ticks=release,
        airborne=spans,
        peak_center_z_mm=pos[:, 2].max() * 1000.0,
        peak_com_z_mm=com[:, 2].max() * 1000.0,
        horizontal_translation_to_pad_mm=float(
            (pos[0, 1] - pos[round(4.8 * hz), 1]) * 1000.0
        ),
        final_angle_deg=tilt[-1],
        final_pos_mm=(pos[-1] * 1000).tolist(),
        peak_finger_normal_N=l[:, :10].max(),
        max_pad_depth_mm=l[:, 16].max() * 1000.0,
        max_support_depth_mm=l[:, 17].max() * 1000.0,
        peak_unexpected_N=l[:, 18].max(),
        max_unexpected_depth_mm=l[:, 19].max() * 1000.0,
        speed_peak_fraction=float(speed.max()),
        arm_hand_effort_peak_fraction=float(torque_arm.max()),
        effort_peak_fraction=float(torque.max()),
        vertical_constraint_balance_error_N=np.max(abs(net - r[:, 60])),
        vertical_momentum_balance_error_N=np.max(
            abs(np.diff(vc[:, 2]) * tv_mass / dt - net[1:] + weight)
        ),
    )
    (D / "verification.json").write_text(json.dumps(result, indent=1))
    zf = np.load(D / "states.npz")
    assert np.array_equal(zf["q"], z["q"][zf["tick"]]) and np.array_equal(
        zf["load"], z["load"][zf["tick"]]
    )
    records = []
    for frame, i in enumerate(zf["tick"]):
        f = l[i]
        records.append(
            dict(
                frame=frame,
                seconds=frame / 25,
                tick=int(i),
                tilt_deg=float(tilt[i]),
                center_mm=(pos[i] * 1000.0).tolist(),
                z_mm=pos[i, 2] * 1000.0,
                com_mm=(com[i] * 1000.0).tolist(),
                clear_mm=bottom[i] * 1000.0,
                travel_mm=(pos[0, 1] - pos[i, 1]) * 1000.0,
                left_N=pair[i, 0],
                right_N=pair[i, 1],
                left_Fz_N=f[12],
                right_Fz_N=f[13],
                desk_N=f[10],
                mat_N=f[11],
                desk_Fz_N=f[14],
                mat_Fz_N=f[15],
                advance_mm=feed[i],
                turns=turns[i],
                deg=float(np.degrees(angle[i])),
                slot_N=f[32],
                bed_N=f[31],
                driven=bool(drive[i]),
                stroke_mm=stroke[i],
                motor_Nm=u[i, 58],
                tip_offset_mm=offset[i],
                tool_grip_N=right[i],
                tool_digits_N=f[21:26].tolist(),
                rack_N=f[28],
                tool_Fz_N=f[26],
                rack_Fz_N=f[29],
                on_screw_Fz_N=f[33],
                tool_tip_mm=(tip[i] * 1000.0).tolist(),
                tool_off_rack=bool(tool_free[i]),
                left_digits_N=f[:5].tolist(),
                right_digits_N=f[5:10].tolist(),
                airborne=bool(both[i] and not support[i]),
                two_hands=bool(both[i]),
            )
        )
    (D / "measure.json").write_text(
        json.dumps(dict(fps=25, native=records, events=result), indent=1)
    )
    print(name, checks, spans, release)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    summary = evaluate(parser.parse_args().record)
    print("Passed", summary["passed"])
    raise SystemExit(0 if summary["passed"] else 1)
