"""One recorded rollout with bidirectional water and rigid-body coupling."""

import json
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

from litchisim.engine.backend import host_mjcf as physics

from .control import Servo, create
from .water import FILL, Water, check


def simulate(out, *, hz, end, spacing, substeps, mu, base, grip, action):
    tic = time.perf_counter()
    m, speeds = create(hz=hz, base=base, grip=grip)
    d = mj.MjData(m)
    ctrl = Servo(m, speeds, action)
    d.qpos[:29] = ctrl.goal[0]
    physics.evaluate(m, d)
    b_id = m.body("bottle").id
    assert not np.any(d.qvel) and not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
    assert m.nmocap == m.neq == 0 and m.nu == 29 and hz % 180 == 0
    water = Water(d.qpos[-7:-4], 1.0 / hz, spacing=spacing, mu=mu, substeps=substeps)
    peak = np.zeros(29)
    effort = peak.copy()
    stride = hz // 180
    steps = round(end * 180) * stride + 1
    rig = []
    pos = []
    liquid = []
    motor = []
    load = np.zeros((steps, 6))
    support = np.zeros((steps, 7))
    # Contact positions on the cylinder are measured in the bottle frame.
    tips = np.zeros((steps, 2, 3))
    offcap = np.zeros(steps)
    gid = m.geom("cap").id
    arm_links = {m.body(f"a0_panda_link{i}").id for i in range(9)}
    permitted = ("left_thumb_DP_pad", "left_index_DP_pad")
    limits = np.zeros(29)
    robot_hits = set()
    mat = np.empty((3, 3))
    f = np.zeros(6)
    for i in range(steps):
        ctrl.apply(m, d, i)
        b = d.qpos[-7:]
        v = d.qvel[-6:]
        mj.mju_quat2Mat(mat.reshape(-1), b[3:])
        if i % stride == 0:
            liquid.append((water.x.numpy() - b[:3]) @ mat)
            rig.append(d.qpos[:29].copy())
            motor.append(d.ctrl.copy())
            pos.append(np.r_[b[:3], b[4:], b[3], v])
        load[i] = water.step(b, v, mat)
        d.xfrc_applied[b_id] = load[i]
        physics.advance(m, d)
        peak = np.maximum(peak, np.abs(d.qvel[:29]))
        effort = np.maximum(effort, np.abs(d.ctrl))
        limits = np.maximum(
            limits, np.maximum(d.qpos[:29] - m.jnt_range[:29, 1], m.jnt_range[:29, 0] - d.qpos[:29])
        )
        for j, (a, c) in enumerate(d.contact.geom):
            if m.geom_bodyid[a] == b_id or m.geom_bodyid[c] == b_id:
                g = c if m.geom_bodyid[a] == b_id else a
                n = m.geom(g).name
                key = next(
                    (
                        k
                        for k, dig in enumerate(
                            ("desk", "hand", "thumb", "index", "middle", "ring", "pinky")
                        )
                        if dig in n
                    ),
                    None,
                )
                if key is None:
                    robot_hits.add(n)
                    continue
                physics.contact_force(m, d, j, f)
                support[i, key] += max(0.0, f[0])
                if key and f[0] > 1.0e-7:
                    h = a if c == g else c
                    if h != gid or n not in permitted:
                        offcap[i] += f[0]
                        if f[0] > 0.001:
                            robot_hits.add(n + "-" + m.geom(h).name)
                    else:
                        tips[i, key - 2] = mat.T @ (d.contact[j].pos - d.xpos[b_id])
            elif any(body == 0 or body in arm_links for body in (m.geom_bodyid[a], m.geom_bodyid[c])):
                robot_hits.add(m.geom(a).name + "-" + m.geom(c).name)
        if not np.isfinite(load[i]).all() or d.time < i / hz - 1.0e-7:
            raise ValueError("unstable")
    residual = (
        load[:, :3].sum(0) / hz
        + water.mass * water.v.numpy().sum(0)
        + np.array([0, 0, 9.81 * d.time * 998 * FILL])
    )
    pos = np.array(pos)
    t = np.arange(steps) / hz
    axis = R.from_quat(pos[:, 3:7]).as_matrix()[:, :, 2]
    tilt = np.degrees(np.arccos(axis[:, 2].clip(-1.0, 1.0)))
    desk = support[:, 0] > 0.001
    contact = support[:, 1:].sum(1) > 0.001
    lift = np.flatnonzero(desk & (t < 1.45))
    hit = np.flatnonzero(desk & (t > 1.65))
    hand = np.flatnonzero(contact)
    last = int(hand[-1]) if len(hand) else 0
    start = int(hand[0]) if len(hand) else 0
    up = int(lift[-1]) if len(lift) else 0
    landing = int(hit[0]) if len(hit) else steps - 1
    grasp = (support[:, 2] > 0.05) & (np.max(support[:, 3:], axis=1) > 0.05) & (~desk)
    k = min(len(pos) - 1, last // stride + 1)
    j = max(0, (landing - 1) // stride)
    turn = np.degrees(np.arccos(np.sum(axis[1:] * axis[:-1], axis=1).clip(-1.0, 1.0)))
    cap = pos[:, :3] + axis * 0.196
    phi = np.unwrap(np.arctan2(axis[:, 0], axis[:, 2]))
    tmin = int(np.argmin(cap[: k + 1, 0]))
    info = {
        "max_non_tip_or_non_cap_N": float(offcap.max()),
        "angle_deg_at_release": float(np.degrees(phi[k])),
        "pre_angle_deg": float(np.degrees(phi[j])),
        "x_min": float(cap[tmin, 0]),
        "time_x_min": float(tmin / 180.0),
        "released_cap_xyz": cap[k].tolist(),
        "name": out.name,
        "action": action,
        "grip": grip,
        "base": base,
        "hz": hz,
        "end": end,
        "substeps": substeps,
        "mu": mu,
        "spacing": spacing,
        "n_particles": water.n,
        "momentum_error": float(np.linalg.norm(residual)),
        "motor_speed": float(max(peak / speeds)),
        "motor_effort": float(max(effort / ctrl.bound)),
        "joint_violation": float(max(limits)),
        "other_hits": sorted(robot_hits),
        "time_touched": float(t[start]),
        "contact_end": float(t[last]),
        "liftoff": float(t[up]),
        "landing": float(t[landing]),
        "flight": float(t[landing] - t[last]),
        "suspended_grasp_s": float(grasp[up:last].sum() / hz),
        "contact_duty": float(contact[up:last].mean()) if last > up else 0.0,
        "height_at_release": float(pos[k, 2]),
        "peak_height": float(max(pos[:, 2])),
        "peak_contact_N": support.max(0).tolist(),
        "tilt_before_contact": float(tilt[j]),
        "max_tilt_in_flight": float(tilt[k : j + 1].max()) if j >= k else 0.0,
        "swept_deg": float(turn[up // stride : j].sum()),
        "air_deg": float(turn[k:j].sum()),
        "final_tilt": float(tilt[-1]),
        "tail_tilt": float(max(tilt[-36:])),
        "last_xyz": pos[-1, :3].tolist(),
        "last_speed": float(np.linalg.norm(pos[-1, 7:10])),
        "last_spin": float(np.linalg.norm(pos[-1, 10:])),
        "release_row": pos[k].tolist(),
        "impact_row": pos[j].tolist(),
        "elapsed": time.perf_counter() - tic,
    }
    if not len(hand):
        # A stationary control has no release or airborne phase. The
        # desk-contact search window is meaningful only after a pickup.
        info.update(
            time_touched=None,
            contact_end=None,
            liftoff=None,
            landing=None,
            flight=0.0,
            height_at_release=None,
            tilt_before_contact=None,
            max_tilt_in_flight=None,
            swept_deg=None,
            air_deg=0.0,
            release_row=None,
            impact_row=None,
        )
    points = np.array(liquid, "f")
    info["water"] = check(points, pos)
    np.savez(
        out / "results.npz",
        points=points,
        trace=pos,
        arm=rig,
        ctrl=motor,
        wall_wrench=load,
        contact_N=support,
        contacts_local=tips,
        other_N=offcap,
        rate=180,
        volume=FILL,
        spacing=spacing,
    )
    (out / "measurements.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    return info
