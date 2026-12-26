"""Two liquid transfers. Keep full thermal time through utensil changes."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from .cook import Cook
from .hold import Balance
from .motion import Servo
from .pour import Scoop
from .station import DUR, MOUNT, SPOON, M, plans, setup


def progress(state):
    h = state["h"]
    area = (0.36 / len(h)) ** 2
    g = state["g"]
    wet = h > 0.00025
    return np.r_[
        area * h.sum() * 1e6,
        area * wet.sum() * 1e4,
        (h * g).sum() / max(h.sum(), 1e-12),
        np.sum(h[g >= 0.80]) / max(h.sum(), 1.0e-12),
        np.sum(h * state["T"]) / max(h.sum(), 1e-12),
        h.max() * 1e3,
    ]


def play(
    folder,
    shot="base",
    previous=None,
    control="default",
    hz=3000,
    rate=1000,
    n=144,
    plate_c=168.0,
    viscosity=0.49,
    diffusivity=1.2e-5,
    settle=17.8,
):
    wp.config.log_level = wp.LOG_WARNING
    egg = shot == "egg"
    m, r = setup(shot, hz)
    d = mj.MjData(m)
    times = np.arange(round(DUR * hz)) / hz
    drive = Servo(m, times, control, plans(m, shot, control))
    balance = Balance(m)
    d.qpos[:58] = drive.pos[0]
    flow = Cook(
        n=n,
        rate=rate,
        viscosity=0.16 if egg else viscosity,
        plate_c=plate_c,
        diffusivity=diffusivity,
        previous=previous,
    )
    scoop = Scoop(r, 1 / rate, egg)
    plate = m.body("griddle").id
    stick = m.body("spreader").id
    pot = m.body("vessel").id
    spoon = m.body("ladle").id
    blade = m.geom("blade").id
    tool = np.zeros(12)
    vel = np.zeros(6)
    nfilm = round(DUR * rate)
    snap = round(DUR * 25)
    poses = np.empty((snap, m.nq))
    heights = np.empty((snap, n, n), np.float32)
    temp = np.empty_like(heights)
    setting = np.empty_like(heights)
    trajectory = np.zeros((snap, flow.jet.amount.shape[1], 4), np.float32)
    history = np.zeros((nfilm, 5))
    tips = np.zeros((nfilm, 12))
    reaction = np.zeros((nfilm, 6))
    readings = np.zeros((len(times), 7))
    flow_volume = 0.0
    contacts = {}
    groups = np.zeros((m.ngeom, m.ngeom), np.int32)
    for k in range(m.ngeom):
        name = m.body(m.geom_bodyid[k]).name
        if name.startswith(("left_", "right_")):
            groups[k, :] = groups[:, k] = 5
            side = int(name.startswith("right_"))
            grip = m.geom(("wood", "grip")[side]).id
            groups[k, grip] = groups[grip, k] = side * 2 + (1 if "thumb" in name else 2)
        if m.geom_bodyid[k] in (spoon, stick):
            for z in ("iron", "table"):
                idx = m.geom(z).id
                groups[k, idx] = groups[idx, k] = 6
    wrench = np.zeros(6)
    test = np.zeros(6)
    carried = 0.0 if previous is None else previous["h"].sum() * flow.dx**2
    curve = []
    step = hz // rate
    for i in range(len(times)):
        mjcf.kinematics(m, d)
        if i % step == 0:
            j = i // step
            rp = d.xmat[plate].reshape(3, 3)
            axes = d.geom_xmat[blade].reshape(3, 3)
            offset = -axes[:, 2] * 0.010
            point = d.geom_xpos[blade] + offset
            axis = axes[:, 1]
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, blade, vel, 0)
            velocity = vel[3:] + np.cross(vel[:3], offset)
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, plate, test, 0)
            velocity -= test[3:] + np.cross(test[:3], point - d.xipos[plate])
            tool[:3] = rp.T @ (point - d.xpos[plate])
            tool[3:6] = rp.T @ axis
            tool[6:9] = rp.T @ velocity
            tool[9:] = rp.T @ np.cross(vel[:3] - test[:3], axis)
            tips[j] = tool
            rot = d.xmat[spoon].reshape(3, 3)
            u = rot @ MOUNT.T
            lip = d.xpos[spoon] + rot @ (SPOON * M)
            feed, history[j] = scoop.step(
                lip, u[:, 2], d.xpos[pot], d.xmat[pot].reshape(3, 3)
            )
            feed[:3] = rp.T @ (feed[:3] - d.xpos[plate])
            feed[3:6] = rp.T @ feed[3:6]
            if j % (rate // 25) == 0:
                a = j // (rate // 25)
                poses[a] = d.qpos
                state = flow.state()
                heights[a] = state["h"]
                temp[a] = state["T"]
                setting[a] = state["g"]
                trajectory[a, :, :3] = flow.jet.position.numpy()[0]
                trajectory[a, :, 3] = flow.jet.amount.numpy()[0]
                flow_volume = state["h"].sum() * flow.dx**2
                if a % 5 == 0:
                    curve.append(np.r_[j / rate, progress(state)])
            raw = flow.step(tool, feed)
            wrench[:3] = rp @ raw[:3]
            wrench[3:] = rp @ raw[3:]
            reaction[j] = wrench
        if i % (hz // 100) == 0:
            drive.correct(m, d, i, hz // 100, point, axis, wrench)
            balance.update(m, d, drive, i, hz // 100, lip, u)
        drive.apply(m, d, i)
        for b, sign in ((stick, 1.0), (plate, -1.0)):
            d.xfrc_applied[b, :3] = sign * wrench[:3]
            d.xfrc_applied[b, 3:] = sign * (
                wrench[3:] + np.cross(point - d.xipos[b], wrench[:3])
            )
        gravity = 1060.0 * 9.81
        d.xfrc_applied[plate, 2] -= gravity * (flow_volume + carried)
        d.xfrc_applied[pot, 2] = -gravity * scoop.reservoir
        weight = -gravity * scoop.volume
        d.xfrc_applied[spoon, 2] = weight
        d.xfrc_applied[spoon, 3:] = [
            (lip[1] - d.xipos[spoon, 1]) * weight,
            -(lip[0] - d.xipos[spoon, 0]) * weight,
            0.0,
        ]
        mjcf.advance(m, d)
        readings[i, 6] = -d.contact.dist.min(initial=0.0)
        ids = groups[d.contact.geom[:, 0], d.contact.geom[:, 1]]
        for k in np.flatnonzero(ids):
            mjcf.contact_force(m, d, k, test)
            readings[i, ids[k] - 1] += test[0]
            if ids[k] >= 5 and test[0] > 0.02:
                a, b = d.contact.geom[k]
                key = "/".join(m.body(m.geom_bodyid[l]).name for l in [a, b])
                contacts.setdefault(key, [times[i], 0])
                contacts[key][-1] = max(contacts[key][-1], float(test[0]))
        if d.warning.number.any():
            raise RuntimeError(str(d.warning.number))
        if i % (hz * 3) == 0:
            print(shot, round(times[i], 1), progress(state).round(3), flush=True)
    flow.check()
    # No hand remains over the iron during the off-camera tool change.
    # Continue the grid and heat exchange on the resting plate.
    rest = np.zeros(12)
    rest[2] = 0.24
    flow.tool.assign(rest.astype(np.float32))
    hold = []
    for k in range(round(settle * rate)):
        if k % (rate // 5) == 0:
            sample = flow.state()
            curve.append(np.r_[DUR + k / rate, progress(sample)])
            hold.append(np.stack([sample[v] for v in ("h", "T", "g")]).astype("f"))
        wp.capture_launch(flow.graphs[0])
    final = flow.state()
    curve.append(np.r_[DUR + settle, progress(final)])
    flow.check()
    curve = np.array(curve)
    settings = curve[curve[:, 4] >= 0.9, 0]
    captured = flow.jet.captured.numpy()[0] * 1e6
    spill = flow.loss.numpy()[0] * 1.0e6 * flow.dx**2
    lost = flow.jet.lost.numpy()[0] * 1e6
    info = {
        "shot": shot,
        "loaded_ml": scoop.max_fill * 1e6,
        "net_from_bowl_ml": (scoop.initial - scoop.reservoir) * 1e6,
        "ladle_ml": scoop.volume * 1e6,
        "landed_ml": captured,
        "missed_ml": lost,
        "spilled_ml": spill,
        "balance_error_ml": abs(
            (scoop.initial - scoop.reservoir - scoop.volume) * 1e6
            - lost
            - spill
            - curve[-1, 1]
        ),
        "first_deposit_s": float(curve[curve[:, 1] > 0.1, 0][0])
        if captured > 0.1
        else None,
        "set_90_s": float(settings[0]) if len(settings) else None,
        "footprint_cm2": float(curve[-1, 2]),
        "set_mass_fraction": float(curve[-1, 4]),
        "max_depth_mm": float(curve[-1, 6]),
        "peak_film_N": float(np.linalg.norm(reaction[:, :3], axis=1).max()),
        "contacts": contacts,
        "peak_contact_depth_mm": float(readings[:, 6].max() * 1e3),
        "grasp_fractions": (readings[:, :4] > 0.03).mean(axis=0).tolist(),
        "plate_shift_mm": float(np.ptp(poses[:, 58:61], axis=0).max() * 1e3),
        "pot_shift_mm": float(np.ptp(poses[:, 72:75], axis=0).max() * 1e3),
    }
    print(json.dumps(info, allow_nan=False), flush=True)
    folder = Path(folder)
    np.savez_compressed(
        folder / (shot + ".npz"),
        shot=shot,
        poses=poses,
        h=heights,
        T=temp,
        g=setting,
        history=history,
        jet=trajectory,
        hold=hold,
        contact=readings,
        curve=curve,
        rate=rate,
        hz=hz,
        tips=tips,
        reaction=reaction,
        plate_c=plate_c,
    )
    np.savez_compressed(
        folder / (shot + "_end.npz"), speed=flow.pool.speed.numpy(), **final
    )
    (folder / (shot + ".json")).write_text(
        json.dumps(info, indent=2, allow_nan=False), encoding="utf8"
    )
    return final, info
