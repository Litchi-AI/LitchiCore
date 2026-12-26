"""Newton Warp arm dynamics coupled to a thin layer on the griddle."""

import mujoco as mj
import numpy as np
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from .batter import Batter
from .motion import END, Servo
from .scene import make


def simulate(
    control="default",
    hz=3000,
    rate=1000,
    n=144,
    ml=92.0,
    viscosity=0.49,
    plate_c=168.0,
    diffusivity=1.2e-5,
):
    wp.config.log_level = wp.LOG_WARNING
    m = make(hz)
    d = mj.MjData(m)
    times = np.arange(round(END * hz)) / hz
    drive = Servo(m, times, control)
    d.qpos[:58] = drive.pos[0]
    flow = Batter(n, rate, ml, viscosity, plate_c, diffusivity)
    plate = m.body("griddle").id
    spreader = m.body("spreader").id
    blade = m.geom("blade").id
    tool = np.zeros(12)
    vel = np.zeros(6)
    nfilm = round(END * rate)
    npos = round(END * 100)
    qpos = np.empty((npos, m.nq))
    loads = np.zeros((len(times), 6))
    errors = np.zeros((npos, 7))
    tips = np.zeros((nfilm, 12))
    reaction = np.zeros((nfilm, 6))
    h = np.empty((round(END * 50), n, n), np.float32)
    T = np.empty_like(h)
    metal = np.empty((npos // 10, n, n), np.float32)
    over = np.zeros(len(times))
    groups = np.zeros((m.ngeom, m.ngeom), np.int32)
    grip = m.geom("grip").id
    for k in range(m.ngeom):
        name = m.body(m.geom_bodyid[k]).name
        if name.startswith(("left_", "right_")):
            groups[k, :] = groups[:, k] = 4
            if name.startswith("right_"):
                groups[k, grip] = groups[grip, k] = 1 if "thumb" in name else 2
            else:
                handle = m.geom("leftgrip").id
                groups[k, handle] = groups[handle, k] = 3
        if m.geom_bodyid[k] == spreader:
            groups[k, m.geom("iron").id] = groups[m.geom("iron").id, k] = 5
            groups[k, m.geom("table").id] = groups[m.geom("table").id, k] = 6
    measured = np.empty(6)
    wrench = np.zeros(6)
    for i in range(len(times)):
        mjcf.kinematics(m, d)
        if i % (hz // rate) == 0:
            j = i // (hz // rate)
            axes = d.geom_xmat[blade].reshape(3, 3)
            offset = -axes[:, 2] * 0.010
            point = d.geom_xpos[blade] + offset
            axis = axes[:, 1]
            rp = d.xmat[plate].reshape(3, 3)
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, blade, vel, 0)
            velocity = vel[3:] + np.cross(vel[:3], offset)
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, plate, measured, 0)
            velocity -= measured[3:] + np.cross(measured[:3], point - d.xipos[plate])
            tool[:3] = rp.T @ (point - d.xpos[plate])
            tool[3:6] = rp.T @ axis
            tool[6:9] = rp.T @ velocity
            tool[9:] = rp.T @ np.cross(vel[:3] - measured[:3], axis)
            tips[j] = tool
            if j % (rate // 50) == 0:
                u = j // (rate // 50)
                h[u] = flow.pool.h.numpy().reshape(n, n)
                T[u] = flow.t.numpy().reshape(n, n)
            if j % (rate // 10) == 0:
                metal[j // (rate // 10)] = flow.plate.temperature.numpy().reshape(n, n)
            raw = flow.step(tool)
            wrench[:3] = rp @ raw[:3]
            wrench[3:] = rp @ raw[3:]
            reaction[j] = wrench
        if i % (hz // 100) == 0:
            k = i // (hz // 100)
            qpos[k] = d.qpos
            errors[k] = drive.correct(m, d, i, hz // 100, point, axis, wrench)
        drive.apply(m, d, i)
        for b, s in [(spreader, 1.0), (plate, -1.0)]:
            d.xfrc_applied[b, :3] = s * wrench[:3]
            d.xfrc_applied[b, 3:] = s * (
                wrench[3:] + np.cross(point - d.xipos[b], wrench[:3])
            )
        d.xfrc_applied[plate, 2] -= ml * 1e-6 * 1060 * 9.81
        mjcf.advance(m, d)
        over[i] = -d.contact.dist.min(initial=0.0)
        if d.ncon:
            ids = groups[d.contact.geom[:, 0], d.contact.geom[:, 1]]
            for k in np.flatnonzero(ids):
                mjcf.contact_force(m, d, k, measured)
                loads[i, ids[k] - 1] += measured[0]
        if d.warning.number.any():
            raise RuntimeError(str(d.warning.number))
    flow.check()
    return {
        "qpos": qpos,
        "control": control,
        "hz": hz,
        "rate": rate,
        "ml": ml,
        "viscosity": viscosity,
        "plate_c": plate_c,
        "diffusivity": diffusivity,
        "loads": loads,
        "errors": errors,
        "tips": tips,
        "reaction": reaction,
        "overlap": over,
        "h": h,
        "T": T,
        "metal": metal,
        "spill_ml": float(flow.loss.numpy()[0] * flow.dx**2 * 1e6),
        "final_h": flow.pool.h.numpy().reshape(n, n).copy(),
        "final_T": flow.t.numpy().reshape(n, n).copy(),
        "final_plate": flow.plate.temperature.numpy().reshape(n, n).copy(),
    }
