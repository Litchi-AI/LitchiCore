"""Native contact integration and load observations for one complete cleanup."""

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from .motion import END, Drive
from .scene import START, N, make

# Loads in the recording use unordered pairs of these roles.
TABLE, LEFT_THUMB, LEFT, RIGHT_THUMB, RIGHT, PAN, HEAD, TUFT, BEAD, LIP = range(10)


def role(name):
    for prefix, index in (
        ("table", TABLE),
        ("left_thumb", LEFT_THUMB),
        ("left_", LEFT),
        ("right_thumb", RIGHT_THUMB),
        ("right_", RIGHT),
        ("head", HEAD),
        ("tuft", TUFT),
        ("bead", BEAD),
        ("lip", LIP),
    ):
        if name.startswith(prefix):
            return index
    return PAN


def simulate(hz, seed, young_pa, control):
    m = make(1 / hz, seed, young_pa)
    d = mj.MjData(m)
    stride = hz // 100
    t = np.arange(round(END * hz)) / hz
    drive = Drive(m, t, control)
    d.qpos[:58] = drive.pos[0]
    mjcf.kinematics(m, d)
    count = len(t) // stride
    poses = np.empty((count, m.nq))
    loads = np.zeros((count, 100))
    bed = np.zeros((count, N))
    roles = np.array([role(m.geom(i).name) for i in range(m.ngeom)])
    first = m.geom("bead0").id
    tray = m.geom("tray").id
    lowest = np.zeros(100)
    peak = 0.0
    pair = ""
    when = 0.0
    speed = 0.0
    for i in range(len(t)):
        drive.apply(m, d, i)
        frame = i // stride
        if i % stride == 0:
            poses[frame] = d.qpos
        mjcf.advance(m, d)
        if d.warning.number.any():
            raise RuntimeError(f"Integration warning at step {i}")
        speed = max(speed, float(np.abs(d.qvel[drive.arm]).max()))
        if not d.ncon:
            continue
        # Elliptic cone. First constraint scalar at each contact is the
        # compressive normal force. Aggregate over the entire 10 ms bin.
        contact = d.contact
        a, b = contact.geom.T
        ra, rb = roles[a], roles[b]
        key = 10 * np.minimum(ra, rb) + np.maximum(ra, rb)
        addr = contact.efc_address
        force = np.where(addr >= 0, d.efc_force[addr], 0.0)
        loads[frame] += np.bincount(key, weights=force, minlength=100)
        supported = ((a == tray) & (b >= first)) | ((b == tray) & (a >= first))
        ids = np.maximum(a, b)[supported] - first
        bed[frame] += np.bincount(ids, weights=force[supported], minlength=N)
        np.minimum.at(lowest, key, contact.dist)
        j = contact.dist.argmin()
        if -contact.dist[j] > peak:
            peak = -contact.dist[j]
            when = t[i]
            pair = " / ".join(m.geom(h).name for h in contact.geom[j])
    return {
        "qpos": poses,
        "loads": loads.reshape(count, 10, 10) / stride,
        "bed": bed / stride,
        "depth": -lowest.reshape(10, 10),
        "peak": peak,
        "peak_pair": pair,
        "peak_time": when,
        "arm_speed": speed,
        "hz": hz,
        "seed": seed,
        "young_pa": young_pa,
        "control": control,
        "stiffness": m.joint("tuft0").stiffness[0],
        "initial": m.qpos0[START:],
    }
