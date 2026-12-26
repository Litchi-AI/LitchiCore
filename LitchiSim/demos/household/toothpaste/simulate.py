"""Robot efforts and pressure feedback at the common contact step."""

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from .motion import END, Servo
from .paste import AREA, DENSITY, EXIT, OFFSET, WEIGHT, Reservoir
from .scene import TIP, M, make
from .tufts import YOUNG

# Normal loads accumulated in 10 ms windows.
(
    LEFT_THUMB,
    LEFT_FINGERS,
    RIGHT_THUMB,
    RIGHT_FINGERS,
    TUBE_TABLE,
    BRUSH_TABLE,
    CROSS,
    OTHER,
) = range(8)


def classify(m):
    pair = np.full((m.ngeom, m.ngeom), OTHER)
    for i in range(m.ngeom):
        for j in range(i, m.ngeom):
            a, b = sorted((i, j), key=lambda k: m.geom_bodyid[k])
            name = m.geom(a).name
            other = m.body(m.geom_bodyid[b]).name
            tag = OTHER
            tube = other in ("tube", "wall")
            if name == "table" and tube:
                tag = TUBE_TABLE
            elif name == "table" and other == "brush":
                tag = BRUSH_TABLE
            elif name.startswith("left_") and tube:
                tag = LEFT_THUMB if name.startswith("left_thumb") else LEFT_FINGERS
            elif name.startswith("right_") and other == "brush":
                tag = RIGHT_THUMB if name.startswith("right_thumb") else RIGHT_FINGERS
            elif name.startswith(("left_", "right_")) or other == "brush":
                tag = CROSS
            pair[i, j] = pair[j, i] = tag
    return pair


def rigid(hz, viscosity, shift_m, control, reaction=None, stop=END):
    m = make(1 / hz, shift_m)
    d = mj.MjData(m)
    t = np.arange(round(stop * hz)) / hz
    servo = Servo(m, t, control)
    d.qpos[:58] = servo.pos[0]
    mjcf.kinematics(m, d)
    tube = m.body("tube").id
    brush = m.body("brush").id
    dt = 1 / hz
    paste = Reservoir(viscosity)
    stride = hz // 100
    bins = len(t) // stride
    qc = np.empty((bins, m.nq))
    flow = np.empty((bins, 5))
    loads = np.zeros((bins, 8))
    worst = 0.0
    speed = 0.0
    min_gap = 1.0
    key = ""
    categories = classify(m)
    a, b = np.empty(9), np.empty(9)
    for i in range(len(t)):
        if i and i % stride == 0:
            servo.relax(i, stride, t[i], loads[i // stride - 1, LEFT_THUMB] / stride)
        servo.apply(m, d, i)
        mj.mju_quat2Mat(a, d.qpos[61:65])
        mj.mju_quat2Mat(b, d.qpos[69:73])
        axis = a[::3]
        R = b.reshape(3, 3)
        tip = d.qpos[58:61] + TIP * M * axis
        values = paste.advance(dt, d.qpos[65], axis[2])
        d.qfrc_applied[64] = -AREA * values[1]
        d.xfrc_applied[tube, :3] = -axis * (DENSITY * values[3] ** 2 / EXIT)
        d.xfrc_applied[tube, 2] += WEIGHT * paste.emitted
        frame = i // stride
        if reaction is not None:
            force = reaction[frame, :3]
            d.xfrc_applied[brush, :3] = force
            d.xfrc_applied[brush, 3:] = reaction[frame, 3:] + np.cross(
                R @ (OFFSET - m.body_ipos[brush]), force
            )
        if i % stride == 0:
            qc[frame] = d.qpos
            flow[frame] = values
        mjcf.advance(m, d)
        if d.warning.number.any():
            raise RuntimeError(f"unstable at step {i}")
        speed = max(speed, float(abs(d.qvel[servo.arm]).max()))
        if d.ncon:
            c = d.contact
            ids = c.efc_address
            a1, b1 = c.geom.T
            force = np.where(ids >= 0, d.efc_force[ids], 0.0)
            loads[frame] += np.bincount(categories[a1, b1], weights=force, minlength=8)
            if -c.dist.min() > worst:
                worst = -c.dist.min()
                key = " / ".join(m.geom(n).name for n in c.geom[c.dist.argmin()])
        # Bare rim clearance is a diagnostic only. It never changes the flow.
        start = R.T @ (tip - d.qpos[66:69]) - OFFSET
        direction = R.T @ axis
        if direction[2] < -0.5 and abs(start[0]) < 0.020 and abs(start[1]) < 0.012:
            min_gap = min(
                min_gap, start[2] - 0.0056 * np.sqrt(max(0.0, 1.0 - direction[2] ** 2))
            )
    return {
        "qpos": qc,
        "flow": flow,
        "loads": loads / stride,
        "peak": worst,
        "peak_pair": key,
        "arm_speed": speed,
        "clearance": min_gap,
        "hz": hz,
        "control": control,
        "shift_m": shift_m,
        "viscosity": viscosity,
    }


def simulate(
    hz,
    viscosity,
    shift_m,
    control,
    material_hz=800,
    cell_m=0.0009,
    young_pa=YOUNG,
    cohesion_n_m=0.055,
):
    """Offline partitioned coupling, with one contact-load correction."""
    from scipy.spatial.transform import Rotation

    from .material import solve

    args = (hz, viscosity, shift_m, control)
    first = rigid(*args)
    # The channel up to this point is handled by the reservoir law alone.
    # Prime the last few mm of the bore before the first nonzero flow.
    flowing = np.flatnonzero(first["flow"][:, 4] > 0)
    start = max(0, min(375, int(flowing[0]) - 8)) if len(flowing) else 375
    options = {
        "rate": material_hz,
        "dx": cell_m,
        "viscosity": viscosity,
        "young": young_pa,
        "gamma": cohesion_n_m,
    }

    def material(data):
        return solve(data["qpos"][start:], data["flow"][start:, 4], **options)

    m = material(first)
    applied = np.zeros((len(first["qpos"]), 6))
    applied[start:] = m["wrench"]
    if np.any(applied):
        record = rigid(*args, reaction=applied)
        m = material(record)
    else:
        record = first

    def head(x):
        return x[:, 66:69] + Rotation.from_quat(x[:, 69:73], scalar_first=True).apply(
            OFFSET
        )

    change = np.linalg.norm(head(first["qpos"]) - head(record["qpos"]), axis=1)
    record.update(m)
    record.update(material_start=start, applied=applied, max_correction=change.max())
    return record
