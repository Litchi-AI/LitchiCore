"""Judge the shot using contact order, free flight and a downward basket crossing."""

import numpy as np
from scipy.spatial.transform import Rotation

from .net import LAYERS, Mesh, N
from .scene import HOOP, HZ, RAD, RIM, compression


def evaluate(data, unexpected):
    q = data["poses"]
    p = q[:, -7:-4]
    t = data["time"]
    f = data["signal"]
    v = data["motion"][:, 1:4]
    local = (
        Rotation.from_quat(q[:, 61:65], scalar_first=True).inv().apply(p - q[:, 58:61])
    )
    delta = local - HOOP
    crossings = np.flatnonzero((delta[:-1, 2] > 0) & (delta[1:, 2] <= 0)) + 1
    inside = [k for k in crossings if np.linalg.norm(delta[k, :2]) < RIM - 0.003 - RAD]

    def hits(*cols):
        return np.flatnonzero(f[:, cols].max(1) > 0.001)

    button = hits(0)
    cup = hits(1, 2)
    impacts = hits(3, 4, 5, 6, 7)
    floor = hits(5)
    cords = hits(7)
    made = bool(
        inside
        and len(floor)
        and floor[0] > inside[0]
        and len(cords)
        and np.any((cords >= inside[0]) & (cords < floor[0]))
        and np.min(delta[inside[0] : floor[0], 2]) < -0.10
    )
    returned = bool(
        len(hits(6))
        and -0.009 < local[-1, 0] < 0.012
        and abs(local[-1, 1]) < 0.10
        and 0.048 < local[-1, 2] < 0.069
        and np.linalg.norm(v[-1]) < 0.02
    )
    press = bool(
        len(button) and len(cup) and len(impacts) and button[-1] < cup[-1] < impacts[0]
    )
    end = int(cup[-1] + 1) if press else 0
    flight = 0.0
    err = 0.0
    if press:
        stop = int(impacts[0])
        flight = float(t[stop] - t[end])
        k = np.arange(stop + 1 - end)[:, None]
        predicted = p[end] + v[end] * k / HZ + [0, 0, -9.81] * k * (k + 1) / (2 * HZ**2)
        err = np.linalg.norm(p[end : stop + 1] - predicted, axis=1).max()
    net = Mesh()
    nodes = q[:, net.slice].reshape(len(t), LAYERS * N, 3)
    motion = np.linalg.norm(nodes - nodes[HZ // 2], axis=2)
    stiffness = data["K"]
    arm = data["speed"]
    valid = bool(
        not unexpected
        and data["gap"] < 0.0008
        and np.all(arm <= [2.175] * 4 + [2.61] * 3)
        and abs(q[:, 58:60]).max() < 0.001
    )
    if data["hover"]:
        valid = (
            valid
            and not len(button)
            and not len(impacts)
            and np.ptp(local[:, 0]) < 0.006
        )
    else:
        valid = valid and press and flight > 0.10 and err < 0.0003 and returned
    return {
        "valid": bool(valid),
        "made_basket": made,
        "returned": returned,
        "hit_rim": bool(len(hits(3))),
        "release_s": float(t[end]) if press else None,
        "release_velocity_m_s": v[end].round(5).tolist() if press else None,
        "free_flight_s": round(flight, 6),
        "max_ballistic_error_mm": round(float(err * 1000), 7),
        "spring_N_m": round(float(stiffness), 3),
        "peak_energy_mJ": round(
            float(500 * stiffness * compression(q[:, data["hinge"]]).max() ** 2), 3
        ),
        "apex_mm": round(float(p[:, 2].max() * 1000), 3),
        "max_net_motion_mm": round(float(motion[HZ:].max() * 1000), 3),
        "peak_load_N": f.max(0).round(5).tolist(),
        "max_overlap_mm": round(float(data["gap"] * 1000), 3),
        "joint_speed_rad_s": arm.round(4).tolist(),
        "unexpected_contacts": unexpected,
    }
