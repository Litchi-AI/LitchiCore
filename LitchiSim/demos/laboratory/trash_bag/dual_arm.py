"""Retarget the bag's two recorded grasp paths to a Panda / Sharpa workcell."""

from __future__ import annotations

import json
from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from litchisim.engine.robot import panda_sharpa_pair as pair
from litchisim.engine.robot import sharpa_wave

from . import shot

# A fingertip grasp on a single folded 5.2 mm cord. GRASP is designed for
# a thick rod. Flex the index MCP further and let the other three curl.
CLOSED = sharpa_wave.GRASP.copy()
CLOSED[5] += 0.147
OPEN = CLOSED.copy()
OPEN[:5] += (0.04, -0.02, -0.06, 0.0, 0.10)
OPEN[5:9] -= (0.21, 0.0, 0.048, 0.03)
OPEN[9:] -= 0.08
OPEN[18] = -0.14
SIDES = ("left", "right")
START = (
    (-0.8, 0.25, 0.0, -1.25, 0.0, 1.5, -1.0),
    (0.8, 0.25, 0.0, -1.25, 0.0, 1.5, 1.5),
)


BASES = ((-0.49, 0.045, 0.0), (0.49, 0.045, np.pi))


def _target(point, elapsed, side, contact):
    """Approach from outside, straddle the loop and follow its changing pitch."""
    pitch = np.deg2rad(29.0 - 53.0 * shot.mj((elapsed - 8) / 31))
    c, s = np.cos(pitch), np.sin(pitch)
    # Keep the pad normal perpendicular to the two diverging legs near the fold.
    orientation = np.array([[0.0, c, s], [1.0, 0.0, 0.0], [0.0, s, -c]])
    if side:
        mirror = np.diag([-1.0, 1.0, 1.0])
        orientation = mirror @ orientation @ mirror
    rotation = orientation @ contact[1].T
    center = np.array(point, dtype=float)
    center[0] += (2 * side - 1) * 0.048 * (1.0 - shot.mj((elapsed + 32) / 22))
    center[2] -= 0.012 * (shot.mj((elapsed + 48) / 21) - shot.mj((elapsed + 31) / 22))
    return center - rotation @ contact[0], rotation


def _solve(model, data, side, target):
    idx = slice(side * 29, side * 29 + 7)
    initial = data.qpos[idx].copy()
    wrist = data.body(f"a{side}_panda_link8")

    def residual(q):
        data.qpos[idx] = q
        mj.mj_kinematics(model, data)
        return np.r_[
            wrist.xpos - target[0],
            0.15 * (wrist.xmat - target[1].ravel()),
            0.001 * (q - initial),
        ]

    result = least_squares(residual, initial, bounds=model.jnt_range[idx].T, max_nfev=60)
    error = residual(result.x)
    if np.linalg.norm(error[:12]) > 5e-5:
        raise ValueError(f"unreachable {SIDES[side]} wrist pose {target[0]}")


@lru_cache(maxsize=2)
def retarget(source: str, grab: int, dynamic=False):
    """Drive the film and both frontends from the same joint-space trajectory."""
    plan = json.loads(source)
    if dynamic:
        from .drawstring import simulate

        return simulate(plan, grab)
    model, parts, hands, speeds = pair.assemble(BASES, shot.BIN_C[2])
    data = mj.MjData(model)
    data.qpos[:] = np.r_[START[0], CLOSED, START[1], CLOSED]
    mj.mj_kinematics(model, data)
    contacts = [pair.contact_frame(model, data, hands, side) for side in range(2)]
    # Distal surface separation depends on the finger posture, independently
    # of the wrist transform. Reuse measurements at repeated postures.
    surfaces = {}
    q, transforms, errors, gaps = [], [], [], []
    for frame in plan["frames"]:
        elapsed = frame - grab
        blend = shot.mj((elapsed + 18) / 18)
        gaps.append([])
        for side, key in enumerate("LR"):
            path = plan["sides"][key]["pinch"]
            data.qpos[side * 29 + 7 : side * 29 + 29] = OPEN + (CLOSED - OPEN) * blend
            target = _target(path[frame - 1], elapsed, side, contacts[side])
            _solve(model, data, side, target)
            wrist = data.body(f"a{side}_panda_link8")
            if (side, blend) not in surfaces:
                surfaces[side, blend] = pair.contact_frame(model, data, hands, side)
            center, _, gap = surfaces[side, blend]
            pinch = wrist.xpos + wrist.xmat.reshape(3, 3) @ center
            gaps[-1].append(gap)
            if frame >= grab:
                errors.append(np.linalg.norm(pinch - path[frame - 1]))
            path[frame - 1] = pinch.tolist()
        matrix = np.tile(np.eye(4), (model.nbody, 1, 1))
        matrix[:, :3, :3] = data.xmat.reshape(-1, 3, 3)
        matrix[:, :3, 3] = data.xpos
        transforms.append(matrix)
        q.append(data.qpos.copy())
    q = np.array(q)
    gap = np.array([contact[2] for contact in contacts])
    speed = np.abs(np.diff(q, axis=0)) * shot.FPS
    summary = {
        "model": "two Panda arms and Sharpa Wave hands, prescribed joint motion",
        "joints": model.nq,
        "closed_tip_gap_mm": (1000 * gap).tolist(),
        "cord_diameter_mm": 2000 * shot.CORD_RADIUS,
        "max_held_path_error_mm": float(1000 * max(errors)),
        "minimum_limit_margin_rad": float(
            np.minimum(q - model.jnt_range[:, 0], model.jnt_range[:, 1] - q).min()
        ),
        "max_speed_fraction": float(np.max(speed / speeds)),
    }
    if (
        summary["minimum_limit_margin_rad"] < 0
        or summary["max_speed_fraction"] > 1.0
        or max(errors) > 5e-5
        or not np.all((gap > 0.0045) & (gap <= 2 * shot.CORD_RADIUS))
    ):
        raise ValueError(f"invalid cinch trajectory {summary}")
    plan["arms"] = {
        "parts": parts,
        "transforms": np.array(transforms),
        "report": summary,
        "joints": q,
        "pinch_gap_m": np.array(gaps),
        "model": model,
    }
    return plan
