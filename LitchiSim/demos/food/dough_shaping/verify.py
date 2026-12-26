"""Offline checks on the native recording, including an independent cut graph."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from litchisim.engine.backend import host_mjcf as mjcf
from .arms import AXES, PAD, TIP, TOES, build
from .skin import Boundary


def audit(path, surfaces=False):
    if surfaces:
        from igl.copyleft.cgal import remesh_self_intersections
    report = json.loads((path / "episode.json").read_text())
    with np.load(path / "states.npz") as f:
        r = dict(f)
    x = r["x"]
    if len(x) != report["frames"] or not all(np.isfinite(v).all() for v in r.values()):
        raise ValueError("Incomplete or nonfinite recording")
    hands = bool(r.get("hands", False))
    roll = bool(r.get("roll_only", False))
    if roll != report.get("roll_only", False) or (roll and not hands):
        raise ValueError("Inconsistent tool configuration")
    if roll:
        from . import rolling as geometry
    else:
        from . import arms as geometry
    if hands:
        if roll:
            from .rolling import build as build_hand
        else:
            from .hands import build as build_hand

        m, _, _ = build_hand(float(r["dt"]), float(r["yaw"]))
    else:
        m, _, _ = build(float(r["dt"]))
    contacts_at_fingers = 0.0
    fingers = ("right_thumb_DP_pad", "right_index_DP_pad")
    d = mj.MjData(m)
    fwd = 0.0
    board = 0.0
    over = np.zeros(5)
    bad_contacts = []
    crossed = []
    pieces = []
    live = None
    for k, q in enumerate(r["q"] - r["dt"] * r["v"]):
        d.qpos[:] = q
        mjcf.kinematics(m, d)
        fwd = max(fwd, float(np.linalg.norm(r["p"][k] - d.site_xpos, axis=1).max()))
        for contact in d.contact:
            pair = {m.geom(i).name for i in contact.geom}
            if hands:
                if (
                    "pin_handle" in pair and any(s.startswith("left_") for s in pair)
                ) or (
                    ("pin_right" if roll else "blade_handle") in pair
                    and any(s.startswith("right_") for s in pair)
                ):
                    contacts_at_fingers = max(contacts_at_fingers, -float(contact.dist))
                    continue
                if "board" in pair and any(
                    s in ("pin_roller", "blade_steel")
                    or "_foot" in s
                    or (roll and s == "blade_handle")
                    for s in pair
                ):
                    board = max(board, -float(contact.dist))
                    continue
            if pair != {"board", "a1_knife"}:
                bad_contacts.append([k, *sorted(pair)])
            board = max(board, -float(contact.dist))
        new = r["field"][k] > 0.0
        if live is None or not np.array_equal(new, live):
            if live is not None and np.any(new & ~live):
                raise ValueError(f"Material reconnected at frame {k}")
            live = new
            i, j = r["bonds"][live].T
            n = x.shape[1]
            count, lab = connected_components(
                csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False
            )
            _, gpu = np.unique(r["label"][k], return_inverse=True)
            if not np.array_equal(lab, gpu):
                raise ValueError(f"CUDA component mismatch at frame {k}")
            pieces.append(
                {
                    "frame": k,
                    "parts": count,
                    "sizes": np.bincount(lab).tolist(),
                    "severed": int((~new).sum()),
                }
            )
            if surfaces:
                skin = Boundary(r["initial"], r["bonds"], new)
        if surfaces:
            xyz = skin.points(x[k]).astype(np.float64)
            hits = remesh_self_intersections(
                xyz, skin.faces.astype(np.int64), detect_only=True
            )[2]
            if len(hits):
                crossed.append([k, len(hits)])
            over[0] = max(over[0], -xyz[:, 2].min())
            for a in range(2):
                local = (xyz - r["p"][k, a]) @ r["rot"][k, a]
                if hands:
                    g = m.geom(fingers[a]).id
                    radius = m.geom_size[g, 0]
                    axis = d.geom_xpos[g] - d.xpos[m.geom_bodyid[g]]
                    delta = xyz - d.geom_xpos[g]
                    delta -= (
                        np.clip((delta @ axis) / (axis @ axis), -1.0, 0.0)[:, None]
                        * axis
                    )
                    over[a + 1] = max(
                        over[a + 1], radius - np.linalg.norm(delta, axis=1).min()
                    )
                    fwd = max(
                        fwd,
                        float(np.linalg.norm(r["tips"][k, a] - d.geom_xpos[g])),
                    )
                else:
                    delta = local - TOES[a]
                    delta -= (
                        np.clip((delta @ AXES[a]) / (AXES[a] @ AXES[a]), 0.0, 1.0)[
                            :, None
                        ]
                        * AXES[a]
                    )
                    delta[:, 0] -= np.where(delta[:, 0] > 0.0, PAD, -PAD)
                    over[a + 1] = max(
                        over[a + 1], TIP - np.linalg.norm(delta, axis=1).min()
                    )
                if not a:
                    ids = abs(local[:, 0]) <= geometry.SPAN
                    over[3] = max(
                        over[3],
                        geometry.RADIUS
                        - np.linalg.norm(local[ids, 1:], axis=1).min(initial=1.0),
                    )
                else:
                    u, v, z = local.T
                    inside = np.minimum.reduce(
                        [
                            geometry.BLADE - abs(u),
                            z,
                            (0.076 if roll else 0.062) - z,
                            (0.0028 if roll else np.clip(0.24 * z, 0.0, 0.0018))
                            - abs(v),
                        ]
                    )
                    over[4] = max(over[4], inside.max())
    if roll:
        above = np.all(
            abs(x[:, :, :2] - [geometry.CX, geometry.CY]).max(axis=(0, 1)) + 0.00265
            < geometry.BOARD[:2]
        )
        # Check deformation independently from the recorded particle positions.
        from .physics import SKIN

        rest = r["initial"]
        extent = np.ptp(x[-5:, :, 1], axis=1)
        height = x[-5:, 2::3, 2].mean(axis=1) + SKIN
        task = (
            (height < 0.95 * (rest[:, 2].max() + SKIN)).all()
            and (extent > 1.05 * np.ptp(rest[:, 1])).all()
            and report["final"]["rolled"][0]
            and report["final"]["legal"][0]
            and min(report["opposing_grasp_frames"][0]) == len(x)
            and pieces[-1]["parts"] == 1
            and pieces[-1]["severed"] == 0
        )
    else:
        above = np.all(abs(x[:, :, :2]).max(axis=(0, 1)) < geometry.BOARD[:2])
        task = pieces[-1]["parts"] == 3
    success = bool(
        report["completion"][0]
        and above
        and task
        and board < 0.00075
        and fwd < 0.00001
        and not bad_contacts
        and not crossed
    )
    return {
        "verified": success,
        "frames": len(x),
        "surface_check": surfaces,
        "topology": pieces,
        "fk_max_error_m": fwd,
        "rigid_penetration_m": board,
        "handle_overlap_m": contacts_at_fingers if hands else None,
        "unexpected_contact": bad_contacts,
        "skin_self_intersections": crossed if surfaces else None,
        "sampled_skin_overlap_m": dict(
            zip(
                [
                    "board",
                    "thumb" if hands else "front",
                    "index" if hands else "rear",
                    "roller",
                    "knife",
                ],
                over.tolist(),
            )
        )
        if surfaces
        else None,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("record", type=Path)
    ap.add_argument(
        "--surfaces", action="store_true", help="Check replay skin with libigl and CGAL"
    )
    opt = ap.parse_args()
    result = audit(opt.record, opt.surfaces)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["verified"] else 1)
