"""Independent CPU audit of recorded (lane zero) topology, loads and geometry."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import label, map_coordinates
from scipy.spatial.transform import Rotation

from litchisim.engine.robot import panda_grasp as hand

from .arms import BOARD, build
from .surfaces import surfaces


def first_plane(r):
    split = np.flatnonzero(r["counts"][:, 0, 1] > 1)
    if not len(split):
        return None
    k = int(split[0])
    mask = (r["body"] > 0.0) & (r["phi"][k, 0] <= 0.0)
    xyz = r["origin"] + np.argwhere(mask) * r["pitch"]
    if len(xyz) < 4:
        return None
    mean = xyz.mean(0)
    normal = np.linalg.eigh(np.cov(xyz.T))[1][:, 0]
    if normal[0] < 0:
        normal *= -1.0
    return {
        "frame": k,
        "normal": normal.tolist(),
        "offset_mm": float(1000.0 * np.dot(mean, normal)),
        "heading_deg": float(np.degrees(np.arctan2(normal[1], normal[0]))),
        "tilt_deg": float(np.degrees(-np.arcsin(normal[2]))),
        "rms_mm": float(1000.0 * np.std(xyz @ normal)),
    }


def geometry(r):
    # Test every recorded surface vertex against other pieces' interpolated
    # material fields. Penalty contacts permit finite elastic indentation.
    mutual = board = 0.0
    worst_frame = None
    on_board = True
    n = r["mass"].shape[-1]
    for k, pieces in surfaces(r, range(len(r["q"]))):
        boxes = [(x.min(0), x.max(0)) for _, x, *_ in pieces]
        for (j, x, *_), (lo, hi) in zip(pieces, boxes, strict=True):
            board = max(board, -float(lo[2]))
            if (np.maximum(np.abs(lo[:2]), np.abs(hi[:2])) >= BOARD[:2]).any():
                on_board = False
            for (other, *_), (a, b) in zip(pieces, boxes, strict=True):
                if other == j or (a >= hi).any() or (b <= lo).any():
                    continue
                p = x[((x > a) & (x < b)).all(1)]
                if not len(p):
                    continue
                s, h = divmod(other, n)
                rot = Rotation.from_quat(r["rot"][k, s, h]).as_matrix()
                u = (p - r["pos"][k, s, h]) @ rot / (1.0 + r["strain"][k, s, h]) + r[
                    "center"
                ][k, s, h]
                grid = (u - r["origin"]) / r["pitch"]
                field = r["phi"][k, s]
                local = np.where(
                    (field > 0.0) & (r["owner"][k, s] != other),
                    -float(r["pitch"]),
                    field,
                )
                depth = float(map_coordinates(local, grid.T, order=1, cval=-1.0).max())
                if depth > mutual:
                    mutual, worst_frame = depth, k
    return {
        "on_board": on_board,
        "board_overlap_m": board,
        "mutual_overlap_m": mutual,
        "deepest_frame": worst_frame,
    }


def audit(path, expect="full"):
    report = json.loads((path / "episode.json").read_text())
    with np.load(path / "states.npz", allow_pickle=False) as f:
        r = dict(f)
    dex = r["q"].shape[1] > 14
    m, _, _ = build(float(r["dt"]), dex=dex)
    allowed = hand.classify(m)
    d = mj.MjData(m)
    links = [
        m.body(f"tool_body{i}" if dex else f"a{i}_panda_link8").id for i in range(2)
    ]
    n = len(r["q"])
    if n != report["frames"] or n < 5:
        raise ValueError("Incomplete recording")
    events = []
    unexpected = []
    pose = rigid = feedback = 0.0
    last = np.ones(2, dtype=int)
    previous = np.stack([r["body"]] * 2)
    seen = set()
    for k, q in enumerate(r["q"]):
        hand.coupled_pose(m, d, q, r["v"][k])
        pose = max(pose, float(np.linalg.norm(d.site_xpos - r["p"][k], axis=1).max()))
        if d.ncon:
            if not dex:
                rigid = max(rigid, -float(d.contact.dist.min()))
            else:
                for pair, dist in zip(d.contact.geom, d.contact.dist, strict=True):
                    if not allowed[tuple(pair)]:
                        rigid = max(rigid, -float(dist))
            if any(
                not allowed[tuple(pair)]
                and set(pair) != {m.geom("board").id, m.geom("edge_geom").id}
                for pair in d.contact.geom
            ):
                unexpected.append(k)
        probe = r["probe"][k]
        w = np.stack([probe[0] + probe[1], probe[2]])
        w[:, 3:] += np.cross(d.site_xpos - d.xipos[links], w[:, :3])
        feedback = max(feedback, float(np.abs(w - r["w"][k]).max()))
        field = r["phi"][k]
        if (field > previous).any():
            raise ValueError(f"Material grew at frame {k}")
        for a in range(2):
            if k and np.array_equal(field[a], previous[a]):
                continue
            active = field[a] > 0.0
            cc, num = label(active)
            owner = r["owner"][k, a]
            if not np.array_equal(active, owner >= 0):
                raise ValueError(f"Field and labels disagree at {k}")
            ids = np.flatnonzero(r["mass"][k, a] > 0.0) + a * r["mass"].shape[-1]
            if num != len(ids) or num != r["counts"][k, a, 1]:
                raise ValueError(f"Component count mismatch at {k}")
            seen.clear()
            for j in ids:
                values = np.unique(cc[owner == j])
                if len(values) != 1 or int(values[0]) in seen:
                    raise ValueError(f"Bad ownership at {k}")
                seen.add(int(values[0]))
            if num != last[a]:
                events.append([k, a, int(num)])
                last[a] = num
        previous = field
    topo = [row[1:] for row in events] == [
        [a, i] for a, limit in enumerate([5, 7]) for i in range(2, limit + 1)
    ]
    boundary = geometry(r)
    work = r["work"]
    work_error = float(np.abs(work[:, :, 0] - work[:, :, 1]).max())
    mass = r["mass"].sum(2)
    loss = float((mass[0] - mass).max())
    trace = r["trace"]
    forces = np.stack([trace[:, 0, :3] + trace[:, 1, :3], trace[:, 2, :3]], axis=1)
    force_error = float(np.abs(trace[:, 3:, :3] - forces).max())
    condition = report["completion"][0] and topo
    if expect == "single":
        condition = [row[1:] for row in events] == [[0, 2]] and work[-1, 0, 0] > 0.0
    elif expect == "partial":
        condition = not events and work[-1, 0, 0] > 0.0 and r["counts"][-1, 0, 0] > 0
    elif expect == "intact":
        condition = (
            not events
            and r["counts"][-1, :, 0].sum() == 0
            and work[-1, :, 0].sum() == 0.0
        )
    success = bool(
        condition
        and not report["protection_stop"][0]
        and not unexpected
        and rigid < 0.00075
        and pose < 1.0e-5
        and feedback < 1.0e-5
        and force_error < 1.0e-5
        and work_error < 1.0e-4
        and (np.diff(work[:, :, 0], axis=0) >= 0).all()
        and loss < 0.001
        and boundary["on_board"]
        and max(boundary["board_overlap_m"], boundary["mutual_overlap_m"]) < 0.0025
    )
    return dict(
        expected=expect,
        recorded_checks_pass=success,
        frame_count=n,
        lane=0,
        split_events=events,
        ordered=topo,
        first_plane=first_plane(r),
        unexpected_rigid_contact_frames=unexpected,
        blade_board_overlap_m=rigid,
        tool_pose_error_m=pose,
        feedback_error=feedback,
        force_error_N=force_error,
        work_error_J=work_error,
        maximum_mass_loss_kg=loss,
        **boundary,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("record", type=Path)
    ap.add_argument(
        "--expect", choices=("full", "single", "partial", "intact"), default="full"
    )
    args = ap.parse_args()
    path = args.record
    result = audit(path, args.expect)
    text = json.dumps(result, allow_nan=False, indent=2)
    (path / "audit.json").write_text(text + "\n")
    print(text)
    if not result["recorded_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
