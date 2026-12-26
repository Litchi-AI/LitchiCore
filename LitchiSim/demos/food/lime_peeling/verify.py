"""Offline checks on the material and independently reconstructed robot frames."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

from demos.food.lime_slicing.verify import first_plane, geometry
from litchisim.engine.robot import panda_grasp as hand

from .motion import R, build


def audit(path):
    report = json.loads((path / "episode.json").read_text())
    with np.load(path / "states.npz", allow_pickle=False) as f:
        states = dict(f)
    r = states
    m, _, _ = build(float(r["dt"]))
    d = mj.MjData(m)
    allowed = hand.classify(m)
    allowed[m.geom("board").id, m.geom("edge_geom").id] = 1
    allowed[m.geom("edge_geom").id, m.geom("board").id] = 1
    knife = m.body("tool_body0").id
    tips = [
        i
        for i in range(m.nbody)
        if m.body(i).name.startswith("r_") and m.body(i).name.endswith("_distal")
    ]
    sites = [m.site(f"tool{i}").id for i in range(2)]
    previous = r["body"]
    events = []
    count = 1
    unexpected = []
    error = pose = 0.0
    n = len(r["q"])
    if n != report["frames"] or n < 5:
        raise ValueError("Incomplete recording")
    for k, q in enumerate(r["q"]):
        hand.coupled_pose(m, d, q, r["v"][k])
        if any(
            not allowed[i, j] and depth < 0.0
            for (i, j), depth in zip(d.contact.geom, d.contact.dist, strict=True)
        ):
            unexpected.append(k)
        pos = d.site_xpos[sites]
        pose = max(pose, float(np.linalg.norm(pos - r["p"][k], axis=1).max()))
        # Reconstruct both wrenches at their task sites from the actual loads
        # returned to the free knife COM and the five independent finger COMs.
        blade = r["w"][k, 0].astype(float)
        blade[3:] += np.cross(d.xipos[knife] - pos[0], blade[:3])
        applied = r["finger_wrench"][k]
        grip = applied.sum(0).astype(float)
        grip[3:] += np.cross(d.xipos[tips] - pos[1], applied[:, :3]).sum(0)
        edge, bevel, fingers = r["probe"][k]
        error = max(
            error,
            float(np.abs(blade - edge - bevel).max()),
            float(np.abs(grip - fingers).max()),
        )
        field = r["phi"][k, 0]
        if (field > previous).any() or not np.array_equal(r["phi"][k, 1], r["body"]):
            raise ValueError(f"Material grew or spare fruit changed at {k}")
        if np.array_equal(previous, field):
            continue
        active = field > 0
        cc, total = label(active)
        own = r["owner"][k, 0]
        ids = np.flatnonzero(r["mass"][k, 0] > 0.0)
        if (
            not np.array_equal(own >= 0, active)
            or total != len(ids)
            or total != r["counts"][k, 0, 1]
        ):
            raise ValueError(f"Field and ownership disagree at {k}")
        seen = set()
        for i in ids:
            groups = np.unique(cc[own == i])
            if len(groups) != 1 or int(groups[0]) in seen:
                raise ValueError(f"Disconnected piece at {k}")
            seen.add(int(groups[0]))
        if total != count:
            events.append(k)
            count = total
        previous = field
    field = r["body"] > 0
    xyz = r["origin"] + np.argwhere(field) * r["pitch"]
    owner = r["owner"][-1, 0][field]
    skin = owner[(1.0 - np.linalg.norm(xyz / R, axis=1)) * R.min() < 0.0016]
    core = owner[np.linalg.norm(xyz / [0.023, 0.023, 0.031], axis=1) < 1.0]
    peeled = float((skin != 0).mean())
    recovery = float((skin > 0).mean())
    retained = float((core == 0).mean())
    x = Rotation.from_quat(r["rot"][:, 0, 0]).as_matrix()[:, :, 0]
    yaw = np.rad2deg(np.unwrap(np.arctan2(x[:, 1], x[:, 0])))
    turns = yaw[events]
    geometry_result = geometry(r)
    work = r["work"]
    work_error = float(np.abs(work[:, :, 0] - work[:, :, 1]).max())
    mass = r["mass"].sum(2)
    loss = float((mass[0] - mass).max())
    contact = (r["fingertips"] > 0.25).sum(1) >= 2
    valid = bool(
        report["completion"][0]
        and not unexpected
        and not report["protection_stop"][0]
        and pose < 1.0e-5
        and error < 2.0e-5
        and work_error < 1.0e-4
        and (np.diff(work[:, :, 0], axis=0) >= 0).all()
        and work[-1, 0, 0] > 0.0
        and loss < 0.001
        and geometry_result["on_board"]
        and max(geometry_result["board_overlap_m"], geometry_result["mutual_overlap_m"])
        < 0.0025
        and report["blade_board_overlap_m"][0] < 0.00075
        and peeled >= 0.95
        and retained >= 0.97
        and recovery >= 0.76
        and len(events) == 7
        and (np.diff(turns) > 25.0).all()
        and turns[-1] - turns[0] > 269.0
        and contact[events].all()
        and not contact[-5:].any()
    )
    return dict(
        recorded_checks_pass=valid,
        lane=0,
        frame_count=n,
        split_frames=events,
        angle_at_cut_deg=turns.tolist(),
        first_plane=first_plane(r),
        peeled=peeled,
        recovered=recovery,
        retained=retained,
        finger_contact_at_splits=contact[events].tolist(),
        unexpected_frames=unexpected,
        tool_pose_error_m=pose,
        wrench_error=error,
        work_error_J=work_error,
        maximum_mass_loss_kg=loss,
        **geometry_result,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("record", type=Path)
    path = ap.parse_args().record
    result = audit(path)
    text = json.dumps(result, allow_nan=False, indent=2)
    (path / "audit.json").write_text(text + "\n")
    print(text)
    if not result["recorded_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
