"""Offline geometry and load audit for a successful padlock recording."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.panda_grasp import coupled_pose

from .handheld import DURATION
from .keyway import ENTRY, PIN_PITCH, TIP, profile
from .model import BORE, PITCH, THICK, TOE_DEPTH, TOP, WIRE, build
from .motion import FRAMES, SECONDS
from .station import types


def aperture(q):
    """Check both faces against the eight flats, including cylinder tilt."""
    inv = Rotation.from_quat(q[:, [62, 63, 64, 61]]).inv()
    a = inv.apply(-q[:, 58:61])
    z = inv.apply([0.0, 0.0, 1.0])
    if np.any(z[:, 2] < 0.82):
        raise ValueError("Strip overturned")
    height = -a[:, 2] / z[:, 2]
    xy = (a + z * height[:, None])[:, :2]
    slope = z[:, :2] / z[:, 2:]
    angles = np.arange(8) * np.pi / 4.0
    normals = np.array([np.cos(angles), np.sin(angles)])
    projection = slope @ normals
    support = THICK * 0.5 * np.abs(projection) + WIRE * np.sqrt(1.0 + projection**2)
    radial = BORE - ((xy - [PITCH, 0.0]) @ normals + support).max(axis=1)
    above = q[:, 57] + TOP - 0.018 - (height + THICK * 0.5 / z[:, 2])
    return xy, height, radial, above


def check_key(record, dt):
    """Re-sample the milled profile at the start of each recorded substep."""
    q, v = record["q"], record["v"]
    x, h, sensitivity = profile().T
    # MuJoCo updates velocity before integrating these two scalar joints.
    station = PIN_PITCH * np.arange(5)
    distance = (q[:, 55] - dt * v[:, 55])[:, None] + station
    expected = np.interp(distance, x, h) - record["cut_error"][:, None] * np.interp(
        distance, x, sensitivity
    )
    mismatch = np.abs(expected - np.interp(station, x, h)).max(1)
    if (
        np.max(np.abs(record["pins"] - expected)) > 1.0e-6
        or np.max(np.abs(record["feedback"][:, 0] - mismatch)) > 1.0e-6
    ):
        raise ValueError("Recorded pins do not follow the blade profile")
    pinch = record["load"][:, 1:3].min(1) > 0.5
    start = np.flatnonzero(pinch & (q[:, 55] < -0.015))
    seated = np.flatnonzero(pinch & (q[:, 55] > -0.0003) & (mismatch < 0.000125))
    if not start.size or not seated.size or seated[0] <= start[0]:
        raise ValueError("No loaded insertion to the shear line")
    begin, end = start[0], seated[0]
    if not pinch[begin : end + 1].all():
        raise ValueError("Lost the pinch during insertion")
    return float(q[end, 55] - q[begin, 55])


def replay(m, q, v, loads, bench=True):
    d = mj.MjData(m)
    classes = types(m, bench)
    min_distance = 0.01
    pairs = []
    for prefix in ("skin_l_", "skin_r_"):
        digits = [
            (i, m.geom(i).name.split("_")[2])
            for i in range(m.ngeom)
            if m.geom(i).name.startswith(prefix)
        ]
        pairs.extend((i, j) for (i, a), (j, b) in combinations(digits, 2) if a != b)
    for k, (row, speed) in enumerate(zip(q, v, strict=True)):
        coupled_pose(m, d, row, speed)
        for i, j in pairs:
            min_distance = min(min_distance, mj.mj_geomDistance(m, d, i, j, 0.01, None))
        present = {int(classes[tuple(c.geom)]) for c in d.contact if c.dist < 0.0}
        if 0 in present or loads[k, 0] > 0.1:
            raise ValueError(f"Unexpected contact at frame {k}")
        # A float32 pose reconstructed in double precision may lie a few
        # nanometres outside tangency. Check the actual gap for missing pairs.
        for code in set(np.flatnonzero(loads[k] > 0.1)) - present:
            candidates = np.argwhere(np.triu(classes == code, 1))
            if not any(
                mj.mj_geomDistance(m, d, i, j, 1.0e-5, None) <= 1.0e-7
                for i, j in candidates
            ):
                raise ValueError(f"Missing force path {code} at frame {k}")
    return min_distance


def skin_offsets(m, art, q, v):
    """Compare rendered Wuji surfaces to each grasped face in the replay."""
    import trimesh

    probes = {}
    for finger in (
        "l_thumb",
        "l_index_finger",
        "r_thumb",
        "r_index_finger",
        "r_middle_finger",
    ):
        links = []
        for suffix in ("_distal", "_tip_sensor_frame"):
            name = finger + suffix
            links.append(
                (
                    m.body(name).id,
                    trimesh.load_mesh(art[name]).vertices.view(np.ndarray),
                )
            )
        target = m.geom("bow" if finger.startswith("l_") else "case")
        probes[finger] = target, links
    d = mj.MjData(m)
    worst = dict.fromkeys(probes, 0.0)
    for row, speed in zip(q, v, strict=True):
        coupled_pose(m, d, row, speed)
        for finger, (geom, meshes) in probes.items():
            # Signed distance to the most limiting box plane at each vertex.
            gap = np.inf
            rot = d.geom_xmat[geom.id].reshape(3, 3)
            for b, vertices in meshes:
                world = vertices @ d.xmat[b].reshape(3, 3).T + d.xpos[b]
                local = (world - d.geom_xpos[geom.id]) @ rot
                gap = min(gap, float((np.abs(local) - geom.size).max(1).min()))
            worst[finger] = max(worst[finger], abs(gap) * 1000.0)
    return worst


def verify_unmounted(m, art, record):
    q, v, loads = (record[k] for k in ("q", "v", "load"))
    if len(q) != round(DURATION * FRAMES) or not all(
        np.isfinite(record[k]).all() for k in record
    ):
        raise ValueError("Incomplete or non-finite samples")
    for name in ("lock", "free_key"):
        if m.joint(name).type[0] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError(f"{name} is not free")
    # The bore must open through the short end opposite the rising shackle.
    body = m.geom("case")
    plug_body = m.body("plug")
    mount = Rotation.from_quat(np.roll(plug_body.quat, -1))
    entry = plug_body.pos + mount.apply([0.0, ENTRY, 0.0])
    bottom = body.pos - [0, 0, body.size[2]]
    normal = mount.apply([0, 1, 0])
    if (
        not np.allclose(normal, m.joint("lift").axis, atol=1e-7)
        or not np.allclose(entry[:2], bottom[:2], atol=1e-7)
        or not 0 < bottom[2] - entry[2] < 0.003
    ):
        raise ValueError("Keyway is not centered on the bottom plate")
    if m.neq or m.nu != 54 or m.actuator_trnid[:, 0].max() >= 54:
        raise ValueError("Passivity violation")
    gap = replay(m, q, v, loads, False)
    if gap < 0.0:
        raise ValueError(f"Digits intersect by {-1000.0 * gap} mm")
    # Reconstruct keyway coordinates from the independent floating poses
    # at the beginning of each 1 ms contact solve, in double precision.
    prev = q.astype(np.float64)
    for row, speed in zip(prev, v, strict=True):
        mj.mj_integratePos(m, row, speed.astype(np.float64), -m.opt.timestep)
    case = Rotation.from_quat(prev[:, [58, 59, 60, 57]])
    center = prev[:, 54:57] + case.apply(m.geom("case").pos)
    plug = case * mount * Rotation.from_euler("y", -prev[:, 61:62])
    key = Rotation.from_quat(prev[:, [68, 69, 70, 67]])
    xyz = (
        prev[:, 64:67]
        + key.apply([0.0, TIP, 0.0])
        - prev[:, 54:57]
        - case.apply(m.body("plug").pos)
    )
    local = plug.inv().apply(xyz)
    relative = plug.inv() * key
    depth = local[:, 1] - TIP
    inside = (
        (np.abs(local[:, 0]) < 0.0013)
        & (np.abs(local[:, 2]) < 0.0015)
        & (relative.as_matrix()[:, 2, 2] > 0.94)
        & (relative.as_matrix()[:, 1, 1] > 0.99)
        & (depth < 0.0008)
    )
    station = PIN_PITCH * np.arange(5)
    sample = np.where(inside, depth, -0.030)[:, None] + station
    x, h, w = profile().T
    heights = np.interp(sample, x, h) - record["cut_error"][:, None] * np.interp(
        sample, x, w
    )
    mismatch = np.abs(heights - np.interp(station, x, h)).max(1)
    if (
        np.max(np.abs(heights - record["pins"])) > 1e-6
        or np.max(np.abs(mismatch - record["feedback"][:, 0])) > 1e-6
    ):
        raise ValueError("Tumbler mismatch")
    pinch = (loads[:, 1:3].min(1) > 0.5) & (loads[:, 4:6].min(1) > 1.0)
    seated = (np.abs(depth) < 0.0003) & (mismatch < 0.000126)
    stages = [
        pinch & (depth < -0.060) & (q[:, 63] < 0.0008) & (loads[:, 7] > 0.25),
        pinch & (depth > -0.017) & (depth < -0.002) & (q[:, 56] > 0.14),
        pinch & seated & (loads[:, 3] > 0.1),
        pinch & seated & (q[:, 61] > 0.22) & (q[:, 62] > 0.0025) & (loads[:, 6] > 0.1),
        pinch & (q[:, 63] - TOE_DEPTH > 0.010),
        pinch & (depth < -0.028) & (np.abs(q[:, 61]) < 0.085),
        pinch & record["released"] & record["clear"] & record["settled"],
    ]
    frames = []
    for i, stage in enumerate(stages):
        begin = frames[-1] + 1 if frames else 0
        found = np.flatnonzero(stage[begin:])
        if not len(found):
            raise ValueError(f"Missing free stage {i + 1}")
        frames.append(int(found[0] + begin))
    if (
        not pinch.all()
        or not stages[-1][-5:].all()
        or not record["legal"].all()
        or not record["success"][-1]
    ):
        raise ValueError("Incomplete free release")
    if (
        q[:, 56].min() < 0.07
        or q[:, 66].min() < 0.10
        or center[frames[2], 2] - center[0, 2] < 0.045
    ):
        raise ValueError(
            "The two objects must remain in free space and the lock must move"
        )
    offsets = skin_offsets(m, art, q, v)
    if max(offsets.values()) > 0.4:
        raise ValueError(
            f"Fingertip surfaces diverged from their grasped faces in mm {offsets}"
        )
    return {
        "body_width_depth_height_mm": (body.size * 2000).round(4).tolist(),
        "plug_proud_mm": float((bottom[2] - entry[2]) * 1000),
        "seated_radial_error_mm": float(
            np.linalg.norm(local[frames[2], [0, 2]]) * 1000
        ),
        "peak_skin_offset_mm": offsets,
        "first_sample": frames,
        "min_pinch_N": loads[:, 1:3].min(0).tolist(),
        "min_brace_N": loads[:, 4:6].min(0).tolist(),
        "finger_clearance_mm": float(gap * 1000.0),
        "initial_tip_gap_mm": float((ENTRY - TIP - depth[0]) * 1000.0),
        "pinched_stroke_mm": float((depth.max() - ENTRY + TIP) * 1000.0),
        "case_rise_mm": float((center[frames[2], 2] - center[0, 2]) * 1000.0),
        "max_turn_deg": float(np.degrees(q[:, 61]).max()),
        "max_lift_mm": float(q[:, 63].max() * 1000.0),
        "max_throw_mm": float(q[:, 62].max() * 1000.0),
        "final_tip_gap_mm": float((ENTRY - TIP - depth[-1]) * 1000.0),
        "toe_gap_mm": float(record["through"][-1, 4] * 1000.0),
    }


def verify(path):
    with np.load(path / "states.npz", allow_pickle=False) as record:
        if record["q"].shape[1] not in (65, 71):
            raise ValueError("Expected a compact lock or bench transfer recording")
        bench = record["q"].shape[1] == 65
        m, (_, art), _ = build(bench=bench)
        if not bench:
            return verify_unmounted(m, art, record)
        q, v, loads = (record[k] for k in ("q", "v", "load"))
        if len(q) != round(FRAMES * SECONDS) or not all(
            np.isfinite(record[k]).all() for k in record
        ):
            raise ValueError("Incomplete or non-finite samples")
        legal = record["legal"].all()
        passed = record["success"][-1]
        events = record["events"][-1]
        stroke = check_key(record, m.opt.timestep)
    gap = replay(m, q, v, loads)
    xy, h, radial, above = aperture(q)
    centred = np.linalg.norm(xy - [PITCH, 0.0], axis=1)
    middle = (radial > -0.0006) & (h > TOP + 0.004) & (h < TOP + 0.040)
    crossing = (xy[:, 0] > BORE - WIRE + 0.0001) & (
        xy[:, 0] < PITCH - BORE + WIRE - 0.0001
    )
    locked = (q[:, 57] < 0.0008) & (q[:, 56] < 0.0009) & (loads[:, 7] > 0.25)
    stages = [
        (loads[:, 1:3].min(1) > 0.5)
        & (q[:, 55] > -0.0003)
        & (np.linalg.norm(xy, axis=1) < 0.005),
        (loads[:, 6] > 0.1) & (q[:, 54] > 0.22) & (q[:, 56] > 0.0025),
        crossing & (above > 0.004) & (loads[:, 4] > 3.0),
        (centred < 0.0025) & (q[:, 57] > 0.047),
        (loads[:, 3] > 1.0) & (q[:, 57] < 0.006) & middle,
        locked & middle & (loads[:, 3] < 0.15),
        locked
        & middle
        & (loads[:, 8] > 2.0)
        & (loads[:, 4] > 3.0)
        & (loads[:, 5] > 3.0)
        & (centred > 0.004),
        locked & middle & (loads[:, 1:6].sum(1) < 0.05) & (loads[:, 10] < 0.05),
    ]
    frames = []
    for i, mask in enumerate(stages):
        start = frames[-1] + 1 if frames else 0
        valid = np.flatnonzero(mask[start:])
        if not len(valid):
            raise ValueError(f"Missing stage {i + 1}")
        frames.append(int(valid[0]) + start)
    if not (above[crossing] > 0.003).all() or gap < 0.0:
        raise ValueError("Interference during transfer")
    if not (passed and legal and (events[:8] > 0.0).all() and stages[-1][-5:].all()):
        raise ValueError("Incomplete proof or release")
    return {
        "first_sample": frames,
        "pinched_stroke_mm": stroke * 1000.0,
        "finger_clearance_mm": gap * 1000.0,
        "crossing_clearance_mm": float(above[crossing].min() * 1000.0),
        "max_turn_deg": float(np.degrees(q[:, 54]).max()),
        "final_pawl_N": float(loads[-1, 7]),
        "final_mid_bore_mm": float(centred[-1] * 1000.0),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    print(json.dumps(verify(p.parse_args().path), indent=2))


if __name__ == "__main__":
    main()
