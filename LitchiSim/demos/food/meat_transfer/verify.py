"""Independent checks on material connectivity, grip loads and bowl delivery."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

from demos.food.lime_slicing.surfaces import surfaces
from litchisim.engine.robot import panda_grasp as hand

from .model import BED, BOWL, FLOOR, RIM, SPAN, WALL, WIDTH, build
from .motion import FPS, HZ


def first_plane(r):
    split = np.flatnonzero(r["counts"][:, 0, 1] > r["counts"][0, 0, 1])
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


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dropped_blade_overlap(r):
    """Estimate the normal displacement needed to clear each severed piece.

    This check is specific to a dropped blade after the stock splits. A blade
    embedded in an unfinished cut can legitimately straddle a single piece.
    """
    split = np.flatnonzero((r["counts"][:, :, 1] > r["counts"][0, :, 1]).all(axis=1))
    peak = 0.0
    for k, parts in surfaces(r, split):
        t = r["tool"][k, 0]
        rot = Rotation.from_quat(t[3:]).as_matrix()
        for _, x, *_ in parts:
            local = (x - t[:3]) @ rot
            valid = (
                (abs(local[:, 1]) < SPAN * 0.5)
                & (local[:, 2] > 0.0)
                & (local[:, 2] < WIDTH)
            )
            if not valid.any():
                continue
            d, _, z = local[valid].T
            lower = -0.00008 - 0.00020 * z / WIDTH
            upper = 0.00008 + 0.00202 * np.minimum(1.0, z / 0.016)
            peak = max(peak, min((d - lower).max(), (upper - d).max()))
    return peak


def audit(path, expect="full"):
    report = json.loads((path / "episode.json").read_text())
    with np.load(path / "states.npz") as states:
        r = dict(states)
    m, _, _ = build(float(r["dt"]))
    d = mj.MjData(m)
    knife = m.body("cleaver").id
    allowed = hand.classify(m)
    permitted = {m.geom("steel").id, m.geom("block").id}
    n = len(r["q"])
    require(
        n == report["frames"] and len(r["trace"]) == n * HZ // FPS,
        "Incomplete trajectory",
    )
    require(all(np.isfinite(v).all() for v in r.values()), "Non-finite state")
    last = [5, 5]
    prev = np.stack([r["body"]] * 2) > 0.0
    events = []
    pose = load = moment = blade_depth = 0.0
    unknown = 0
    for k, q in enumerate(r["q"]):
        hand.coupled_pose(m, d, q, r["v"][k])
        pose = max(pose, np.linalg.norm(d.site_xpos - r["p"][k], axis=1).max())
        for c in d.contact:
            if c.dist >= 0.0 or allowed[tuple(c.geom)]:
                continue
            if set(c.geom) == permitted:
                blade_depth = max(blade_depth, -float(c.dist))
            else:
                unknown += 1
        w = r["probe"][k, 0] + r["probe"][k, 1]
        expected = w[3:] + np.cross(d.site_xpos[0] - d.xipos[knife], w[:3])
        load = max(
            load,
            np.linalg.norm(w[:3] - r["w"][k, 0, :3]),
            np.linalg.norm(r["probe"][k, 2, :3] - r["w"][k, 1:, :3].sum(0)),
        )
        moment = max(moment, np.linalg.norm(expected - r["w"][k, 0, 3:]))
        solid = r["phi"][k] > 0
        require(not (solid & ~prev).any(), "Material grew back")
        for a, mask in enumerate(solid):
            owner = r["owner"][k, a]
            require(np.array_equal(owner >= 0, mask), "Inconsistent occupancy")
            labels, count = label(mask)
            slots = np.flatnonzero(r["mass"][k, a] > 0)
            require(count == len(slots) == r["counts"][k, a, 1], "Disconnected mass")
            ids = np.unique(owner[mask])
            require(
                np.array_equal(ids, slots + a * r["mass"].shape[-1]),
                "Lost material identity",
            )
            for j in ids:
                require(np.unique(labels[owner == j]).size == 1, "Mixed fragments")
            if count != last[a]:
                events.append([k, a, count])
                last[a] = count
        prev = solid

    released = r["work"][-1, :, 0].sum()
    error = abs(r["work"][..., 0] - r["work"][..., 1]).max()
    ratio = r["mass"].sum((1, 2)) / r["mass"][0].sum()
    require(
        pose < 2.0e-5 and moment < 2.0e-5 and load < 2.0e-5,
        "Incorrect contact feedback",
    )
    require(
        error < 1.0e-5 and ratio.min() > 0.99 and ratio.max() < 1.0001,
        "Mass or work error",
    )
    require(
        np.max(
            np.abs(r["trace"][:, 0, :3] + r["trace"][:, 1, :3] - r["trace"][:, 3, :3])
        )
        < 2.0e-5,
        "Missing edge reaction",
    )

    # Require one simultaneous passage above the gap, independently
    # reconstructing each mesh against the measured blade and basin.
    edge = r["tool"][:, 0, :3]
    en_route = np.flatnonzero(
        (edge[:, 0] < -0.135)
        & (edge[:, 0] > -0.205)
        & (edge[:, 2] > 0.040)
        & (r["probe"][:, 1, 2] < -0.35)
    )
    span = None
    if len(en_route):
        k = int(en_route[0])
        _, parts = next(surfaces(r, [k]))
        rot = Rotation.from_quat(r["tool"][k, 0, 3:]).as_matrix()
        local = np.vstack([x for _, x, *_ in parts]) - edge[k]
        v = local @ rot
        span = [k, len(parts), v.min(0).tolist(), v.max(0).tolist()]
    _, end = next(surfaces(r, [n - 1]))
    inside = 0
    for _, x, *_ in end:
        z = x[:, 2] - FLOOR
        radial = np.linalg.norm(x[:, :2] - BOWL, axis=1)
        if (
            z.min() >= -0.001
            and z.max() < WALL
            and (radial - BED - (RIM - BED) * z / WALL).max() < 0.004
        ):
            inside += 1
    film = r.get("film")
    if film is not None:
        config = report["configuration"]
        require(film.shape == (n, 6) and np.min(film) >= 0.0, "Invalid wet traction")
        if config["tack"] == 0 and config["drag"] == 0:
            require(not film.any(), "Dry contact retained a film force")
        elif expect == "full":
            require(
                film[:, 2].max() > 0 and not film[-1, 2:4].any(),
                "Expected blade wetting and complete separation",
            )
            if config["drag"] > 0:
                require(film[:, 3].max() > 0, "Missing blade drag")
    release_checks = {}
    if expect == "full":
        require(
            report["completion"][0] and not unknown and blade_depth < 0.00075,
            "Illegal or incomplete episode",
        )
        require(
            last == [8, 8] and len(events) == 6 and inside == 16, "Incomplete transfer"
        )
        require(span is not None and span[1] == 16, "Missing carry")
        lo, hi = np.array(span[2:]) * 1000.0
        require(
            lo[0] > -2.0
            and hi[0] < 58.0
            and lo[1] > -SPAN * 500.0
            and hi[1] < SPAN * 500.0
            and lo[2] > -4.0
            and hi[2] < WIDTH * 1000.0 + 4.0,
            "Fragment outside blade",
        )
        require(
            np.min(r["hand_load"][:, 0]) > 1.0
            and np.linalg.norm(r["probe"][:, 2, :3], axis=1).max() > 0.05,
            "Lost handle or missing guide contact",
        )
        live = r["mass"][-5:] > 0
        require(
            (np.linalg.norm(r["vel"][-5:][live], axis=1) < 0.025).all()
            and (np.linalg.norm(r["spin"][-5:][live], axis=1) < 1.0).all(),
            "Unsettled portion",
        )
    elif expect == "partial":
        require(
            last == [5, 5] and released > 0.0 and not report["completion"][0],
            "Expected a partial cut",
        )
    elif expect == "intact":
        require(
            last == [5, 5] and released == 0.0 and report["protection_stop"][0],
            "Expected blunt loading",
        )
    elif expect == "single":
        require(last == [6, 6] and released > 0.0, "Expected two portions per strip")
    elif expect == "hold":
        require(
            span is not None and inside == 0 and not report["completion"][0],
            "Uncommanded drop",
        )
    elif expect == "release":
        # A knife can rest with the handle on the counter and the edge
        # pointing up. Measure separation at the grip using the final FK.
        gap = np.linalg.norm(d.geom("handle0_bar").xpos - d.body("palm0").xpos)
        overlap = dropped_blade_overlap(r)
        release_checks = {"final_grip_gap_m": gap, "peak_flank_overlap_m": overlap}
        require(last == [6, 6] and overlap < 0.004, "Dropped knife crossed a portion")
        require(
            report["release"]
            and not report["completion"][0]
            and r["hand_load"][-1, 0] < 0.1
            and r["hand_load"][-1, 2] < 0.1
            and gap > 0.075
            and edge[0, 2] - edge[:, 2].min() > 0.055,
            "Knife did not leave palm",
        )
    elif expect == "miss":
        require(inside < 16 and not report["completion"][0], "Unintended delivery")
    return {
        **release_checks,
        "film_peak_N": film.max(0).tolist() if film is not None else None,
        "events": events,
        "first_cut": first_plane(r),
        "minimum_mass_fraction": ratio.min(),
        "work_J": released,
        "work_error_J": error,
        "site_error_m": pose,
        "force_error_N": load,
        "moment_error_Nm": moment,
        "blade_depth_m": blade_depth,
        "unexpected_contacts": unknown,
        "carry": span,
        "inside": inside,
        "end_pieces": last,
        "completion": report["completion"][0],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument(
        "--expect",
        choices=["full", "single", "partial", "intact", "hold", "miss", "release"],
        default="full",
    )
    a = ap.parse_args()
    print(json.dumps(audit(a.path, a.expect), default=float, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
