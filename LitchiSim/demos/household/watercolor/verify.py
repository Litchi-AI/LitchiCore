"""Measure actual contact intervals, stored mass and optical coverage."""

import json
from pathlib import Path

import numpy as np

from .scene import ROSE, WELLS, M


def intervals(mask, hz):
    pairs = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return (pairs / hz).tolist()


def evaluate(d):
    if str(d.get("pattern", "swatch")) == "garden":
        return report(d)
    hz = int(d["film_hz"])
    phase = d["surface"]
    normal = d["loads"].sum(1)
    marks = intervals(phase == -1, hz)
    pixels = d["images"][-1] > 0.00010
    steps = d["qpos"][:, 65:68]
    grip = d["forces"][12:, :2].min()
    card = d["forces"][70:640, 2]
    t = d["frames"]
    deposits = []
    past = 0.0
    for _, b in marks:
        now = float(
            d["images"][np.searchsorted(t, b, side="left") - 1].sum()
            * d["dx"] ** 2
            * 1e6
        )
        deposits.append(round(now - past, 5))
        past = now
    return {
        "control": str(d["control"]),
        "pan": int(d["pan"]),
        "dip_s": intervals(phase >= 0, hz),
        "paper_s": marks,
        "peak_paper_n": round(float(np.max(normal[phase == -1], initial=0)), 5),
        "peak_pan_n": round(float(np.max(normal[phase >= 0], initial=0)), 5),
        "max_flex_mm": round(float(np.linalg.norm(d["bend"], axis=2).max() * 1000), 4),
        "min_opposed_n": round(float(grip), 4),
        "min_left_n": round(float(card.min()), 4),
        "other_hand_contact_n": round(float(d["forces"][:, 3].max()), 5),
        "stock_travel_mm": round(
            float(1000 * np.linalg.norm(steps - steps[0], axis=1).max()), 4
        ),
        "max_overlap_mm": round(float(d["depth"] * 1000), 4),
        "loaded_ul": round(float(d["water_m3"] * 1e9), 5),
        "pigment_mg": round(float(d["loaded_kg"] * 1e6), 6),
        "paper_mg": round(float(d["paper_kg"] * 1e6), 6),
        "deposits_mg": deposits,
        "remaining_mg": round(float(d["remaining_kg"] * 1e6), 6),
        "error_kg": float(d["mass_error_kg"]),
        "area_mm2": round(float(pixels.sum() * (d["dx"] * 1000) ** 2), 2),
    }


def check(d):
    m = evaluate(d)
    if str(d.get("pattern", "swatch")) == "garden":
        return verify_garden(d, m)
    control = m["control"]
    assert np.isfinite(d["qpos"]).all() and m["error_kg"] < 1e-14
    assert float(d["held_kg"].min()) >= -1e-13
    assert abs(float(d["loaded_kg"] - d["remaining_kg"] - d["paper_kg"])) < 1e-14
    density_mass = float(d["images"][-1].sum(dtype=np.float64) * d["dx"] ** 2)
    assert abs(density_mass - d["paper_kg"]) < 1e-14
    if m["paper_mg"] > 0:
        # Check the resolved intervals in air, including the lift between marks.
        for a, b in intervals(d["surface"] == -2, 1):
            assert np.ptp(d["held_kg"][int(a) : int(b)]) < 1e-14
    assert m["min_left_n"] > 0.1 and m["stock_travel_mm"] < 2.0
    assert d["images"].min() >= 0 and m["max_overlap_mm"] < 0.35
    if m["pan"] >= 0:
        select = d["surface"] == m["pan"]
        pts = d["pos"][select] - WELLS[m["pan"], :2] * M
        assert np.linalg.norm(pts[d["loads"][select] > 0], axis=1).max() <= 0.00825
    if control == "open":
        assert m["min_opposed_n"] == 0 and d["qpos"][-1, 60] < 0.012
    else:
        assert m["min_opposed_n"] > 0.25 and not m["other_hand_contact_n"]
        assert d["qpos"][-1, 60] > 0.075
    if control in ("open", "miss", "dry", "high"):
        assert not d["paper_kg"] and not m["area_mm2"]
        if control == "high":
            assert d["loaded_kg"] > 0 and not m["paper_s"]
        elif control == "miss":
            assert not m["dip_s"] and len(m["paper_s"]) == 2
        elif control == "dry":
            assert len(m["dip_s"]) == 1 and len(m["paper_s"]) == 2
    else:
        assert len(m["dip_s"]) == 1 and len(m["paper_s"]) == 2
        assert m["pan"] == (4 if control == "violet" else ROSE)
        assert m["dip_s"][0][1] < m["paper_s"][0][0]
        assert 0 < m["peak_paper_n"] < 0.45 and m["peak_pan_n"] > 0
        assert min(m["deposits_mg"]) > 0.001 and m["remaining_mg"] > 0
        assert m["area_mm2"] > 100 and 0 < m["max_flex_mm"] < 9
        assert (np.diff(d["images"], axis=0) >= -1e-8).all()
    return m


def report(d):
    wells = d["pans"]
    ledger = d["ledger"]
    n = len(wells) + 1

    def ul(a):
        return round(float(a) * 1e9, 5)

    def mg(a):
        return round(float(a) * 1e6, 6)

    force = d["forces"]
    end = np.flatnonzero(force[:, 2] > 0)
    paper = d["deposited"]
    return {
        "pattern": "garden",
        "control": str(d["control"]),
        "duration_s": len(force) / 100,
        "contacts": int((ledger[:, 0] == -1).sum()) if len(ledger) else 0,
        "exchanges": [
            {
                "surface": int(row[0]),
                "time_s": round(float(row[1] / d["film_hz"]), 3),
                "before_ul": ul(row[3]),
                "after_ul": ul(row[3 + n]),
                "mixture_mg": [mg(x) for x in row[4 + n :]],
            }
            for row in ledger
            if row[0] != -1
        ],
        "well_ids": wells.tolist(),
        "from_pans_ul": ul(d["extracted"].sum()),
        "stock_ul": ul(d["wet_stock"].sum()),
        "towel_ul": ul(d["wet_towel"].sum()),
        "in_brush_ul": ul(d["brush_volume"].sum()),
        "stock_mg": [mg(x) for x in paper.sum((1, 2))],
        "area_mm2": round(
            float((paper.sum(0) > 0.0001 * d["dx"] ** 2).sum() * (d["dx"] * 1000) ** 2),
            2,
        ),
        "error_m3": float(d["conservation"][0]),
        "error_kg": float(d["conservation"][1]),
        "min_grip_n": round(float(force[20:, :2].min()), 4),
        "left_off_s": float(end[-1] / 100) if len(end) else 0.0,
        "other_hand_contact_n": float(force[:, 3].max()),
        "overlap_mm": float(d["depth"] * 1000),
        "sheet_travel_mm": float(
            1000
            * np.linalg.norm(d["qpos"][:, 65:68] - d["qpos"][0, 65:68], axis=1).max()
        ),
    }


def verify_garden(d, m):
    from .wash import AIR, BLOT, BRUSH_LIMIT, CONCENTRATION, PAPER, events

    surface = d["surface"]
    case = m["control"]
    remaining = d["brush_mass"].sum((1, 2))
    deposited = d["deposited"].sum((1, 2))
    blotted = d["blotted"].sum((1, 2))
    assert m["error_m3"] < 1e-14 and m["error_kg"] < 1e-14
    assert np.isfinite(d["qpos"]).all() and np.isfinite(d["inventory"]).all()
    assert (
        abs(
            d["extracted"].sum()
            - d["wet_stock"].sum()
            - d["wet_towel"].sum()
            - d["brush_volume"].sum()
        )
        < 1e-14
    )
    np.testing.assert_allclose(
        d["extracted"] * CONCENTRATION,
        remaining + deposited + blotted,
        atol=1e-14,
        rtol=0,
    )
    np.testing.assert_allclose(
        d["inventory"][:, 0] * CONCENTRATION,
        d["inventory"][:, 1:].sum(1),
        atol=1e-14,
        rtol=0,
    )
    assert (
        d["inventory"].min() >= -1e-14
        and d["inventory"][:, 0].max() <= BRUSH_LIMIT + 1e-14
    )
    delta = np.diff(
        d["inventory"], axis=0, prepend=np.zeros((1, d["inventory"].shape[1]))
    )
    assert np.abs(delta[surface == AIR]).max(initial=0) < 1.0e-14
    assert delta[surface >= 0].min(initial=0.0) >= -1e-14
    assert delta[(surface == PAPER) | (surface == BLOT)].max(initial=0.0) <= 1e-14
    for pan, a, b in events(surface):
        if pan >= 0:
            p = d["pos"][a:b] - WELLS[pan, :2] * M
            assert np.linalg.norm(p[d["loads"][a:b] > 0], axis=1).max() < 0.00825
    for target, key in ((PAPER, "deposited"), (BLOT, "blotted")):
        grid = np.zeros_like(d[key])
        start = 0
        for step, kind, count in d["patches"]:
            assert surface[step] == kind
            if kind == target:
                part = slice(start, start + count)
                y, x = np.divmod(d["pixels"][part], grid.shape[-1])
                grid[:, y, x] += d["masses"][part].T
            start += count
        np.testing.assert_allclose(grid, d[key], rtol=0, atol=1e-16)
    assert m["overlap_mm"] < 0.4 and m["sheet_travel_mm"] < 2.0
    if case == "open":
        assert m["min_grip_n"] == 0 and d["qpos"][-1, 60] < 0.012
    else:
        assert m["min_grip_n"] > 0.2 and m["other_hand_contact_n"] == 0.0
        assert d["forces"][80:-105, 2].min() > 0.1 and not d["forces"][-1, 2]
    if case in ("open", "dry", "miss", "high") or d["pan_depth_m"] == 0:
        assert deposited.sum() == 0
        if case == "high":
            assert not np.any(surface == PAPER)
    else:
        assert deposited.sum() > 0.0
        if case == "no-reload":
            assert len(d["pans"]) == 1
        else:
            assert m["well_ids"] == [4, 6, 8, 23, 28] and deposited.min() > 0.0
        if case == "no-blot":
            assert not blotted.sum()
        if case == "default":
            assert blotted.sum() > 0 and m["contacts"] == 26
            assert len([key for key, _, _ in events(surface) if key == BLOT]) == 2
            assert m["exchanges"][1]["mixture_mg"][-1] > 0
    return m


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        with np.load(Path(arg) / "record.npz", allow_pickle=False) as record:
            print(json.dumps(check(dict(record)), indent=2))
