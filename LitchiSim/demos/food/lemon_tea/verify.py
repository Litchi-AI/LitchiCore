"""Independently audit a complete reference recording on the host."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .motion import (
    FPS,
    GLASS,
    HEIGHT,
    HZ,
    PAPER,
    PAPER_BASE,
    PAPER_HEIGHT,
    PAPER_RADIUS,
    RADIUS,
)


def require(test, message):
    if not bool(np.all(test)):
        raise ValueError(message)


def audit(path):
    path = Path(path)
    report = json.loads((path / "episode.json").read_text())
    with np.load(path / "states.npz") as src:
        r = {k: src[k] for k in src.files}
    with np.load(path / "metrics.npz") as src:
        metrics = {k: src[k] for k in src.files}
    require(
        all(np.isfinite(a).all() for a in (*r.values(), *metrics.values())),
        "Non-finite record",
    )
    require(metrics["success"][-1], "One or more parallel episodes failed")
    require(
        (metrics["pieces"][-1] >= 4)
        & (metrics["inside"].max(axis=0) == metrics["pieces"][-1]),
        "Fruit was not loaded",
    )
    require(
        metrics["inside"] + metrics["in_paper"] + metrics["outside"]
        == metrics["pieces"],
        "Unaccounted fruit",
    )
    require(
        r["tick"] == np.arange(1, len(r["tick"]) + 1) * (HZ // FPS),
        "Discontinuous rollout",
    )
    require(r["diag"][:, 7] == 0.0, "Unstable dynamics")
    limits = np.tile([2.175] * 4 + [2.61] * 3, 2)
    require(
        abs(np.diff(r["q"][:, :14], axis=0)) * FPS <= limits + 0.001,
        "Joint speed exceeded",
    )
    require(
        np.linalg.norm(np.diff(r["tool"][:, :, :3], axis=0), axis=2) < 0.04,
        "Implausible tool jump",
    )

    def first(mask, name):
        matches = np.flatnonzero(mask)
        require(len(matches) > 0, f"Missing {name}")
        return int(matches[0])

    mass = r["mass"][:, 0]
    alive = mass > 0.0
    count = alive.sum(axis=1)
    require(
        count[0] == 1 and count[-1] == 4, "Expected one lemon split into four pieces"
    )
    require(
        r["counts"][-1, 0, 1] == 4 and r["work"][-1, 0, 0] > 0.01,
        "Missing fracture work",
    )
    require(r["counts"][-1, 1, 0] == 0, "Spare lemon hit")
    labels = np.unique(r["owner"][-1, 0])
    require(
        np.array_equal(labels[labels >= 0], np.flatnonzero(alive[-1])),
        "Incorrect component labels",
    )
    tool = r["tool"]
    glass = tool[:, 1, :3]
    axis = Rotation.from_quat(tool[:, 1, 3:]).as_matrix()[:, :, 2]
    offset = r["pos"][:, 0] - glass[:, None]
    z = (offset * axis[:, None]).sum(2)
    rho = np.linalg.norm(offset - z[:, :, None] * axis[:, None], axis=2)
    inside = alive & (z > 0.0) & (z < HEIGHT) & (rho < RADIUS)
    carried = alive & (r["pos"][:, 0, :, 2] > 0.10)
    cut = first(count == 4, "slicing")
    lift = first((carried.sum(1) == 4) & (r["held"][:, 0] == 1), "loaded blade")
    drop = first((inside.sum(1) == 4) & (r["held"][:, 1] == 0), "loading the glass")
    p = r["pos"][:, 0] - PAPER
    h = p[:, :, 2]
    radius = PAPER_BASE + h * (PAPER_RADIUS - PAPER_BASE) / PAPER_HEIGHT
    received = (
        alive
        & (h > 0)
        & (h < PAPER_HEIGHT)
        & (np.linalg.norm(p[:, :, :2], axis=2) < radius)
    )
    require(inside.sum(1) == metrics["inside"][:, 0], "Glass occupancy mismatch")
    require(received.sum(1) == metrics["in_paper"][:, 0], "Paper occupancy mismatch")
    # A centre can leave or enter through the open end only. Use the
    # two frames bracketing the crossing, including a partial re-entry.
    for occupied, axial, rim in ((inside, z, HEIGHT), (received, h, PAPER_HEIGHT)):
        crossing = occupied[drop:-1] != occupied[drop + 1 :]
        require(
            np.maximum(axial[drop:-1], axial[drop + 1 :])[crossing] >= rim,
            "Fruit crossed a vessel wall or base",
        )
    require(
        np.linalg.norm(glass[-1] - GLASS) < 0.012 and axis[-1, 2] > 0.99,
        "Glass not returned",
    )
    require(r["held"][-1] == 0, "Tools still held")
    pressure = r["sample"][:, 13]
    hits = np.flatnonzero(pressure > 2.0)
    require(len(hits) > 0, "No physical press load")
    strokes = np.split(hits, np.where(np.diff(hits) > round(0.25 * FPS))[0] + 1)
    require(len(strokes) >= 3, "Too few loaded strokes")
    require(r["held"][hits, 1:] == 1, "One hand released during compression")
    liquid = r["liquid"].astype("d") * 1e6
    # Independently integrate the wetted frustum, including displaced liquid.
    level = r["liquid"][:, 4].astype("d")
    top = PAPER_BASE + level * (PAPER_RADIUS - PAPER_BASE) / PAPER_HEIGHT
    filled = np.pi * level * (PAPER_BASE**2 + PAPER_BASE * top + top**2) / 3.0
    displaced = r["sample"][:, 17]
    require(
        abs(filled - r["liquid"][:, 6] - displaced) < 2.0e-9,
        "Paper cup fill and displaced volume disagree",
    )
    tap = first(liquid[:, 9] > 1.0, "tap flow")
    pour = first(liquid[:, 11] > 1.0, "pour")
    served = first(liquid[:, 6] > 175.0, "serving")
    require(
        cut < lift < drop < hits[0] <= hits[-1] < tap < pour < served,
        "Unexpected operation order",
    )
    require(
        r["sample"][tap, 12] > 0.01 and r["held"][tap, 1] == 0,
        "Missing release and valve motion",
    )
    require(liquid[tap - 1, 8] > 1.0 and liquid[-1, 13] > 0.7, "No juice transferred")
    require(
        liquid[-1, 7] < 8.0 and liquid[-1, 10] < 0.01,
        "Large spill or uncollected stream",
    )
    error = np.abs(
        liquid[:, 8]
        + liquid[:, 9]
        - liquid[:, 5]
        - liquid[:, 6]
        - liquid[:, 7]
        - liquid[:, 10]
    )
    require(error.max() < 0.002, "Fluid imbalance")
    remaining = mass.sum(1) * 1e3 + liquid[:, 8]
    require(np.ptp(remaining[lift:]) < 0.005, "Fruit-to-liquid mass imbalance")
    require(abs(remaining[-1] - remaining[0]) < 0.3, "Excess fracture loss")
    return dict(
        worlds=report["worlds"],
        all_passed=True,
        segments_s={
            name: round((t + 1) / FPS, 2)
            for name, t in zip(
                ("cut", "lift", "loaded", "press", "fill", "pour", "served"),
                (cut, lift, drop, hits[0], tap, pour, served),
                strict=True,
            )
        },
        strokes=len(strokes),
        fruit_centres=dict(
            glass=int(inside[-1].sum()),
            paper=int(received[-1].sum()),
            outside=int((alive[-1] & ~(inside[-1] | received[-1])).sum()),
        ),
        served_ml=float(liquid[-1, 6]),
        fruit_error_mg=float(1e3 * np.ptp(remaining[lift:])),
        fluid_error_ml=float(error.max()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(json.dumps(audit(parser.parse_args().path), indent=2))


if __name__ == "__main__":
    main()
