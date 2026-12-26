"""Bending calibration of the sheet (sheet.py) against the heavy elastica.

    python -m demos.household.pick_up_a_sheet_of_paper.tools.cantilever --out DIR [--set paper.hinge_scale=1.3]

The full A4 sheet clamped flat on the desk (its desk-side vertices fixed), 10 cm overhanging past the desk's edge and
settled 3 s under gravity with air drag, bending in the cross (``cd``) and the machine (``md``) direction: the free
edge's mean drop and tip angle against the inextensible heavy elastica D theta' = M, M' = -w (L - s) cos theta
(w = rho_A g). Writes ``cantilever.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[4]
OVERHANG_M = 0.10


def elastica(D: float, w: float, L: float) -> tuple[float, float]:
    """Tip drop (m) and tip angle (deg) of a clamped heavy cantilever of bending stiffness D per width."""
    from scipy.integrate import solve_bvp

    s = np.linspace(0.0, L, 200)

    def rhs(s, y):
        return np.vstack([y[1] / D, -w * (L - s) * np.cos(y[0])])

    sol = solve_bvp(rhs, lambda a, b: np.array([a[0], b[1]]), s, np.zeros((2, len(s))))
    theta = sol.sol(s)[0]
    return float(np.trapezoid(np.sin(theta), s)), float(np.degrees(theta[-1]))


def run_case(spec, axis: str, overhang: float = OVERHANG_M, seconds: float = 3.0) -> dict:
    import warp as wp

    from ..sheet import PaperSim, Placement, sheet_mesh

    uv, _ = sheet_mesh(spec)
    half = 0.5 * (spec.length_m if axis == "md" else spec.width_m)
    k = 0 if axis == "md" else 1
    # the desk ends at y = 0; the sheet's bending axis runs along +y, its far edge overhangs
    yaw = np.pi / 2 if axis == "md" else 0.0
    placement = Placement(centre=(0.0, overhang - half), yaw=yaw)
    fixed = placement.world(uv, 0.0)[:, 1] < -1e-6
    sim = PaperSim(spec, placement, dict(x0=-0.4, x1=0.4, y0=-0.5, y1=0.0), fixed=fixed)
    for _ in range(int(seconds * spec.fps)):
        sim.step()
    wp.synchronize()
    q = sim.positions()
    tip = np.abs(uv[:, k] - half) < 1e-6
    drop = float(spec.contact_radius_m - q[tip, 2].mean())
    # tip angle from the last two rows along the bending direction
    step = spec.cell_m
    near = np.abs(uv[:, k] - (half - step)) < 0.5 * step
    dz = q[near, 2].mean() - q[tip, 2].mean()
    dy = q[tip, 1].mean() - q[near, 1].mean()
    D = spec.bending_md_n_m if axis == "md" else spec.bending_cd_n_m
    d, a = elastica(D, spec.areal_density_kg_m2 * 9.81, overhang)
    return dict(axis=axis, overhang_m=overhang, drop_m=round(drop, 4),
                tip_angle_deg=round(float(np.degrees(np.arctan2(dz, dy))), 1),
                elastica_drop_m=round(d, 4), elastica_tip_deg=round(a, 1), ratio=round(drop / d, 3),
                stretch=[round(x, 5) for x in sim.strain(q)], model=sim.info)


def main(argv=None) -> int:
    import warp as wp

    from ..sheet import PaperSpec
    from litchisim.engine.runner import _parse_scalar, _set_nested

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "pick_up_a_sheet_of_paper.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[])
    args = p.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for item in args.overrides:
        key, value = item.split("=", 1)
        _set_nested(cfg, key.strip(), _parse_scalar(value.strip()))
    wp.init()
    spec = PaperSpec.from_config(cfg)
    results = []
    for axis in ("cd", "md"):
        r = run_case(spec, axis)
        print(axis, r, flush=True)
        results.append(r)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cantilever.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
