"""Check the robot plan without physics: IK reach, joint margins and speeds, the pinch geometry and the clearances.

    python -m demos.household.pick_up_a_sheet_of_paper.tools.plan_check [--set key=value ...]

The pinch is planned at ``shot.pinch.nominal_edge_y``; a full run re-plans it from the simulated sheet.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]


def main(argv=None) -> int:
    from litchisim.engine.runner import _parse_scalar, _set_nested

    from ..motion import Motion

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "pick_up_a_sheet_of_paper.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[])
    args = p.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for item in args.overrides:
        key, value = item.split("=", 1)
        _set_nested(cfg, key.strip(), _parse_scalar(value.strip()))
    m = Motion(cfg)
    print(json.dumps(dict(m.report(), clearance_mm=m.clearance()), indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
