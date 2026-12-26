"""Bin-pick demo entry point.

Usage:
    uv run python -m demos.warehouse.der_bin_pick.run --config configs/der_bin_pick.yaml
    uv run python -m demos.warehouse.der_bin_pick.run --config configs/der_bin_pick.yaml --duration 1.0 --no-render
"""
from litchisim.engine.runner import main
from demos.warehouse.der_bin_pick.scene import build


if __name__ == "__main__":
    main(build, demo_name="der_bin_pick")
