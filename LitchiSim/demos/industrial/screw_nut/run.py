"""Contact-driven Panda nut-threading demo entry point.

Usage:
    uv run python -m demos.industrial.screw_nut.run --config configs/screw_nut.yaml
    uv run python -m demos.industrial.screw_nut.run --config configs/screw_nut.yaml --no-render \\
        --duration 9.0 --record outputs/screw_nut.npz
"""
from litchisim.engine.runner import main
from demos.industrial.screw_nut.scene import build


if __name__ == "__main__":
    main(build, demo_name="screw_nut")
