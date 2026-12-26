"""Run launch a pullback car through the common simulation runner."""

from pathlib import Path

from litchisim.engine.runner import main

from .scene import build

if __name__ == "__main__":
    main(
        build,
        demo_name="launch-a-pullback-car",
        default_config=Path(__file__).resolve().parents[3]
        / "configs/launch_a_pullback_car.yaml",
    )
