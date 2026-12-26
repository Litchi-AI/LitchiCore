"""Run tote braking with the shared demo runner."""
from pathlib import Path

from litchisim.engine.runner import main
from .scene import build


if __name__ == "__main__":
    main(build, demo_name="tote-braking",
         default_config=Path(__file__).resolve().parents[3] / "configs/tote_braking.yaml")
