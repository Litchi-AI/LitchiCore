"""Run the activity with the shared simulation runner."""
from pathlib import Path

from litchisim.engine.runner import main
from .scene import build


if __name__ == "__main__":
    main(build, demo_name="flip-a-pancake",
         default_config=Path(__file__).resolve().parents[3] / "configs/flip_a_pancake.yaml")
