"""Run the measured trajectory through the shared runner."""

from pathlib import Path
from litchisim.engine.runner import main
from .scene import build

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs/hang_a_hand_towel.yaml"

if __name__ == "__main__":
    main(build, demo_name="hang-a-hand-towel", default_config=DEFAULT_CONFIG)
