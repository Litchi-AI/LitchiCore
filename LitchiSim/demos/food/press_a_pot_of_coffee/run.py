"""Run the activity through the shared simulation runner."""

from pathlib import Path

from litchisim.engine.runner import main
from .scene import build


if __name__ == "__main__":
    main(
        build,
        demo_name="press-a-pot-of-coffee",
        default_config=Path(__file__).resolve().parents[3] / "configs/press_a_pot_of_coffee.yaml",
    )
