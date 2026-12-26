"""Run glue two boards with the shared runner (as `litchisim run glue-two-boards`)."""

from pathlib import Path

from demos.industrial.glue_two_boards.scene import build
from litchisim.engine.runner import main


if __name__ == "__main__":
    main(build, demo_name="glue_two_boards",
         default_config=Path(__file__).resolve().parents[3] / "configs/glue_two_boards.yaml")
