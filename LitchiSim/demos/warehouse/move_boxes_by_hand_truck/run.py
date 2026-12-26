"""Run the task through the shared runner."""
from pathlib import Path

from litchisim.engine.runner import main
from .scene import build


if __name__ == "__main__":
    main(build, demo_name="move-boxes-by-hand-truck",
         default_config=Path(__file__).resolve().parents[3] / "configs/move_boxes_by_hand_truck.yaml")
