"""Run the activity through the shared simulation runner."""

from pathlib import Path

from litchisim.engine.runner import main
from .scene import build


if __name__ == "__main__":
    main(
        build,
        demo_name="make-pop-up-toast",
        default_config=Path(__file__).resolve().parents[3] / "configs/make_pop_up_toast.yaml",
    )
