from pathlib import Path

from litchisim.engine.runner import main

from .scene import build

if __name__ == "__main__":
    main(
        build,
        "plastic-bag",
        default_config=Path(__file__).resolve().parents[3] / "configs/plastic_bag.yaml",
    )
