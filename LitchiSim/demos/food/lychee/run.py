"""Open a lychee with two robot hands."""
from pathlib import Path
from litchisim.engine.runner import main
from .scene import build

if __name__ == "__main__":
    main(build, demo_name="lychee", default_config=Path(__file__).resolve().parents[3]/"configs/lychee.yaml")
