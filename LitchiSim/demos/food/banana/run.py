"""Run the native fiber-reinforced banana peeling task."""
from pathlib import Path
from litchisim.engine.runner import main
from .scene import build

if __name__ == "__main__":
    main(build, demo_name="banana", default_config=Path(__file__).resolve().parents[3]/"configs/banana.yaml")
