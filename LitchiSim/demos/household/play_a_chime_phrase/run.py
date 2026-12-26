"""Run the measured trajectory through the shared runner."""

from pathlib import Path
from litchisim.engine.runner import main
from .scene import build

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[3] / "configs/play_a_chime_phrase.yaml"
)

if __name__ == "__main__":
    main(build, demo_name="play-a-chime-phrase", default_config=DEFAULT_CONFIG)
