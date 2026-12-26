"""Run the knife-shaved noodle scene."""

from pathlib import Path

from litchisim.engine.runner import main

from .scene import build


DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / 'configs/noodle_shaving.yaml'

if __name__ == '__main__':
    main(build, demo_name='noodle-shaving', default_config=DEFAULT_CONFIG)
