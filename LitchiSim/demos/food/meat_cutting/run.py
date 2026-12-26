"""Run the native meat-cutting scene."""

from pathlib import Path

from litchisim.engine.runner import main

from .scene import build

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / 'configs/meat_cutting.yaml'

if __name__ == '__main__':
    main(build, demo_name='meat-cutting', default_config=DEFAULT_CONFIG)
