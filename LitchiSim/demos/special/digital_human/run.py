"""Unified runtime entry point for the digital-human demo."""
from pathlib import Path
from litchisim.engine.runner import main
from .scene import build

if __name__ == '__main__':
    main(build, default_config=Path(__file__).resolve().parents[3]/'configs/digital_human.yaml')
