"""Solve Newton physics and render the resulting skinned surface with OVRTX."""
from pathlib import Path
from litchisim.render.ovrtx.native_capture import main
from .scene import build

if __name__ == '__main__':
    main(build, Path(__file__).resolve().parents[3]/'configs/digital_human.yaml')
