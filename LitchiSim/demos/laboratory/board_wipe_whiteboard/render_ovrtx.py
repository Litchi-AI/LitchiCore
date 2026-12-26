"""Render the board_wipe_whiteboard demo with OVRTX."""

from pathlib import Path

from .._board_wipe.render_ovrtx import main
from .scene import build


if __name__ == "__main__":
    main(build, Path(__file__).resolve().parents[3] / "configs/board_wipe_whiteboard.yaml")
