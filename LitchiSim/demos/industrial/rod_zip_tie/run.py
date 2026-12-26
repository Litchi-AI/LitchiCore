"""Rod zip-tie demo entry point.

Usage:
    uv run python -m demos.industrial.rod_zip_tie.run --config configs/rod_zip_tie.yaml
    uv run python -m demos.industrial.rod_zip_tie.run --config configs/rod_zip_tie.yaml --no-render
"""

from litchisim.engine.runner import main
from demos.industrial.rod_zip_tie.scene import build


if __name__ == "__main__":
    main(build, demo_name="rod_zip_tie")
