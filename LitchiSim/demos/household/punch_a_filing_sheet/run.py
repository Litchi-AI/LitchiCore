from pathlib import Path

from litchisim.engine.runner import main
from .scene import build

if __name__ == "__main__":
    main(
        build,
        demo_name="punch-a-filing-sheet",
        default_config=Path(__file__).resolve().parents[3] / "configs/punch_a_filing_sheet.yaml",
    )
