from pathlib import Path

from litchisim.engine.runner import main
from .scene import build

if __name__ == "__main__":
    main(
        build,
        demo_name="refill-a-soap-bottle",
        default_config=Path(__file__).resolve().parents[3] / "configs/refill_a_soap_bottle.yaml",
    )
