"""Run the wrap and solder offline reference with --headless --set sim.offline_reference=true."""

from pathlib import Path

from demos.industrial.wrap_and_solder_wire_leads.scene import build
from litchisim.engine.runner import main


if __name__ == "__main__":
    main(build, demo_name="wrap_and_solder_wire_leads",
         default_config=Path(__file__).resolve().parents[3] / "configs/wrap_and_solder_wire_leads.yaml")
