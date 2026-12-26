"""Open and close the faucet with the shared simulation runner."""

from pathlib import Path

from litchisim.engine.runner import main

from .scene import build

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[3] / "configs/run_and_shut_a_faucet.yaml"
)

if __name__ == "__main__":
    main(build, demo_name="run-and-shut-a-faucet", default_config=DEFAULT_CONFIG)
