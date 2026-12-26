"""Run the Franka/Sharpa scissors cutting task."""

from demos.industrial.scissors_cutting.scene import build
from litchisim.engine.runner import main


if __name__ == "__main__":
    main(build, demo_name="scissors_cutting")
