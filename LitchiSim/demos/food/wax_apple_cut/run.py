"""Run the wax-apple cutting demo."""

from demos.food.wax_apple_cut.scene import build
from litchisim.engine.runner import main


if __name__ == "__main__":
    main(build, demo_name="wax_apple_cut")
