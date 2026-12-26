"""Shovel-snow demo entry point.

Usage:
    litchisim run shovel-snow --headless
"""
from litchisim.engine.runner import main
from demos.household.shovel_snow.scene import build


if __name__ == "__main__":
    main(build, demo_name="shovel_snow")
