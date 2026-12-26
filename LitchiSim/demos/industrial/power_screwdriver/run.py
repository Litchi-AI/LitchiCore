"""Twist a free flat-blade screwdriver using finger and wrist torques."""

from demos.industrial.power_screwdriver.scene import build
from litchisim.engine.runner import main

if __name__ == "__main__":
    main(build, demo_name="power_screwdriver")
