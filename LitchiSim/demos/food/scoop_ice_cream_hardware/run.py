from demos.food.scoop_ice_cream_hardware.capture import DEFAULT_CONFIG
from demos.food.scoop_ice_cream_hardware.scene import build
from litchisim.engine.runner import main

if __name__ == "__main__":
    main(build, demo_name="scoop_ice_cream_hardware", default_config=DEFAULT_CONFIG)
