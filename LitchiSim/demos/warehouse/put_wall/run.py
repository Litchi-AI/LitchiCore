"""Run the put-wall task through the common LitchiSim runner."""

from litchisim.engine.runner import main

from .scene import build


if __name__ == "__main__":
    main(build, demo_name="put_wall")
