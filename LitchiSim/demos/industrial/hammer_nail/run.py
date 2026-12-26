"""Run the Panda hammer-and-nail demo."""

from demos.industrial.hammer_nail.scene import build
from litchisim.engine.runner import main


if __name__ == "__main__":
    main(build, demo_name="hammer_nail")
