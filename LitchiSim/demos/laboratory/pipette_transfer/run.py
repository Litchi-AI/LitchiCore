"""Run the laboratory dropper transfer."""
from litchisim.engine.runner import main
from .scene import build

if __name__ == '__main__':
    main(build, demo_name='pipette_transfer')
