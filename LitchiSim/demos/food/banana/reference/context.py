"""Explicit portable paths shared by the reference workers."""
import os
from pathlib import Path


def paths() -> dict[str, Path]:
    repo = Path(__file__).resolve().parents[4]
    inputs = Path(os.environ['LITCHISIM_BANANA_INPUTS']).resolve()
    output = Path(os.environ['LITCHISIM_BANANA_OUTPUT']).resolve()
    return dict(REPO=repo, ROOT=repo.parent, INPUTS=inputs, OUT=output,
                OLD=inputs/'legacy', SCENE=inputs/'contact_scene_continuous_v17.blend',
                CALIBRATION=inputs/'calibration.json',
                BLENDER=Path(os.environ['LITCHISIM_BLENDER']).resolve(),
                FFMPEG=Path(os.environ['LITCHISIM_FFMPEG']).resolve())
