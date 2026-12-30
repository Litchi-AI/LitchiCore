"""Hammering uses the same physical arm, scoring stream and reset as withdrawal."""

from demos.industrial.pull_nail.training import TrainingBatch as ClawControl
from .motion import BLOWS
from .simulate import make_batch


class TrainingBatch(ClawControl):
    driving = True
    blows = BLOWS
    make = staticmethod(make_batch)
