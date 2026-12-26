"""Task-specific physical interfaces and assets for tomato harvesting."""

from .assets import (
    cherry_tomato_all_fruit_visual_assets,
    cherry_tomato_robot_asset,
    cherry_tomato_visual_assets,
)
from .attachment import (
    CherryTomatoAttachmentFacade,
    CherryTomatoAttachmentViews,
)
from .pedicel import AttachmentParams

__all__ = [
    "AttachmentParams",
    "CherryTomatoAttachmentFacade",
    "CherryTomatoAttachmentViews",
    "DetachablePedicels",
    "attachment_wrench",
    "cherry_tomato_all_fruit_visual_assets",
    "cherry_tomato_robot_asset",
    "cherry_tomato_visual_assets",
]


def __getattr__(name: str):
    if name in ("DetachablePedicels", "attachment_wrench"):
        from . import mohr_coulomb

        return getattr(mohr_coulomb, name)
    raise AttributeError(name)
