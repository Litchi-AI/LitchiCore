"""Marker wiping entry point."""

from demos.laboratory._board_wipe.scene import build as build_wipe


def build(cfg: dict):
    if cfg.get("medium") != "marker":
        raise ValueError("board-wipe-whiteboard requires medium: marker")
    return build_wipe(cfg)
