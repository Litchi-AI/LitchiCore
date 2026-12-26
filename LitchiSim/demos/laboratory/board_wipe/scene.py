"""Chalk wiping entry point."""

from demos.laboratory._board_wipe.scene import build as build_wipe


def build(cfg: dict):
    if cfg.get("medium") != "chalk":
        raise ValueError("board-wipe requires medium: chalk")
    return build_wipe(cfg)
