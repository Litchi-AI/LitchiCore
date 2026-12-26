"""Explicitly registered, state-only ManiSkill reference environments.

Importing this package does not import Gymnasium or initialize physics.
"""


def register_environments():
    from .registration import register_environments as register
    register()


__all__ = ["register_environments"]
