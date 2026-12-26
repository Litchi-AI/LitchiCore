"""RoboTwin clean-state migration, with explicit registration and no GPU import."""


def register_environments():
    from .registration import register_environments as register
    register()


__all__ = ["register_environments"]
