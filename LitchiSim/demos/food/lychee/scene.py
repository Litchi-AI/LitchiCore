"""Open a lychee: squeezed until the rind tears along its suture (the default), or peeled (``layered_scene.yaml``)."""


def build(cfg):
    model = cfg.get("model", "squeeze")
    if model == "squeeze":
        from .squeeze import build as build_model
    elif model == "layered_scene":
        from .layered_scene import build as build_model
    else:
        raise ValueError(f"Unknown lychee model {model!r}. Choose 'squeeze' or 'layered_scene'.")
    return build_model(cfg)
