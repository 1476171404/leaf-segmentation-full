from .BranchedERFNet import BranchedERFNet


def get_model(name, model_opts):
    if name != "branched_erfnet":
        raise ValueError(f"Unknown model: {name}")
    return BranchedERFNet(**model_opts)
