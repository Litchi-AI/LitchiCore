"""Validate the compute device for GPU-only demo execution."""


def cuda_device(name="cuda:0"):
    import warp as wp

    device = wp.get_device(name)
    if not device.is_cuda:
        raise ValueError("this demo needs a CUDA device, for example cuda:0")
    return device
