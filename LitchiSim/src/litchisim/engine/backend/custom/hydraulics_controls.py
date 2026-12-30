"""Masked reset for hydraulic fixtures with a free MJCF drive and no actuator state."""

import warp as wp


def reset_mask(mask, count, device):
    """Use resident masks throughout, including the all-world case."""
    if mask is None:
        return wp.ones(count, dtype=wp.bool, device=device)
    if not isinstance(mask, wp.array) or mask.device != device or mask.dtype != wp.bool or mask.shape != (count,):
        raise ValueError("expected a CUDA bool mask, one entry per world")
    return mask


@wp.kernel
def _restore(selected: wp.array(dtype=wp.bool), saved: wp.array2d(dtype=float), state: wp.array2d(dtype=float)):
    e, i = wp.tid()
    if selected[e]:
        state[e, i] = saved[e % saved.shape[0], i]


@wp.kernel
def _clear(selected: wp.array(dtype=wp.bool), values: wp.array(dtype=int)):
    e = wp.tid()
    if selected[e]:
        values[e] = 0


def reset_rigid(rigid, selected, initial_ctrl=None, *, initial_fields=()):
    """Restore the fixture pose without evaluating or integrating other worlds."""
    with wp.ScopedDevice(rigid.device):
        backend = rigid.solver.import_mujoco()[1]
        d = rigid.data
        backend.reset_data(rigid.model, d, selected)
        fields = ((rigid.initial_q, d.qpos), (rigid.initial_v, d.qvel), (initial_ctrl, d.ctrl))
        for src, dst in (*fields, *initial_fields):
            if src is not None and src.size:
                wp.launch(_restore, dst.shape, inputs=[selected, src, dst])
        wp.launch(_clear, selected.size, inputs=[selected, rigid.invalid])
