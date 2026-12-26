"""Batch-first pose operations; all poses here use position + wxyz."""

import torch


def multiply(a, b):
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return torch.cat((aw * bw - (av * bv).sum(-1, keepdim=True),
                      aw * bv + bw * av + torch.cross(av, bv, dim=-1)), -1)


def conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def rotate(q, vector):
    uv = torch.cross(q[..., 1:], vector, dim=-1)
    return vector + 2 * (q[..., :1] * uv + torch.cross(q[..., 1:], uv, dim=-1))


def compose(a, b):
    return torch.cat((a[..., :3] + rotate(a[..., 3:], b[..., :3]),
                      multiply(a[..., 3:], b[..., 3:])), -1)


def relative(a, b):
    """Return inverse(a) * b."""
    inv = conjugate(a[..., 3:])
    return torch.cat((rotate(inv, b[..., :3] - a[..., :3]), multiply(inv, b[..., 3:])), -1)


def offset(pose, position=(0., 0., 0.), quaternion=(1., 0., 0., 0.)):
    local = torch.cat((torch.as_tensor(position, dtype=pose.dtype, device=pose.device).expand_as(pose[..., :3]),
                       torch.as_tensor(quaternion, dtype=pose.dtype, device=pose.device).expand_as(pose[..., 3:])), -1)
    return compose(pose, local)


def physical_pose(position, xyzw):
    return torch.cat((position, xyzw[..., 3:], xyzw[..., :3]), -1)
