"""Compile the CUDA strand step once and submit it on the MuJoCo Warp stream."""

import ctypes as c
from functools import lru_cache
from pathlib import Path

import numpy as np
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc

from litchisim.engine.backend import custom


def run(f, *args):
    err, *rest = f(*args)
    if int(err) != 0:
        raise RuntimeError(f.__name__, err)
    if len(rest) == 1:
        return rest[0]
    return rest


@lru_cache(maxsize=8)
def compile_k(src, device, arch):
    # Each module belongs to the selected CUDA primary context.
    target = min(90, arch)
    header = Path(custom.__file__).with_name("strand_contact.cuh").read_bytes()
    p = run(
        nvrtc.nvrtcCreateProgram, src, b"rope.cu", 1, [header], [b"strand_contact.cuh"]
    )
    opts = [
        f"--gpu-architecture=compute_{target}".encode(),
        b"--std=c++17",
        b"--use_fast_math",
    ]
    try:
        run(nvrtc.nvrtcCompileProgram, p, len(opts), opts)
    except RuntimeError:
        size = run(nvrtc.nvrtcGetProgramLogSize, p)
        a = b" " * size
        run(nvrtc.nvrtcGetProgramLog, p, a)
        run(nvrtc.nvrtcDestroyProgram, p)
        raise RuntimeError(a.decode()) from None
    code = b" " * run(nvrtc.nvrtcGetPTXSize, p)
    run(nvrtc.nvrtcGetPTX, p, code)
    run(nvrtc.nvrtcDestroyProgram, p)
    mod = run(cu.cuModuleLoadData, np.char.array(code))
    return mod, run(cu.cuModuleGetFunction, mod, b"advance")


def step(kernel, x, v, cart, mat, g, info, memory, n, stream):
    values = [c.c_void_p(q.ptr) for q in [x, v, cart, mat, g, info, memory]] + [
        c.c_int(n)
    ]
    pp = (c.c_void_p * len(values))(*[c.addressof(z) for z in values])
    run(
        cu.cuLaunchKernel,
        kernel,
        len(x),
        1,
        1,
        128,
        1,
        1,
        0,
        stream,
        c.addressof(pp),
        0,
    )
