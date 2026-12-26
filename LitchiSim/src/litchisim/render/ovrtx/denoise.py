"""Optional CPU Open Image Denoise pass for OVRTX's sRGB output."""
from __future__ import annotations

import ctypes as C
from pathlib import Path

import numpy as np


class OIDNDenoiser:
    """Reuse one OIDN RT filter/device; no auxiliary render passes required."""

    def __init__(self, library: Path, width: int, height: int):
        self.library = library.expanduser().resolve()
        self._lib = C.CDLL(str(self.library))
        self._device = self._filter = None
        ptr, size = C.c_void_p, C.c_size_t
        signatures = {
            'oidnNewDevice': (ptr, C.c_int),
            'oidnSetDeviceInt': (None, ptr, C.c_char_p, C.c_int),
            'oidnCommitDevice': (None, ptr),
            'oidnNewFilter': (ptr, ptr, C.c_char_p),
            'oidnSetSharedFilterImage': (None, ptr, C.c_char_p, ptr, C.c_int,
                                       size, size, size, size, size),
            'oidnSetFilterBool': (None, ptr, C.c_char_p, C.c_bool),
            'oidnCommitFilter': (None, ptr),
            'oidnExecuteFilter': (None, ptr),
            'oidnGetDeviceError': (C.c_int, ptr, C.POINTER(C.c_char_p)),
            'oidnReleaseFilter': (None, ptr),
            'oidnReleaseDevice': (None, ptr),
        }
        for name, (result, *args) in signatures.items():
            function = getattr(self._lib, name)
            function.restype, function.argtypes = result, args
        try:
            self._device = self._lib.oidnNewDevice(1)  # OIDN_DEVICE_TYPE_CPU
            if not self._device:
                raise RuntimeError('Open Image Denoise could not create a CPU device')
            self._lib.oidnSetDeviceInt(self._device, b'numThreads', 8)
            self._lib.oidnCommitDevice(self._device)
            self._check()
            self._input = np.empty((height, width, 3), dtype=np.float32)
            self._output = np.empty_like(self._input)
            self._filter = self._lib.oidnNewFilter(self._device, b'RT')
            if not self._filter:
                self._check()
                raise RuntimeError('Open Image Denoise could not create the RT filter')
            for name, array in ((b'color', self._input), (b'output', self._output)):
                self._lib.oidnSetSharedFilterImage(self._filter, name, array.ctypes.data,
                                                 3, width, height, 0, 0, 0)  # FLOAT3
            self._lib.oidnSetFilterBool(self._filter, b'hdr', False)
            self._lib.oidnSetFilterBool(self._filter, b'srgb', True)
            self._lib.oidnCommitFilter(self._filter)
            self._check()
        except BaseException:
            self.close()
            raise

    def _check(self):
        message = C.c_char_p()
        if self._lib.oidnGetDeviceError(self._device, C.byref(message)):
            raise RuntimeError(f'Open Image Denoise: {message.value!r}')

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        if rgb.dtype != np.uint8 or rgb.shape != self._input.shape:
            raise ValueError('OIDN input must be an RGB uint8 image at the configured resolution')
        np.divide(rgb, 255.0, out=self._input)
        self._lib.oidnExecuteFilter(self._filter)
        self._check()
        return np.rint(np.clip(self._output, 0, 1) * 255).astype(np.uint8)

    def close(self):
        if self._filter:
            self._lib.oidnReleaseFilter(self._filter)
            self._filter = None
        if self._device:
            self._lib.oidnReleaseDevice(self._device)
            self._device = None
