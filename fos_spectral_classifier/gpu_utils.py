"""GPU helpers: transparently fall back to NumPy if CuPy is unavailable."""
import numpy as np

try:
    import cupy as cp
    _CUDA_OK = cp.cuda.is_available()
except Exception:
    cp = None
    _CUDA_OK = False


def gpu_available() -> bool:
    return _CUDA_OK


def get_array_lib():
    """Return the active array library: CuPy if available, NumPy otherwise."""
    return cp if _CUDA_OK else np


def to_gpu(x):
    if _CUDA_OK:
        return cp.asarray(x)
    return x


def to_cpu(x):
    if _CUDA_OK and hasattr(x, "get"):
        return cp.asnumpy(x)
    return x
