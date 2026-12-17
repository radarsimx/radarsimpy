"""
Make cuBLAS from NVIDIA's pip packages visible to the GEMM baseband.

The GEMM mesh baseband (``sim_radar(..., gemm_baseband=True)``) needs cuBLAS,
which radarsimcpp loads by name on first use: from the CUDA toolkit on
``PATH`` or ``CUDA_PATH`` on Windows, and through the loader's search on Linux.
A cuBLAS installed with pip lives inside ``site-packages`` instead, where
neither search looks. :func:`prepare_cublas` points the search there:

- ``nvidia-cublas`` (CUDA 13): ``nvidia/cu13/bin/x86_64`` (Windows) or
  ``nvidia/cu13/lib`` (Linux)
- ``nvidia-cublas-cu12`` (CUDA 12): ``nvidia/cublas/bin`` or
  ``nvidia/cublas/lib``, with NVRTC in ``nvidia/cuda_nvrtc``

On Windows the folders are added with :func:`os.add_dll_directory`, which the
library's loader searches. On Linux the libraries are opened here, so the
library's later ``dlopen`` of ``libcublas.so.<major>`` finds them already
loaded. Without those packages this does nothing, and the toolkit (or, failing
that, the default baseband) is used as before.

---

- Copyright (C) 2018 - PRESENT  radarsimx.com
- E-mail: info@radarsimx.com
- Website: https://radarsimx.com
"""

import ctypes
import glob
import os
import sys

# Folders of NVIDIA's pip packages, relative to the `nvidia` namespace package.
# NVRTC comes first: cuBLASLt may load it.
_WINDOWS_DIRS = ("cu13/bin/x86_64", "cu13/bin", "cuda_nvrtc/bin", "cublas/bin")
_LINUX_DIRS = ("cu13/lib", "cuda_nvrtc/lib", "cublas/lib")
# On Linux, the libraries to open, in dependency order.
_LINUX_LIBS = ("libnvrtc.so.*", "libcublasLt.so.*", "libcublas.so.*")

_prepared = False
_dll_dirs = []  # handles from os.add_dll_directory; dropping them removes the folders


def _nvidia_roots():
    """Folders of the `nvidia` namespace package, if any NVIDIA wheel is installed."""
    try:
        import nvidia  # pylint: disable=import-outside-toplevel
    except ImportError:
        return []
    return [str(p) for p in getattr(nvidia, "__path__", [])]


def prepare_cublas():
    """
    Let the GEMM baseband find a cuBLAS installed with pip. Runs once per process;
    later calls return at once. Never raises: a cuBLAS that cannot be found or
    loaded only means the default baseband runs.
    """
    global _prepared  # pylint: disable=global-statement
    if _prepared:
        return
    _prepared = True

    roots = _nvidia_roots()
    if not roots:
        return

    if sys.platform == "win32":
        for root in roots:
            for sub in _WINDOWS_DIRS:
                path = os.path.join(root, *sub.split("/"))
                if os.path.isdir(path):
                    try:
                        _dll_dirs.append(os.add_dll_directory(path))
                    except OSError:
                        pass
    elif sys.platform.startswith("linux"):
        for pattern in _LINUX_LIBS:
            for root in roots:
                for sub in _LINUX_DIRS:
                    for lib in sorted(glob.glob(os.path.join(root, sub, pattern))):
                        try:
                            ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                        except OSError:
                            pass
