"""Compute backends.

>>> import manta
>>> manta.set_backend("numpy")                       # reference CPU backend (default)
>>> manta.set_backend("torch", device="cuda")        # GPU backend
>>> res = manta.register_pair(..., backend="torch")  # or per call

See :class:`~manta.backend.Backend` for the primitives a backend implements.
"""
from typing import Optional

from ._base import Backend
from ._numpy import NumpyBackend


_DEFAULT: Backend = NumpyBackend()
__all__ = [
    "Backend",
    "NumpyBackend",
    "TorchBackend",
    "get_backend",
    "set_backend",
    "available_backends"
]


def __getattr__(name):
    if name == "TorchBackend":
        from ._torch import TorchBackend
        return TorchBackend
    raise AttributeError(name)


def available_backends() -> list[str]:
    """Names of the backends that can be instantiated in the current environment."""
    names = ["numpy"]
    try:
        import torch
        names.append("torch")
    except ImportError:
        pass
    return names


def get_backend(backend: Optional[str | Backend] = None, **kwargs) -> Backend:
    """
    Resolve a backend specification.

    Parameters
    ----------
    backend : None, str or Backend
        ``None`` returns the global default (see :func:`set_backend`); ``"numpy"`` or ``"torch"`` create a backend
        (keyword arguments such as ``device`` and ``dtype`` are passed to the constructor); a :class:`Backend`
        instance is returned unchanged.
    """
    if backend is None:
        return _DEFAULT
    if isinstance(backend, Backend):
        return backend
    name = str(backend).lower()
    if name == "numpy":
        return NumpyBackend()
    if name == "torch":
        from ._torch import TorchBackend
        return TorchBackend(**kwargs)
    raise ValueError(f"unknown backend {backend!r}; available: {available_backends()}")


def set_backend(backend="numpy", **kwargs) -> Backend:
    """Set the global default backend used when no ``backend`` argument is given. Returns the backend."""
    global _DEFAULT
    _DEFAULT = get_backend(backend, **kwargs)
    return _DEFAULT