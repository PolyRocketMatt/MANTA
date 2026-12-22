"""Compute backends.

>>> import manta
>>> manta.set_backend("numpy")                              # reference CPU backend (default)
>>> manta.set_backend("torch", device="cuda")               # GPU backend
>>> result = manta.align_non_rigid(..., backend="torch")    # or per call

See :class:`~manta.backend.Backend` for the primitives a backend implements.
"""
from ._base import Backend
from ._numpy import NumpyBackend
from ._torch import TorchBackend


_DEFAULT: Backend = NumpyBackend()
__all__ = [
    "Backend",
    "NumpyBackend",
    "TorchBackend",
    "get_backend",
    "set_backend",
    "available_backends"
]


def available_backends() -> list[str]:
    """
    Names accepted by :func:`get_backend`.

    Returns
    -------
    list of str
    """
    return ["numpy", "torch"]


def get_backend(backend: str | Backend | None = None, **kwargs) -> Backend:
    """
    Return the backend described by a name, an instance or the global default.

    Parameters
    ----------
    backend : str or Backend, optional
        ``None`` returns the global default (see :func:`set_backend`), ``"numpy"`` or ``"torch"`` create a backend,
        and a :class:`Backend` instance is returned unchanged.
    **kwargs
        Arguments of :class:`TorchBackend`, such as ``device`` and ``dtype``; ignored by the other choices.

    Returns
    -------
    Backend

    Raises
    ------
    ValueError
        If the name is unknown.
    """
    if backend is None:
        return _DEFAULT
    if isinstance(backend, Backend):
        return backend
    name = str(backend).lower()
    if name == "numpy":
        return NumpyBackend()
    if name == "torch":
        return TorchBackend(**kwargs)
    raise ValueError(f"unknown backend {backend!r}; available: {available_backends()}")


def set_backend(backend: str | Backend | None = "numpy", **kwargs) -> Backend:
    """
    Set the global default backend, used when no ``backend`` argument is given.

    Parameters
    ----------
    backend : str or Backend, optional
        Specification as in :func:`get_backend`; ``None`` keeps the current default.
    **kwargs
        Arguments of :class:`TorchBackend`, such as ``device`` and ``dtype``.

    Returns
    -------
    Backend
        The new default.
    """
    global _DEFAULT
    _DEFAULT = get_backend(backend, **kwargs)
    return _DEFAULT
