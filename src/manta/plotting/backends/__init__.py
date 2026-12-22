"""
Plotting backends.

>>> import manta.plotting as mp
>>> mp.set_plot_backend("plotly")                    # all following plots are interactive
>>> mp.plot_overlay(source, target, backend="matplotlib")        # or per call

A backend implements :class:`Renderer`. The names differ from ``manta.set_backend``, which selects the compute backend.
"""
from __future__ import annotations

from importlib.util import find_spec

from ._base import Renderer


__all__ = ["Renderer", "available_plot_backends", "get_plot_backend", "set_plot_backend"]

_NAMES = ("matplotlib", "plotly")
_CACHE: dict[str, Renderer] = {}
_DEFAULT = "matplotlib"


def available_plot_backends() -> list[str]:
    """Names of the plotting backends whose library is installed."""
    return [name for name in _NAMES if find_spec(name) is not None]


def get_plot_backend(backend: str | Renderer | None = None) -> Renderer:
    """
    Renderer of a plotting backend.

    Parameters
    ----------
    backend : str or Renderer, optional
        "matplotlib" or "plotly" (default: the backend set with :func:`set_plot_backend`). A renderer is returned as is.

    Returns
    -------
    Renderer
        The renderer; every name has one instance.

    Raises
    ------
    ValueError
        If the name is unknown.
    ImportError
        If Plotly is not installed.
    """
    if isinstance(backend, Renderer):
        return backend
    name = (backend or _DEFAULT).lower()
    if name not in _NAMES:
        raise ValueError(f"unknown plotting backend {backend!r}; available: {available_plot_backends()}")
    if name not in _CACHE:
        if name == "matplotlib":
            from ._matplotlib import MatplotlibRenderer
            _CACHE[name] = MatplotlibRenderer()
        else:
            if find_spec("plotly") is None:
                raise ImportError("the Plotly backend needs the package 'plotly': pip install 'manta[plotly]'")
            from ._plotly import PlotlyRenderer
            _CACHE[name] = PlotlyRenderer()
    return _CACHE[name]


def set_plot_backend(backend: str = "matplotlib") -> Renderer:
    """
    Set the backend used when a plotting function gets no ``backend`` argument.

    Parameters
    ----------
    backend : {"matplotlib", "plotly"}
        Name of the backend.

    Returns
    -------
    Renderer
        The renderer of the backend.
    """
    global _DEFAULT
    renderer = get_plot_backend(backend)
    _DEFAULT = renderer.name
    return renderer
