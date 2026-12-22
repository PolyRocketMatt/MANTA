"""Data container for one tissue section."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import anndata as ad
import numpy as np
import scipy.sparse as sp


__all__ = ["Slice"]


@dataclass
class Slice:
    """
    One tissue section: cell positions and expression.

    Parameters
    ----------
    coords : (n_cells, 2) array
        Cell positions in physical units, for example um.
    X : (n_cells, n_genes) array or sparse matrix
        Expression, as counts or normalised values.
    z : float
        Position of the section along the stack, in the units of ``coords``.
    name : str
        Name of the section.
    obs : dict
        Optional annotations with one value per cell, for evaluation and plotting.

    Raises
    ------
    ValueError
        If ``coords`` does not have shape (n_cells, 2) or ``X`` has a different number of rows.
    """

    coords: np.ndarray
    X: np.ndarray
    z: float = 0.0
    name: str = ""
    obs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.coords = np.asarray(self.coords, float)
        if self.coords.ndim != 2 or self.coords.shape[1] != 2:
            raise ValueError("coords must have shape (n_cells, 2)")
        if self.X.shape[0] != self.coords.shape[0]:
            raise ValueError("X and coords must have the same number of rows")

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return self.coords.shape[0]

    def dense_X(self) -> np.ndarray:
        """Expression as a dense array, (n_cells, n_genes)."""
        if sp.issparse(self.X):
            return cast(Any, self.X).toarray()
        return np.asarray(self.X, dtype=float)

    @classmethod
    def from_anndata(
        cls,
        adata: ad.AnnData,
        spatial_key: str = "spatial",
        z: float | None = None,
        z_key: str | None = None,
        name: str = "",
        layer: str | None = None
    ) -> "Slice":
        """
        Build a section from an AnnData object.

        Parameters
        ----------
        adata : AnnData
            Cells of one section.
        spatial_key : str
            Key of the cell positions in ``adata.obsm``; the first two columns are used.
        z : float, optional
            Position of the section along the stack.
        z_key : str, optional
            Column of ``adata.obs`` that holds the position along the stack, used if ``z`` is not given. The value of
            the first cell is taken. Without ``z`` and ``z_key`` the position is 0.
        name : str
            Name of the section. An empty name is replaced by the name of the first cell.
        layer : str, optional
            Layer of ``adata`` that holds the expression, instead of ``adata.X``.

        Returns
        -------
        Slice
            The section, without annotations (``obs`` is empty).
        """
        coords = np.asarray(adata.obsm[spatial_key], dtype=float)[:, :2]
        X = adata.layers[layer] if layer is not None else adata.X
        if z is None:
            z = float(adata.obs[z_key].iloc[0]) if z_key is not None else 0.0
        return cls(coords=coords, X=X, z=float(z), name=name or str(adata.obs_names[0]))  # type: ignore
