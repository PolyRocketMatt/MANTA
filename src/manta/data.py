"""Data container for one tissue section."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import anndata as ad
import numpy as np
import scipy.sparse as sp


@dataclass
class Slice:
    """
    One section.

    coords : (N, 2) cell positions in the common frame, in physical units (e.g. um).
    X      : (N, G) expression matrix (counts or normalised values; dense or scipy.sparse).
    z      : axial position of the section (same units as coords).
    name   : identifier.
    obs    : optional per-cell annotations (only used for evaluation / plotting).
    """
    coords: np.ndarray
    X: np.ndarray
    z: float = 0.0
    name: str = ""
    obs: dict[str, Any] = field(default_factory=dict)


    def __post_init__(self):
        self.coords = np.asarray(self.coords, float)
        if self.coords.ndim != 2 or self.coords.shape[1] != 2:
            raise ValueError("coords must have shape (N, 2)" )
        if self.X.shape[0] != self.coords.shape[0]:
            raise ValueError("X and coords must have the same number of rows")

    @property
    def n_cells(self) -> int:
        return self.coords.shape[0]

    def dense_X(self) -> np.ndarray:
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
        """Build a Slice form an AnnData object."""
        coords = np.asarray(adata.obsm[spatial_key], dtype=float)[:, :2]
        X = adata.layers[layer] if layer is not None else adata.X
        if z is None:
            z = float(adata.obs[z_key].iloc[0]) if z_key is not None else 0.0
        return cls(coords=coords, X=X, z=float(z), name=name or str(adata.obs_names[0])) # type: ignore