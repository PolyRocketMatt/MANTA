"""Reading of the sections: which positions and which expression to use, and which genes the sections share."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import anndata as ad
import numpy as np
import scipy.sparse as sp

from ..data import Slice

SCALES = {
    "counts": "raw counts",
    "log": "normalised and log-transformed",
    "log-like": "probably log-transformed",
    "linear": "normalised, not log-transformed",
    "signed": "scaled, with negative values",
}
_SAMPLE = 2000              # cells on which the scale of the expression is recognised
_LARGEST_LOG = 12.0         # log1p of 160,000: larger values were not log-transformed
_EQUAL_LIBRARIES = 0.01     # largest coefficient of variation of the library sizes after a normalisation


@dataclass
class ReadSections:
    """The sections as :class:`manta.Slice` objects and how they were read."""

    sections: list[Slice]
    position_keys: list[str]
    location: str                       # where the expression was found
    scale: str                          # one of SCALES
    n_genes: list[int]                  # genes of every section before they were matched
    n_shared: int
    reordered: bool                     # the genes had to be matched by name
    named: bool                         # gene names were available


def expression_scale(X) -> str:
    """
    Recognise how an expression matrix was processed, from at most ``_SAMPLE`` evenly spaced cells: a key of ``SCALES``.

    After a library-size normalisation and log1p, exp(x) - 1 sums to the same value in every cell. If genes were removed
    afterwards, it does not; values that are all small are then taken as log-transformed, which is less certain.
    """
    rows = np.unique(np.linspace(0, X.shape[0] - 1, min(X.shape[0], _SAMPLE)).astype(int))
    sample = X[rows]
    sample = np.asarray(sample.toarray() if sp.issparse(sample) else sample, float)
    if not np.isfinite(sample).all():
        raise ValueError("the expression contains values that are not finite")
    if sample.min() < 0:
        return "signed"
    if np.array_equal(sample, np.round(sample)):
        return "counts"
    if sample.max() > _LARGEST_LOG:
        return "linear"
    library_size = np.expm1(sample).sum(1)
    library_size = library_size[library_size > 0]
    return "log" if library_size.std() < _EQUAL_LIBRARIES * library_size.mean() else "log-like"


def position_key(adata: ad.AnnData, spatial_key: str | None) -> str:
    """
    Entry of ``adata.obsm`` that holds the positions: the given one, "spatial", or the only one with "spatial" in its name.

    Raises
    ------
    ValueError
        If there is no such entry, or more than one.
    """
    if spatial_key is not None:
        if spatial_key not in adata.obsm:
            raise ValueError(f"no positions under obsm[{spatial_key!r}]; available: {sorted(adata.obsm)}")
        return spatial_key
    if "spatial" in adata.obsm:
        return "spatial"
    found = [key for key in adata.obsm if "spatial" in key.lower() and np.ndim(adata.obsm[key]) == 2 and adata.obsm[key].shape[1] in (2, 3)]
    if len(found) != 1:
        raise ValueError(f"cannot tell which entry of obsm holds the positions ({'several fit' if found else 'none fits'}: "
                         f"{sorted(found or adata.obsm)}); pass spatial_key")
    return found[0]


def _locations(adata: ad.AnnData, layer: str | None) -> dict[str, tuple[Any, Any]]:
    """Expression matrices of an AnnData object with their genes: X, raw and the layers whose name contains "count"."""
    if layer is not None:
        if layer not in adata.layers:
            raise ValueError(f"no layer {layer!r}; available: {sorted(key for key in adata.layers if key)}")
        return {f"layers[{layer!r}]": (adata.layers[layer], adata.var_names)}
    found = {"X": (adata.X, adata.var_names)} if adata.X is not None else {}
    if adata.raw is not None:
        found["raw.X"] = (adata.raw.X, adata.raw.var_names)
    for key in adata.layers:
        if key and "count" in key.lower():
            found[f"layers[{key!r}]"] = (adata.layers[key], adata.var_names)
    return found


def _choose_expression(sections: list[dict[str, tuple[Any, Any]]]) -> tuple[str, str]:
    """The first location with raw counts in all sections, otherwise the first one that all sections have: (location, scale)."""
    common = [location for location in sections[0] if all(location in section for section in sections)]
    if not common:
        raise ValueError(f"the sections keep their expression in different places ({[list(section) for section in sections]}); pass layer")
    scales = {}
    for location in common:
        scales[location] = [expression_scale(section[location][0]) for section in sections]
        if set(scales[location]) == {"counts"}:
            return location, "counts"
    found = scales[common[0]]
    if set(found) == {"log", "log-like"}:
        found = ["log-like"]
    if len(set(found)) > 1:
        raise ValueError(f"the expression of the sections was processed differently ({[SCALES[scale] for scale in found]} in {common[0]}); "
                         "pass sections with the same kind of values")
    return common[0], found[0]


def _match_genes(names: list[Any]) -> list[np.ndarray] | None:
    """Columns of the shared genes in every section, in the order of the first one; None if all sections already agree."""
    if all(len(other) == len(names[0]) and np.array_equal(np.asarray(other), np.asarray(names[0])) for other in names[1:]):
        return None
    if not all(other.is_unique for other in names):
        raise ValueError("the genes of the sections differ and some names are repeated; make them unique first")
    shared = names[0][np.logical_and.reduce([names[0].isin(other) for other in names[1:]])]
    return [other.get_indexer(shared) for other in names]


def read_sections(inputs: Sequence[ad.AnnData | Slice], names: Sequence[str], spatial_key: str | None = None,
                  layer: str | None = None) -> ReadSections:
    """
    Read sections without changing the inputs.

    Parameters
    ----------
    inputs : sequence of AnnData or Slice
        Sections. All of them need the same genes, or gene names by which they can be matched.
    names : sequence of str
        Names of the sections.
    spatial_key, layer : str, optional
        Where AnnData objects hold the positions and the expression (default: recognised).

    Returns
    -------
    ReadSections

    Raises
    ------
    ValueError
        If the positions or the expression cannot be identified, are not finite, or do not fit together.
    TypeError
        If an input is neither AnnData nor Slice.
    """
    positions, keys, expression = [], [], []
    for item in inputs:
        if isinstance(item, Slice):
            positions.append(item.coords.copy())
            keys.append("Slice.coords")
            expression.append({"X": (item.X, None)})
        elif isinstance(item, ad.AnnData):
            item = item.to_memory() if item.isbacked else item
            keys.append(position_key(item, spatial_key))
            positions.append(np.array(item.obsm[keys[-1]], dtype=float)[:, :2])
            expression.append(_locations(item, layer))
        else:
            raise TypeError(f"a section must be an AnnData object or a Slice, not {type(item).__name__}")
    for name, points in zip(names, positions):
        missing = int((~np.isfinite(points).all(1)).sum())
        if missing:
            raise ValueError(f"{missing} cells of {name} have no position; remove them first")

    location, scale = _choose_expression(expression)
    matrices, genes = zip(*(section[location] for section in expression))
    n_genes = [matrix.shape[1] for matrix in matrices]
    named, columns = all(gene_names is not None for gene_names in genes), None
    if named:
        columns = _match_genes(list(genes))
    elif len(set(n_genes)) > 1:
        raise ValueError(f"the sections have different numbers of genes ({n_genes}) and no gene names to match them")
    if columns is not None:
        matrices = [(matrix.tocsr() if sp.issparse(matrix) else np.asarray(matrix))[:, index] for matrix, index in zip(matrices, columns)]
    n_shared = matrices[0].shape[1]
    if n_shared < 2:
        raise ValueError(f"the sections share {n_shared} genes; check the gene names")

    sections = [Slice(points, matrix, z=item.z if isinstance(item, Slice) else 0.0, name=name)
                for item, points, matrix, name in zip(inputs, positions, matrices, names)]
    return ReadSections(sections, keys, location, scale, n_genes, n_shared, columns is not None, named)
