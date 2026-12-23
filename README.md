<p align="center">
    <img width="192" src="img/manta-logo.png" alt="MANTA logo" />
</p>

<h1 align="center">MANTA</h1>

<p align="center">
    <b>M</b>ulti-scale <b>A</b>lignment for <b>N</b>-dimensional <b>T</b>ranscriptome <b>A</b>ssembly
</p>

<p align="center">
    <img src="https://img.shields.io/badge/Python-3.14+-3e7fa8?logo=python&logoColor=white&style=for-the-badge" alt="Python 3.14 or newer" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-68AD63?style=for-the-badge" alt="Licence: GPLv3" /></a>
    <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Version-2.1.0-7a6fa8?style=for-the-badge" alt="Version 2.1.0" /></a>
</p>

MANTA is a Python framework that aligns sections of spatial transcriptomics data and assembles them into a 3D volume. It takes the
position and the expression of every cell, removes the rotation, shift and local distortion of each section, and reports how certain the
result is at every location.

<p align="center">
    <img width="100%" src="img/alignment.png" alt="2D alignment. Steps: load sections, identify domains, align rigidly, align densities, refine by cell. Outputs: displacement, uncertainty, support, outlier probability." />
</p>

<p align="center">
    <img width="100%" src="img/reconstruction.png" alt="3D reconstruction. Steps: stack slices, align pairs, separate artefacts, reconstruct volume. Downstream: extract structures, map genes, map cell types, find 3D neighbours." />
</p>

<sub>MERFISH sections of a mouse brain ([Zhang et al., 2023](https://doi.org/10.1038/s41586-023-06808-9)). The source section and the slices of the input stack were
displaced on purpose to show what is corrected. "Align densities" shows one of several domains. Scaling is optional in the rigid step. Displacement arrows are enlarged three
times; support is the matched mass of a cell relative to the mean. "Align pairs" and "Separate artefacts" are schematic; by default, every slice is aligned to its neighbours
and the next but one. The downstream panels are examples made from the aligned positions, not functions of MANTA; brain regions and cell types were published with the data.
"Find 3D neighbours" links one cell to its nearest cells in its own and in the two adjacent slices.</sub>

## How it works

1. **Representation.** A joint PCA and NMF of all sections, followed by shared tissue domains (a Gaussian mixture, smoothed in space).
2. **Rigid alignment.** Tissue bins are matched by expression, from coarse to fine. RANSAC finds the rotation and the shift.
3. **Non-rigid alignment.** A smooth B-spline field is fitted to blurred domain densities, then refined cell by cell. Cells without a
   counterpart are treated as outliers, and every displacement gets a standard deviation.
4. **Reconstruction.** The fields between neighbouring sections are combined into one stack. What differs at random from section to section
   is removed as an artefact; what changes smoothly along the stack is kept as anatomy.

By default everything runs on the CPU, except the NMF: it uses PyTorch, on a GPU if there is one. The non-rigid step can also use PyTorch.

## Installation

MANTA needs Python 3.14 or newer. The package is called `manta-spatial`; in Python it is imported as `manta`.

```bash
pip install git+https://github.com/PolyRocketMatt/MANTA.git
```

For interactive figures, add the `plotly` extra:

```bash
pip install "manta-spatial[plotly] @ git+https://github.com/PolyRocketMatt/MANTA.git"
```

## Quick start

This example simulates two sections, rotates, shifts and bends the first one, and aligns it to the second. It needs no data and takes
less than a minute on a CPU.

```python
import numpy as np
import manta
from manta import plotting

rng = np.random.default_rng(0)


centres = rng.uniform(-1, 1, (40, 2)) * [1500, 1100]        # every gene is expressed around one place in the tissue


def simulate_section(n_cells):
    """Positions and counts of cells in an elliptical tissue."""
    points = rng.uniform(-1, 1, (2 * n_cells, 2))
    points = points[(points ** 2).sum(1) < 1][:n_cells] * [1500, 1100]
    distances = np.linalg.norm(points[:, None] - centres[None], axis=2)
    return points, rng.poisson(0.2 + 5 * np.exp(-(distances / 400) ** 2)).astype(float)


# Two sections of the same tissue; the first one is bent, rotated by 25 degrees and shifted
source, target = [manta.Slice(*simulate_section(5000), z=z) for z in (0.0, 100.0)]
angle = np.deg2rad(25)
rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
bend = 60 * np.sin(source.coords[:, ::-1] / 500)
source.coords = (source.coords + bend) @ rotation.T + [400, -250]

# Shared representation and tissue domains
slices = [source, target]
_, embeddings = manta.fit_joint_representation(slices, n_pcs=10, n_nmf=8)
domains = manta.DomainModel(n_domains=12, levels=(4, 8)).fit(slices, embeddings)

# Rigid, then non-rigid alignment of the source to the target
rigid = manta.align_rigid(source.coords, target.coords, np.hstack(embeddings[0]), np.hstack(embeddings[1]))
result = manta.align_non_rigid(
    rigid.source_transformed, target.coords,
    domains.posteriors(0), domains.posteriors(1), domains.prior(),
    [domains.membership(level) for level in domains.levels],
)
aligned = result.transform()                   # aligned positions of the source cells, (n_cells, 2)

figure = plotting.plot_alignment_steps(
    {"input": source.coords, "rigid": rigid.source_transformed, "non-rigid": aligned}, target.coords,
)
figure[0].figure.savefig("quickstart.png", dpi=200)
```

`result` also holds the diagnostics of every cell, for example `result.support`, `result.outlier_probability` and
`result.cell_displacement_sd`.

## Your own data

A section is a `manta.Slice`: coordinates of shape `(n_cells, 2)`, an expression matrix of shape `(n_cells, n_genes)` and a position `z`.
All sections need the same genes in the same order. From AnnData:

```python
import anndata as ad
import manta

paths = ["section_0.h5ad", "section_1.h5ad", "section_2.h5ad"]
slices = [manta.Slice.from_anndata(ad.read_h5ad(path), spatial_key="spatial", z=100.0 * i, name=path) for i, path in enumerate(paths)]
```

`X` should hold raw counts. If it is already normalised, set `normalized_input=True`, in
`fit_joint_representation` or, for a stack, in `reconstruct(..., representation_config=manta.RepresentationConfig(normalized_input=True))`.

### Reconstructing a stack

```python
reconstruction = manta.reconstruct(slices, bidirectional=True, n_jobs=8)

aligned = reconstruction.aligned(1)            # aligned positions of section 1, (n_cells, 2)
volume = reconstruction.all_xyz()              # all cells in 3D
deviation = reconstruction.aligned_sd(1)       # standard deviation of the aligned positions
```

> [!IMPORTANT]
> - The sections must already share one rigid frame. `reconstruct` aligns each pair rigidly, but does not carry these rotations and shifts
>   into the stack. A section that is rotated in the input stays rotated.
> - The sections must be sorted by `z`.
> - `reconstruct` centres the coordinates of the given slices in place.

## Main functions

| Step | Function | Settings |
|---|---|---|
| Joint PCA and NMF | `manta.fit_joint_representation` | `RepresentationConfig` |
| Tissue domains | `manta.DomainModel` | `DomainConfig` |
| Rigid alignment of two sections | `manta.align_rigid` | `PairwiseConfig` |
| Non-rigid alignment of two sections | `manta.align_non_rigid` | `PairwiseConfig` |
| Whole stack | `manta.reconstruct` | all of the above and `StackConfig` |
| Figures (Matplotlib or Plotly) | `manta.plotting` | `manta.plotting.set_theme` |

Every function and setting is documented in its docstring, for example `help(manta.PairwiseConfig)`. Three settings matter most:

- `PairwiseConfig.scales`: bin sizes of the rigid step, in the unit of the coordinates. The default is 1/4, 1/8 and 1/16 of the tissue extent.
- `PairwiseConfig.deformation_scale`: expected size of the deformation, as a fraction of the extent (default 0.01). Raise it if sections are
  strongly distorted.
- `StackConfig.artefact_scale`: expected size of the distortion of single sections, as a fraction of the extent (default 0.02).

To run on a GPU:

```python
manta.set_backend("torch", device="cuda")
```

## Limitations

- Sections are corrected in the plane only. Tilted or bent sections are not modelled.
- The field is smooth, so tears and folds are not repaired. `PairwiseConfig(tears=True)` lets the field bend more sharply where the data
  ask for it.
- The rigid step needs expression that varies across the tissue. In tissue with only a few uniform regions, check the rotation it finds.
- The reported standard deviations tend to be too small. Use them to compare locations, not as exact error bars.

## Development

```bash
git clone https://github.com/PolyRocketMatt/MANTA.git
cd MANTA
pip install -e ".[plotly,test]"
pytest
```

Changes are listed in the [changelog](CHANGELOG.md).

## Citation

There is no paper on MANTA yet. If you use it, please cite the software:

```bibtex
@software{manta,
  author  = {Kovacic, Matthias},
  title   = {{MANTA}: Multi-scale Alignment for N-dimensional Transcriptome Assembly},
  version = {2.1.0},
  year    = {2026},
  url     = {https://github.com/PolyRocketMatt/MANTA}
}
```

## Licence

MANTA is released under the [GNU General Public License v3.0](LICENSE).
