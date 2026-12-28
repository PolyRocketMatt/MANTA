<p align="center">
    <img width="192" src="img/manta-logo.png" alt="MANTA logo" />
</p>

<p align="center">
    <b>M</b>ulti-scale <b>A</b>lignment for <b>N</b>-dimensional <b>T</b>ranscriptome <b>A</b>ssembly
</p>

<p align="center">
    <img src="https://img.shields.io/badge/Python-3.14+-3e7fa8?logo=python&logoColor=white&style=for-the-badge" alt="Python 3.14 or newer" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-68AD63?style=for-the-badge" alt="Licence: GPLv3" /></a>
    <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Version-2.2.0-7a6fa8?style=for-the-badge" alt="Version 2.2.0" /></a>
</p>

MANTA is a Python framework that aligns sections of spatial transcriptomics data and assembles them into a 3D volume. It takes the
position and the expression of every cell, removes the rotation, shift and local distortion of each section, and reports how certain the
result is at every location.

<p align="center">
    <img width="100%" src="img/manta-panels.png" alt="MANTA hero figure" />
</p>

<sub>MERFISH sections of a mouse brain ([Zhang et al., 2023](https://doi.org/10.1038/s41586-023-06808-9)). The source section and the slices of the input stack were
displaced on purpose to show what is corrected. Downstream panels are examples made from the aligned positions; brain regions and cell types were published with the data.</sub>

## Installation

MANTA needs Python 3.14 or newer. The package is called `manta-spatial`; in Python it is imported as `manta`.

```bash
pip install git+https://github.com/PolyRocketMatt/MANTA.git
```

For interactive figures, add the `plotly` extra:

```bash
pip install "manta-spatial[plotly] @ git+https://github.com/PolyRocketMatt/MANTA.git"
```


By default everything runs on the CPU, except the NMF: it uses PyTorch, on a GPU if there is one. The non-rigid step can also use PyTorch.

## Quick start

**Coming Soon**

## Main functions

| Step | Function | Settings |
|---|---|---|
| Joint PCA and NMF | `manta.fit_joint_representation` | `RepresentationConfig` |
| Tissue domains | `manta.DomainModel` | `DomainConfig` |
| Rigid alignment of two sections | `manta.align_rigid` | `PairwiseConfig` |
| Non-rigid alignment of two sections | `manta.align_non_rigid` | `PairwiseConfig` |
| Automated alignment of two sections, with a quality-control report | `manta.pipeline.align` | chosen from the data, or set by hand |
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
  version = {2.2.0},
  year    = {2026},
  url     = {https://github.com/PolyRocketMatt/MANTA}
}
```

## Licence

MANTA is released under the [GNU General Public License v3.0](LICENSE).
