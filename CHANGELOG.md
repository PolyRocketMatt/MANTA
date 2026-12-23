# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [2.1.0] - Unreleased

### Fixed

- `align_bidirectional`, and so `reconstruct(bidirectional=True)`, assigned registrations to the wrong pairs of sections when
  `n_jobs > 1`. **Reconstructions computed this way should be repeated.**
- Worker processes ignored `set_backend` and always used NumPy.
- The rigid alignment took its inlier tolerance from `fold_threshold`. It now uses `ransac_threshold` (0.5 bins by default), so
  rigid results change.
- With a prior centred on a global map (`transform`, `rotation_search` or `prior_on_residual`), the image objective did not match its
  gradient.
- `auto_deformation_scale` failed when a backend or a callback was passed, and ignored `transform`.
- `RepresentationConfig.dtype` and `PairwiseConfig.point_sigma_min` could not be set in the constructor.
- The rigid alignment failed if no bin contained enough cells. Such a pass is now skipped.
- The rigid alignment failed if `ransac_min_samples` was larger than the number of matches of a pass. Such a pass is now skipped.
- `rotation_search` together with `transform` added the rotation to the transform instead of applying it afterwards. The result was no rotation.
- In single precision, the PyTorch backend could return NaN as the match entropy.

### Changed

- `PairwiseConfig.scales` defaults to 1/4, 1/8 and 1/16 of the tissue extent instead of one bin of 0.5 units. Explicit values are
  still given in the unit of the coordinates.
- Defaults are defined once, in `manta.config`. All seeds in the configurations are 42, and the NMF solver is `"online"` everywhere.
- `JointRepresentation.normalized_input` defaults to `False`, as in `RepresentationConfig`.
- Progress is shown by default, also in `reconstruct`. `verbose=False` is silent in every function.
- The package is called `manta-spatial`, because `manta` is taken on PyPI. The import name stays `manta`. If an older version is installed, remove it
  first with `pip uninstall manta`.
- PyTorch, AnnData, tqdm and joblib are requirements.
- Public names are written out; see [Renamed](#renamed).
- The plotting functions are available in `manta.plotting` only, no longer directly in `manta`.

### Added

- `RigidAlignment.transform()`, which moves any points like the source cells.
- The argument `verbose` in `DomainModel.fit` and `DomainModel.refine_3d`.
- Tests of the core, the representation, the registration and the reconstruction.
- `CITATION.cff` and this changelog.

### Removed

- `PairwiseConfig.verbose`; use the argument `verbose`.
- Unused functions: `reconstruct_bidirectional` (use `reconstruct(bidirectional=True)`), `assemble_simple`, `coarsen_pairs`,
  `direct_kernel_sum`, `cubic_bspline`, `Lattice.membrane_stencils` and `Mesh.size_for`.
- Arguments without effect: `seed` of `plot_correspondence`, `wspace` and `hspace` of `compose`.
- The notebooks are no longer part of the repository.

### Renamed

The order of the arguments is unchanged, so positional calls keep working. There are no aliases for the old names.

| Where | Old | New |
|---|---|---|
| `align_rigid` | `source`, `target`, `cfg` | `source_coords`, `target_coords`, `config` |
| `align_non_rigid` | `R`, `S`, `pi` | `source_posteriors`, `target_posteriors`, `domain_frequencies` |
| `RigidAlignment` | `R`, `t`, `s` | `rotation`, `translation`, `scale` |
| | `source_original`, `last_inlier_pair` | `source_coords`, `inlier_matches` |
| `NonRigidAlignment` | `theta`, `theta_stacked` | `coefficients`, `stacked_coefficients` |
| | `post_lattice`, `post_theta` | `posterior_lattice`, `posterior_coefficients` |
| | `Sigma`, `info`, `prior_grad` | `posterior_covariance`, `information`, `prior_gradient` |
| | `sigma2`, `w`, `nu`, `alpha`, `lam` | `kernel_variance`, `outlier_weight`, `label_noise`, `smoothness`, `tear_weights` |
| | `n`, `m` | `matched_mass`, `matched_sum` |
| | `outlier_prob`, `disp_sd` | `outlier_probability`, `cell_displacement_sd` |
| | `clipped_information`, `deff`, `affine` | `clipped_fraction`, `design_effect`, `affine_parameters` |
| | `history_image`, `history_point` | `image_history`, `point_history` (keys: see below) |
| | `displacement_cov()` | `displacement_covariance()` |
| `StackResult` | `u`, `M`, `u_samples` | `artefact_fields`, `anatomy_fields`, `artefact_samples` |
| | `tau`, `beta`, `eta` | `pair_weights`, `artefact_precision`, `anatomy_precision` |
| | `artefact_scale_um` | `artefact_scale` |
| `Reconstruction` | `lattice0`, `uncertainty()` | `initial_lattice`, `aligned_sd()` |
| | `pair_table()` columns `w`, `nu`, `tau` | `outlier_weight`, `label_noise`, `pair_weight` |
| | `mean_outlier`, `deff`, `inverse_consistency_um` | `mean_outlier_probability`, `design_effect`, `inverse_consistency` |
| `PairwiseConfig` | `w_init`, `w_prior` | `outlier_weight_init`, `outlier_weight_prior` |
| | `nu_init`, `learn_nu` | `label_noise_init`, `learn_label_noise` |
| | `alpha_prior_shape`, `learn_alpha` | `smoothness_prior_shape`, `learn_smoothness` |
| | `k_min`, `k_max` | `min_neighbours`, `max_neighbours` |
| | `point_tol`, `point_gate_tol` | `point_tolerance`, `point_gate_tolerance` |
| `PairwiseConfig` | `weigh_voxel_count` | `weigh_bin_count` |
| `StackConfig` | `info_tol`, `learn` | `information_tolerance`, `learn_precisions` |
| `PairConstraint` | shared fields | as in `NonRigidAlignment` |
| | `inverse_consistency_um` | `inverse_consistency` |
| `assemble` | `slices_coords` | `coords` |
| `chain_alignment` | `K` | `n_sections` |
| `Reconstruction`, `StackResult`, `DomainModel` | `k` (index of a section) | `section` |
| `DomainModel.refine_3d` | `coords3d`, `k` | `coords`, `n_neighbours` |
| `DomainModel`, `DomainConfig` | `k_graph` | `n_neighbours` |
| `knn_graph` | `k` | `n_neighbours` |
| `DomainModel` | `K`, `post_`, `pi_`, `loglik_`, `gmm` | `n_domains`, `posteriors_`, `frequencies_`, `log_likelihoods_`, `mixture_` |
| `Lattice` | `h`, `P` | `spacing`, `n_control` |
| | `basis_cols_vals()`, `refine_theta()` | `basis_entries()`, `refine_coefficients()` |
| | arguments `lo`, `hi`, `theta`, `Sigma` | `lower`, `upper`, `coefficients`, `covariance` |
| `Mesh` | `h` | `pixel_size` |
| Plotting | `model` | `domain_model` (domains) or `representation` (PCA and NMF) |
| | `names`, `sections` (as labels) | `domain_names`, `section_names` |
| | `theta` | `coefficients` |
| `plot_stack_fields` | `u`, `M` | `artefact_fields`, `anatomy_fields` |
| `plot_anatomy_precision` | `eta` | `anatomy_precision` |
| `plot_displacement_quiver` | `scale`, `colorscale` | `arrow_scale`, `scale` |
| `plot_control_points` | `scale` | `arrow_scale` |
| `plot_prior_samples` | `scales` | `deformation_scales` |
| `rigid_trace` | `source`, `target`, keys `R`, `t`, `s` | `source_coords`, `target_coords`, keys `rotation`, `translation`, `scale` |
| `displacement_grid` | key `disp` | `displacement` |

Keys of the histories, which are also the `quantities` of `plot_convergence`:

| History | Old | New |
|---|---|---|
| `RigidAlignment.history` | `scale` | `bin_size` |
| `image_history` | `tau2`, `nfev`, `kappa` | `noise_variance`, `n_evaluations`, `pixels_per_noise_sample` |
| | `P` (control points), `K` | `n_parameters` (two per control point), `n_domains` |
| `point_history` | `iter`, `w`, `nu`, `alpha` | `iteration`, `outlier_weight`, `label_noise`, `smoothness` |
| | `change`, `k`, `min_detJ`, `loglik` | `max_change`, `n_neighbours`, `min_jacobian`, `log_likelihood` |
| | `gate_eA`, `gate_eB` | `energy_image_stage`, `energy_point_stage` |
| `StackResult.history` | `iter`, `beta`, `beta0` | `iteration`, `artefact_precision`, `artefact_ridge` |
| | `eta_mean`, `tau_min`, `tau_mean` | `anatomy_precision_mean`, `pair_weight_min`, `pair_weight_mean` |

Own backends must follow the new argument names of `manta.backend.Backend` and the new keys of the result of `estep_knn`; both are described in
its docstrings.
