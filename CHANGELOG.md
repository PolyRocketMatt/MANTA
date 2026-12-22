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

### Changed

- `PairwiseConfig.scales` defaults to 1/4, 1/8 and 1/16 of the tissue extent instead of one bin of 0.5 units. Explicit values are
  still given in the unit of the coordinates.
- Defaults are defined once, in `manta.config`. All seeds of the pipeline are 42, and the NMF solver is `"online"` everywhere.
- Progress is shown by default, also in `reconstruct`. `verbose=False` is silent in every function.
- PyTorch, AnnData, tqdm and joblib are requirements.
- Public names are written out; see [Renamed](#renamed).
- The plotting functions are available in `manta.plotting` only, no longer directly in `manta`.

### Added

- Tests of the core, the representation, the registration and the reconstruction.
- `CITATION.cff` and this changelog.

### Removed

- `PairwiseConfig.verbose`; use the argument `verbose`.
- Unused functions: `reconstruct_bidirectional` (use `reconstruct(bidirectional=True)`), `assemble_simple`, `coarsen_pairs`,
  `direct_kernel_sum`, `cubic_bspline`, `Lattice.membrane_stencils` and `Mesh.size_for`.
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
| | `history_image`, `history_point` | `image_history`, `point_history` (keys renamed as well) |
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
| `StackConfig` | `info_tol`, `learn` | `information_tolerance`, `learn_precisions` |
| `DomainModel` | `K`, `post_`, `pi_`, `loglik_`, `gmm` | `n_domains`, `posteriors_`, `frequencies_`, `log_likelihoods_`, `mixture_` |
| `Lattice` | `h`, `P` | `spacing`, `n_control` |
| | `basis_cols_vals()`, `refine_theta()` | `basis_entries()`, `refine_coefficients()` |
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
