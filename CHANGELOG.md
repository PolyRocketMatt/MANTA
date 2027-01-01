# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

This version aligns two sections automatically and writes a quality-control report about the result. **With the default settings, the
results of the existing functions do not change.**

### Added

- `manta.pipeline`, automated pipelines that choose their settings from the data and record every decision:
  - `manta.pipeline.align(source, target)` aligns two sections given as AnnData or `Slice`. It finds the positions and the raw counts, matches
    the genes by name, and runs all steps up to the non-rigid alignment. `aligned` holds the positions in the frame of the target as it was
    given, and `transform()` moves any other points of the source.
  - A setting keeps its default unless a rule has a reason to change it: sections with few cells get fewer domains and larger bins, and the
    input pose is kept if the sections agree better there than after the rigid alignment. Values set by hand always win. `decisions` lists
    every setting with its origin and reason.
  - `verdict` is "passed", "review" or "failed", `reasons` says why, and `checks` lists all measurements with their limits. An
    `AlignmentWarning` is issued unless the verdict is "passed". "passed" means that no sign of a failure was found, not that the alignment is
    proven to be right.
  - `Pipeline`, `Step` and `PipelineRun` are the parts from which other pipelines can be built. The steps up to the domains work on any number
    of sections.
- A flexibility test in the pipeline, because a displacement field that is too stiff can fail without any other sign. The fit with the default
  `deformation_scale` learns from the cells how flexible the field should be. Only if this is more than 8 times the setting, or if
  the fit learned nothing, three values are compared on held-out cells. The stiffest one that explains them about as well as the best is used.
  - This saves most of the run time if the default is flexible enough: for two mouse-brain sections on a GPU, the non-rigid step took 17 s
    instead of 61 s with a comparison every time. If the comparison is needed, the first fit comes on top.
  - The limit was calibrated on one artificially warped mouse-brain section, so a much stronger warp can pass unnoticed.
- A quality-control report, `report("report.html")`: one HTML file that works offline. It needs the `plotly` extra.
  - It shows the verdict, all checks with their limits, the run time and the use of CPU, memory and GPU of every step, figures, all settings
    with their reasons, and an animation of the alignment.
  - A button exports all of it as a zip file: the page, the figures (SVG, PNG), the animation (MP4, if the browser can write videos), the
    tables (CSV) and the records (JSON).
- `provenance()` of a pipeline run returns how the result came about: every version of the data, identified by the SHA-256 of its content, and
  the steps and settings that made it, in the PROV-JSON format of the W3C. The report shows it as a graph. `manta.pipeline.fingerprint` tells
  whether data is the one that a record names.
- `NonRigidAlignment.checks["flexibility"]`, the learned flexibility relative to `deformation_scale`. A value far above 1 means that the
  field was set too stiff.
- `selection` and `partial_overlap` of `NonRigidAlignment` hold the run time of these tests in `seconds`.
- `manta.plotting.plot_slices` draws several slices side by side at the same scale, with one colour per slice.
- `plot_rigid_matches(arrows=True)` draws every match as an arrow from the source to the target.
- `manta.plotting.SPECTRUM`, eight colours that fit together, and a gradient from each of them to one common grey. `shades("blue", 5)` gives steps
  for lines and bars. The gradients are also Matplotlib colour maps, `"manta_blue"` to `"manta_gold"`, and `"manta_spectrum"` runs through all
  hues. It is meant for positions in an order, such as sections, and not for magnitudes.
- Tests of the pipeline and the report. The tests and a style check with `ruff` run on GitHub for `main`.

### Changed

- `PairwiseConfig(max_posterior_points=0)` leaves out the posterior, which saves time if only the positions are needed. The uncertainties are
  then NaN or `None`. Before, 0 computed the posterior on the coarsest lattice.
- `auto_deformation_scale` compares its candidates without their posterior, which is faster. The scores are the same.
- Figures have new colours. The theme uses blue, magenta, green and orange of the spectrum instead of navy, brick, sky and sand. Domains, and
  categories in 3D, have the default colours of scanpy. At a coarser level of the hierarchy, a merged domain has the colour of its largest part.

### Removed

- `manta.plotting.PALETTES` with the palettes "clay", "coast" and "dusk"; use `SPECTRUM` and `shades`.

## [2.2.0] - Released

This version aligns sections that overlap only in part, warns about alignments that may have failed, and renders stacks in 3D.
**With the default settings, rigid results change**, and so do reconstructions. Non-rigid results change mainly if the sections overlap
only in part.

### Added

- Rigid alignment:
  - `PairwiseConfig.pose_search` (on by default) also compares the sections at all rotations and shifts, and uses the pose at which they
    agree best. This helps if the sections share little tissue, or if the tissue looks similar at several poses. See also
    `pose_search_step` and `pose_candidates`.
  - `PairwiseConfig.rigid_refinement` (on by default) adjusts the rotation and the shift after the passes, by comparing local mean
    embeddings where both sections have tissue. `refinement_max_shift` limits the move.
  - `RigidAlignment.search` and `RigidAlignment.refinement` report both steps.
- Non-rigid alignment: `PairwiseConfig.partial_overlap` selects settings for partial overlaps, which keep the source closer to its rigid
  pose. `"auto"` (default) uses them if the overlap is below `partial_overlap_below`, unless a quick test shows that the domains agree
  better without them. `"always"` and `"never"` skip the test. `partial_magnitude_scale` sets how close the source stays, and
  `NonRigidAlignment.partial_overlap` reports the choice.
- `manta.AlignmentWarning`, issued if an alignment may have failed: the rigid pose is ambiguous, the non-rigid step moved the whole
  source far, the domains agree less than before, or the sections hardly overlap. The messages are also in `failures` of both results,
  and the measurements in `NonRigidAlignment.checks`. For a stack, the warning names the pair of sections.
- `NonRigidAlignment.source_in_overlap` and `target_in_overlap`, the cells that lie on tissue of the other section.
- 3D rendering in `manta.plotting`:
  - `Tissue3D` draws a stack as a density of cells inside a glass hull. It can be cut, mirrored, pulled apart into slabs or shown as a
    virtual section in any direction. `Plane` describes a cut, and `Surface` encloses a structure.
  - `plot_tissue_3d` and `plot_tissue_sections` make figures of it, and `cell_style` colours the cells by category or value.
  - `turntable` and `sweep` make the pictures of an animation, and `save_animation` writes them as `.gif` or `.mp4` (needs `ffmpeg`).
- Tests of partial overlaps and of the 3D rendering.

### Changed

- The rigid alignment runs the pose search and the refinement after the passes, for 2D coordinates.
  `PairwiseConfig(pose_search=False, rigid_refinement=False)` restores the rigid alignment of 2.1.0.
- If all passes of the rigid alignment are skipped, the pose comes from the search. It is the identity only if the search finds none.
- The point stage describes only the overlap of the sections. Before, source cells without a counterpart made the other cells look like
  outliers. `outlier_weight` now refers to the target cells in the overlap, and `support` is relative to the mean of the source cells in
  the overlap.
- `point_mode="auto"` keeps the result of the point stage if the domains agree as well in the overlap as after the image stage. Before, it
  compared the misfit of the density images. `point_gate_tolerance` is now the tolerated increase of the domain mismatch, and
  `plot_acceptance_test` shows this mismatch. In `point_history`, `mismatch_image_stage` and `mismatch_point_stage` therefore replace
  `energy_image_stage` and `energy_point_stage`.

### Fixed

- With `overlap_mask=True`, the noise level of the image stage was also estimated from pixels outside the overlap.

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
