"""Configuration objects of the registration and reconstruction steps."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from numpy.typing import DTypeLike


__all__ = ["RepresentationConfig", "DomainConfig", "PairwiseConfig", "StackConfig", "config_to_dict"]


@dataclass
class RepresentationConfig:
    """
    Parameters of :func:`manta.fit_joint_representation`.

    Attributes
    ----------
    n_pcs : int
        Number of principal components.
    n_nmf : int
        Number of NMF factors.
    max_fit_cells : int
        Largest number of cells, pooled over all sections, used to fit the model.
    normalized_input : bool
        The expression is already normalised: skip the library-size normalisation and log1p.
    target_sum : float
        Library size of every cell after normalisation.
    nmf_solver : {"online", "sklearn"}
        "online" is the mini-batch solver in PyTorch, "sklearn" is :class:`sklearn.decomposition.NMF`.
    nmf_kwargs : dict or None
        Further arguments of the online solver, for example ``max_epochs`` or ``batch_size``.
    nmf_max_iter : int
        Largest number of iterations of the scikit-learn solver.
    nmf_tolerance : float
        Stopping tolerance of the scikit-learn solver.
    chunk_size : int
        Number of cells embedded at once.
    dtype : dtype
        Data type of the embeddings; ``np.float32`` halves their memory.
    nnls_iter : int
        Iterations of the projection of cells onto the NMF dictionary.
    seed : int
        Seed of the subsample, the randomised SVD and the NMF.
    """

    n_pcs: int = 30
    n_nmf: int = 12
    max_fit_cells: int = 50_000
    normalized_input: bool = False
    target_sum: float = 1e4
    nmf_solver: Literal["sklearn", "online"] = "online"
    nmf_kwargs: dict | None = None
    nmf_max_iter: int = 400
    nmf_tolerance: float = 1e-4
    chunk_size: int = 100_000
    dtype: DTypeLike = np.float64
    nnls_iter: int = 200

    seed: int = 42


@dataclass
class DomainConfig:
    """
    Parameters of :class:`manta.DomainModel`.

    Attributes
    ----------
    n_domains : int
        Number of domains at the finest level (components of the Gaussian mixture).
    levels : tuple of int
        Numbers of domains of the coarser hierarchy levels. The finest level is always added.
    beta : float
        Coupling of the Potts model; larger values give smoother domains, 0 switches the smoothing off.
    n_iter : int
        Mean-field iterations of the Potts model.
    n_features : int
        Number of principal components of the pooled features that the mixture is fitted on.
    n_diffusion : int
        Random-walk steps over which the embeddings are diffused on the spatial graph.
    n_neighbours : int
        Number of neighbours in the spatial graph.
    balanced : bool
        Build the hierarchy with size-aware merges, which avoid one very large coarse domain, instead of Ward linkage.
    max_fit_cells : int
        Largest number of cells, pooled over all sections, used to fit the mixture.
    seed : int
        Seed of the subsample and the mixture.
    """

    n_domains: int = 16
    levels: tuple[int, ...] = (4, 8)
    beta: float = 1.0
    n_iter: int = 5
    n_features: int = 20
    n_diffusion: int = 2
    n_neighbours: int = 10
    balanced: bool = False
    max_fit_cells: int = 50_000

    seed: int = 42


@dataclass
class PairwiseConfig:
    """
    Parameters of :func:`manta.align_rigid` and :func:`manta.align_non_rigid`.

    Lengths are given relative to the tissue extent (the larger side of the bounding box) or to the cell spacing (the
    median nearest-neighbour distance), as stated for every field.

    Attributes
    ----------
    scales : tuple of float or None
        Rigid alignment: bin sizes of the passes, in coordinate units. None uses 1/4, 1/8 and 1/16 of the extent.
    min_bin_points : int
        Smallest number of cells of a bin that takes part in the matching.
    min_similarity : float
        Smallest cosine similarity of two matched bins.
    mutual_match : bool
        Keep only pairs of bins that are each other's best match.
    ransac_min_samples : int or None
        Matches drawn per RANSAC trial. None draws 3. Passes with fewer matches are skipped.
    ransac_iter : int
        Number of RANSAC trials.
    ransac_threshold : float or None
        Largest residual of an inlier, in bin sizes. None uses a tenth of the median distance of the matched target
        bins from their centre.
    allow_scaling : bool
        Estimate an isotropic scale in addition to the rotation and translation.
    weigh_bin_count : bool
        Weight every match by the number of cells in the smaller of its two bins in the final fit of a pass.
    rigid_refinement : bool
        Refine the rotation and translation after the passes, by comparing local mean embeddings on the overlap.
    pose_search : bool
        Also search over all rotations and shifts, and use the pose at which the sections agree best. Otherwise the pose
        of the passes is used.
    pose_search_step : float
        Step of the rotations of the search, in degrees.
    pose_candidates : int
        Number of poses of the search that are refined and compared with the pose of the passes.
    refinement_max_shift : float
        Largest median distance by which the refinement may move the overlap, in bin sizes of the last pass. A larger
        move is rejected.
    lattice_start : float
        Spacing of the initial lattice of control points, as a fraction of the extent.
    deformation_scale : float
        Expected amplitude of the deformation that remains after the affine map, as a fraction of the extent. It sets
        the smoothness (bending precision) of the displacement field.
    magnitude_scale : float
        Prior standard deviation of the displacement of a control point (ridge prior), as a fraction of the extent.
    max_control_points : int
        Largest number of control points that the "auto" schedule refines the lattice to; it bounds memory and time.
    schedule : {"auto", "fixed"}
        "auto" derives the levels of the image stage from the extent and the cell spacing; "fixed" takes them from
        ``image_sigmas``, ``image_refinements`` and ``image_domain_levels``.
    image_sigma_start : float
        "auto" schedule: first (widest) blur width, as a fraction of the extent. It is halved from level to level.
    image_sigma_floor : float
        "auto" schedule: lower limit of the blur width, in cell spacings.
    lattice_per_sigma : float
        "auto" schedule: lattice spacing aimed at, in blur widths.
    image_max_domain_level : int
        "auto" schedule: index of the finest domain level used by the image stage (0 is the coarsest).
    image_sigmas : tuple of float
        "fixed" schedule: blur width of every level, as a fraction of the extent.
    image_refinements : tuple of int
        "fixed" schedule: number of halvings of the initial lattice spacing at every level.
    image_domain_levels : tuple of int
        "fixed" schedule: index of the domain level used at every level.
    image_min_sigma : float
        "fixed" schedule: smallest blur width, in cell spacings.
    affine_stage : bool
        Fit a global affine map with the image likelihood before the B-spline levels.
    affine_replaces_first_level : bool
        Fit only the affine map at the first level, without a B-spline update, if there is more than one level.
    pixels_per_sigma : float
        Pixels of the density images per blur width.
    image_max_iter : int
        Largest number of L-BFGS iterations per alternation.
    image_outer : int
        Alternations per level between the field and the noise variance with the robust pixel weights.
    image_dof : float or None
        Degrees of freedom of the Student-t pixel noise, which is robust to missing tissue. None is Gaussian noise.
    image_precondition : {"level", "outer"} or None
        Gauss-Newton preconditioner of L-BFGS: built once per blur width ("level") or at every alternation ("outer").
        None is plain L-BFGS.
    rotation_search : bool
        Scan global rotations exhaustively before the affine stage.
    rotation_range : float
        Rotations from ``-rotation_range`` to ``+rotation_range`` are scanned, in degrees.
    rotation_step : float
        Step of the scan, in degrees.
    prior_on_residual : bool or None
        Centre the priors on the fitted global map, so that only the residual deformation is penalised. None does so if
        ``rotation_search`` is on.
    partial_overlap : {"auto", "always", "never"}
        Settings for partial overlaps: ``overlap_mask`` is switched on and ``magnitude_scale`` is lowered to
        ``partial_magnitude_scale``. "auto" does so if the overlap is low, unless a quick test shows that the domains
        agree better without; it leaves the settings alone if ``overlap_mask`` or ``rotation_search`` is on.
    partial_overlap_below : float
        Overlap below which "auto" acts: the share of the cells that lie on tissue of the other section, for the section
        where it is smaller.
    partial_magnitude_scale : float
        Largest ``magnitude_scale`` of the settings for partial overlaps.
    overlap_mask : bool
        Evaluate the image likelihood only in the region imaged in both sections. The region is determined at the start
        of every level.
    overlap_dilation : float
        Margin added around the overlap region, in blur widths of the level.
    auto_deformation_scale : tuple of float or None
        Candidate values of ``deformation_scale``; the one with the highest held-out likelihood is used. None uses
        ``deformation_scale`` itself.
    auto_holdout : float
        Fraction of the target blocks (or cells) held out to compare the candidates.
    auto_holdout_block : float or None
        Side of the held-out blocks, as a fraction of the extent of the target. None holds out random cells.
    auto_seed : int
        Seed of the held-out selection.
    point_mode : {"auto", "always", "never"}
        Point stage: "auto" keeps its result only if the domains agree in the overlap as well as after the image stage, "always" keeps it
        without this check and "never" skips the stage.
    point_gate_tolerance : float
        Relative increase of the domain mismatch in the overlap that the check of "auto" tolerates.
    point_refinements : int
        Additional halvings of the lattice spacing for the point stage.
    point_domain_level : int
        Index of the domain level used by the point stage (0 is the coarsest).
    point_sigma_start : float
        Initial kernel width of the point likelihood, in cell spacings.
    point_sigma_min : float
        Smallest kernel width of the point likelihood, in cell spacings.
    point_max_iter : int
        Largest number of EM iterations.
    point_tolerance : float
        Stop when no cell moves by more than this between two iterations, in cell spacings.
    outlier_weight_init : float
        Initial weight of the outlier component. It stays fixed when no domains are used.
    outlier_weight_prior : tuple of float
        Parameters (a, b) of the Beta prior of the outlier weight.
    label_noise_init : float
        Initial label noise, the probability that a domain label carries no information.
    learn_label_noise : bool
        Update the label noise in every EM iteration.
    smoothness_prior_shape : float
        Shape of the Gamma prior of the smoothness. The mean of the prior follows from ``deformation_scale``.
    learn_smoothness : bool
        Update the smoothness in every EM iteration.
    tears : bool
        Let the bending penalty weaken locally, so that the field can tear.
    tears_dof : float
        Degrees of freedom of the tear weights; smaller values allow sharper tears.
    min_neighbours, max_neighbours : int
        Limits of the number of candidate source cells per target cell in the E-step.
    fold_threshold : float
        The prior is stiffened while the Jacobian determinant at a source cell is below this value; 0 is a fold.
    deflate_information : bool
        Divide the observed information by the spatial design effect of the residuals.
    max_posterior_points : int
        The posterior is computed on the finest lattice with at most this many control points. 0 leaves it out, which
        saves time if only the positions are needed.
    use_domains : bool
        Use the domain posteriors, if given. Otherwise only the positions of the cells are matched.
    seed : int
        Seed of RANSAC and of the cells drawn for the pose search and the test of the settings for partial overlaps.
    """

    # Rigid pre-alignment
    scales: tuple[float, ...] | None = None
    min_bin_points: int = 16
    min_similarity: float = 0.0
    mutual_match: bool = True
    ransac_min_samples: int | None = None
    ransac_iter: int = 2000
    ransac_threshold: float | None = 0.5
    allow_scaling: bool = False
    weigh_bin_count: bool = True
    rigid_refinement: bool = True
    refinement_max_shift: float = 2.0
    pose_search: bool = True
    pose_search_step: float = 6.0
    pose_candidates: int = 5

    # Transformation model
    lattice_start: float = 0.25
    deformation_scale: float = 0.01
    magnitude_scale: float = 0.25
    max_control_points: int = 1600

    # Stage A: image likelihood
    schedule: str = "auto"
    image_sigma_start: float = 0.08
    image_sigma_floor: float = 2.5
    lattice_per_sigma: float = 4.0
    image_max_domain_level: int = 1
    image_sigmas: tuple[float, ...] = (0.08, 0.04)
    image_refinements: tuple[int, ...] = (0, 1)
    image_domain_levels: tuple[int, ...] = (0, 1)
    image_min_sigma: float = 2.0
    affine_stage: bool = True
    affine_replaces_first_level: bool = True
    pixels_per_sigma: float = 2.0
    image_max_iter: int = 100
    image_outer: int = 3
    image_dof: float | None = 4.0
    image_precondition: str | None = "level"

    # Stage A: options for difficult inputs
    rotation_search: bool = False
    rotation_range: float = 90.0
    rotation_step: float = 1.0
    prior_on_residual: bool | None = None
    partial_overlap: str = "auto"
    partial_overlap_below: float = 0.9
    partial_magnitude_scale: float = 0.02
    overlap_mask: bool = False
    overlap_dilation: float = 2.0
    auto_deformation_scale: tuple[float, ...] | None = None
    auto_holdout: float = 0.1
    auto_holdout_block: float | None = 0.08
    auto_seed: int = 42

    # Stage B: point likelihood
    point_mode: str = "auto"
    point_gate_tolerance: float = 0.10
    point_refinements: int = 0
    point_domain_level: int = 1
    point_sigma_start: float = 2.0
    point_sigma_min: float = 0.5
    point_max_iter: int = 25
    point_tolerance: float = 0.01

    outlier_weight_init: float = 0.05
    outlier_weight_prior: tuple[float, float] = (1.0, 10.0)

    label_noise_init: float = 0.2
    learn_label_noise: bool = True

    smoothness_prior_shape: float = 1.0
    learn_smoothness: bool = True

    tears: bool = False
    tears_dof: float = 1.0

    min_neighbours: int = 8
    max_neighbours: int = 64

    fold_threshold: float = 0.1

    # Posterior
    deflate_information: bool = True
    max_posterior_points: int = 1200
    use_domains: bool = True

    # General
    seed: int = 42


@dataclass
class StackConfig:
    """
    Parameters of the stack assembly, :func:`manta.reconstruction.stack.assemble`.

    Attributes
    ----------
    n_iter : int
        Iterations over the fields, the precisions and the pair weights.
    n_samples : int
        Posterior samples drawn in every iteration; those of the last one are returned.
    artefact_scale : float
        Expected amplitude of the sectioning artefacts, as a fraction of the extent (``StackResult.artefact_scale`` is
        in the units of the coordinates).
    ridge_scale : float or None
        Prior standard deviation of the artefact displacement of a control point, as a fraction of the extent. None
        uses ``artefact_scale``, and so does ``auto_scales``.
    learn_ridge : bool
        Learn the ridge precision of the artefacts as well. With robust pair weights it can grow until the artefacts
        vanish; affine artefacts carry no bending energy, so the ridge is their only prior.
    anatomy_scale : float
        Expected amplitude of the anatomical displacement along the stack, as a fraction of the extent.
    anatomy_spatial : float
        Bending precision of the anatomy relative to the initial bending precision of the artefacts.
    pair_dof : float
        Degrees of freedom of the robust pair weights; smaller values downweight inconsistent pairs more.
    robust : bool
        Use robust pair weights. Otherwise all pairs have weight 1.
    auto_scales : bool
        Estimate the artefact scale from the second differences of adjacent pair fields.
    calibrate : bool
        Inflate the posterior samples by the dispersion of the pair misfit.
    solver : {"lu", "cg"}
        Sparse LU factorisation, or preconditioned conjugate gradients, which need less memory.
    information_tolerance : float
        Entries of a pair information matrix below this fraction of its largest diagonal entry are dropped.
    learn_precisions : bool
        Learn the precisions of the artefacts and the anatomy.
    seed : int
        Seed of the posterior samples.
    """

    n_iter: int = 5
    n_samples: int = 8
    artefact_scale: float = 0.02
    ridge_scale: float | None = None
    learn_ridge: bool = False
    anatomy_scale: float = 0.05
    anatomy_spatial: float = 0.1
    pair_dof: float = 4.0
    robust: bool = True

    # Refinements
    auto_scales: bool = False
    calibrate: bool = False
    solver: str = "lu"

    information_tolerance: float = 1e-3
    learn_precisions: bool = True

    seed: int = 42


def config_to_dict(config) -> dict[str, Any]:
    """
    Fields of a configuration as a dictionary.

    Parameters
    ----------
    config : RepresentationConfig, DomainConfig, PairwiseConfig or StackConfig
        Configuration to convert.

    Returns
    -------
    dict
        Values by field name, in the order of the fields.
    """
    return asdict(config)
