"""Configuration objects of the registration and reconstruction steps."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Optional

import numpy as np

from numpy.typing import DTypeLike


__all__ = ["RepresentationConfig", "DomainConfig", "PairwiseConfig", "StackConfig", "config_to_dict"]


@dataclass
class RepresentationConfig:
    """Parameters of :func:`manta.fit_joint_representation`."""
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
    """Parameters of :func:`manta.DomainModel`."""
    n_domains: int = 16
    levels: tuple[int,...] = (4, 8)
    beta: float = 1.0
    n_iter: int = 5
    n_features: int = 20
    n_diffusion: int = 2
    k_graph: int = 10
    balanced: bool = False
    max_fit_cells: int = 50_000

    seed: int = 42


@dataclass
class PairwiseConfig:
    """Parameters of :func:`manta.register_pair` (pairwise registration)."""
    
    # Rigid pre-alignment
    scales: tuple[float, ...] | None = None         # bin sizes in coordinate units; None = 1/4, 1/8, 1/16 of the extent
    min_bin_points: int = 16
    min_similarity: float = 0.0
    mutual_match: bool = True
    ransac_min_samples: Optional[int] = None
    ransac_iter: int = 2000
    ransac_threshold: Optional[float] = 0.5
    allow_scaling: bool = False
    weigh_voxel_count: bool = True

    # Transformation model (as fractions of extent)
    lattice_start: float = 0.25         # lattice spacing at the first level
    deformation_scale: float = 0.01     # expected deformation amplitude after affine
    magnitude_scale: float = 0.25       # ridge prior on displacement
    max_control_points: int = 1600      # cap on the lattice size (memory AND time)

    # Stage A - Image likelihood
    schedule: str = "auto"              # "auto": levels derived from cell spacing; "fixed": image_* below
    image_sigma_start: float = 0.08     # first blur width
    image_sigma_floor: float = 2.5      # finest blur width in cell spacings (auto scheduled)
    lattice_per_sigma: float = 4.0      # target lattice spacing / blur width (auto scheduled)
    image_max_domain_level: int = 1     # finest domain hierarchy used by image stage (auto scheduled)
    image_sigmas: tuple[float,...] = (0.08, 0.04)   # fixed schedule: blur widths (as fraction of extent)
    image_refinements: tuple[int,...] = (0, 1)      # fixed schedule: lattice halvings per level
    image_domain_levels: tuple[int,...] = (0, 1)    # fixed schedule: domain hierarchy level per image level
    image_min_sigma: float = 2.0        # fixed schedule: never blur less than this many cell spacings
    affine_stage: bool = True           # global affine fit (image likelihood) before the B-spline levels
    affine_replaces_first_level: bool = True        # coarsest level firs only the affine map (no B-spline update)
    pixels_per_sigma: float = 2.0       
    image_max_iter: int = 100           
    image_outer: int = 3                # alternative there <-> (tau^2)
    image_dof: float = 4.0              # student-t pixel noise (robust to missing tisue); None = Gaussian

    image_precondition: str | None = "level"        # Gauss-Newton preconditioner: "level" = built once per blur width,
                                                    # "outer" = rebuilt at every alternation; None = plain L-BFGS

    # Stage A - Toggles for hard inputs
    rotation_search: bool = False       # exhaustive rotation search before the affine stage
    rotation_range: float = 90.0        # scanned angles [-range; +range] degrees
    rotation_step: float = 1.0          # angular step of the scan (degrees)
    prior_on_residual: bool | None = None   # centre the priors on the global map
    overlap_mask: bool = False          # image likelihood only inside the region imaged in both sections
    overlap_dilation: float = 2.0       # dilation of the overlap mask (blur widths)
    auto_deformation_scale: tuple | None = None # candidate deformation scales chosen by held-out likelihood
    auto_holdout: float = 0.1           # fraction of target blocks (or cells) held out
    auto_holdout_block: float | None = 0.08 # block size (as fraction of extent); None = random cells
    auto_seed: int = 42

    # Stage B - Point likelihood
    point_mode: str = "auto"            # "auto": keep stage B only if it does not degrade finest image fit
    point_gate_tol: float = 0.10        # tolerated relative increase of the image data term
    point_refinements: int = 0          # extra lattice halvings for the point stage
    point_domain_level: int = 1         # domain level used by point stage
    point_sigma_start: float = 2.0      # initial sigma in cell spacings
    point_sigma_min: float = 0.5        # floor for sigma in cell spacings
    point_max_iter: int = 25            
    point_tol: float = 0.01             # stop when the largest displacement change < tol * spacing

    w_init: float = 0.05                
    w_prior: tuple[float,float] = (1.0, 10.0)       # Beta(a, b) prior on the outlier weight

    nu_init: float = 0.2
    learn_nu: bool = True

    alpha_prior_shape: float = 1.0
    learn_alpha: bool = True

    tears: bool = False
    tears_dof: float = 1.0

    k_min: int = 8
    k_max: int = 64

    fold_threshold: float = 0.1

    # Posterior
    deflate_information: bool = True                # divice the observed information by the spatial design effect
    max_posterior_points: int = 1200                # posterior on the finest lattice levels with at most this many points
    use_domains: bool = True

    # General
    seed: int = 42


@dataclass
class StackConfig:
    """Parameters of :func:`manta.assemble` (stack assembly)."""
    
    n_iter: int = 5
    n_samples: int = 8
    artefact_scale: float = 0.02        # expected artefact amplitude (as fraction of extent) -> beta
    ridge_scale: float | None = None    # prior scale of the artefact magnitude (as fraction of extent); None = artefact_scale
    learn_ridge: bool = False           # learn beta0 by CAVI (off: with robust pair weights it can collapse u -> 0;
                                        # affne/rigid artefacts carry no bending energy, so beta0 is their only prior)
    anatomy_scale: float = 0.05         # expected anatomical displacement along the stack -> eta
    anatomy_spatial: float = 0.1        # spatial smoothness of anatomy relative to beta
    pair_dof: float = 4.0               # nu_pof the robust pair weights
    robust: bool = True
    auto_scales: bool = False           # REFINEMENT: artefact scale from the second differences of adjacent pair fields
    calibrate: bool = False             # REFINEMENT: inflate posterior samples by the pair-misfit dispersion
    solver: str = "lu"                  # REFINEMENT: "cg" = preconditioned conjugate gradients (memory-light)
    info_tol: float = 1e-3              # drop information entries below info_tol * max|diag|
    learn: bool = True

    seed: int = 42


def config_to_dict(cfg) -> dict:
    """Plain-dict view of a configuration."""
    return asdict(cfg)