"""
Figures of all steps of MANTA, with Matplotlib (print) and Plotly (interactive).

Every ``plot_*`` function draws at the size of a journal column and accepts ``backend="plotly"``; ``plot_x.panel(...)``
returns the backend-free description, which :class:`Figure` and :func:`compose` combine into larger figures.

>>> from manta import plotting as mp
>>> mp.plot_overlay(result.transform(), result.target_coords)
>>> mp.Figure([mp.plot_jacobian.panel(result), mp.plot_displacement_sd.panel(result)]).save("field")   # pdf, svg, png, html
"""
from ._theme import PALETTES, Theme, domain_colors, domain_palette, get_theme, set_theme
from ._marks import ColorScale, Panel
from ._figure import DOUBLE, SINGLE, Figure, compose, label_panels, panel_grid, plot_function, save_figure, set_style
from ._compute import correspondences, density_level, rigid_trace
from .backends import available_plot_backends, get_plot_backend, set_plot_backend

from .alignment import plot_alignment_steps, plot_density_overlay, plot_error_map, plot_overlay, plot_pairwise
from .diagnostics import (plot_acceptance_test, plot_calibration, plot_convergence, plot_correspondence, plot_entropy, plot_match_residuals,
                          plot_outlier_probability, plot_support, plot_tear_map)
from .displacement import (affine_part, displacement_grid, plot_affine_split, plot_control_points, plot_deformed_grid, plot_displacement_distribution,
                           plot_displacement_heatmap, plot_displacement_quiver, plot_displacement_sd, plot_field_levels, plot_jacobian)
from .domains import (domain_legend, plot_domain_confidence, plot_domain_hierarchy, plot_domain_posterior, plot_domain_profiles, plot_domain_shares,
                      plot_domain_tree, plot_domains, plot_potts_effect)
from .embedding import plot_embedding_components, plot_explained_variance, plot_feature, plot_gene_loadings, plot_section_mixing
from .image import plot_density_levels, plot_robust_weights, plot_schedule
from .parameters import plot_config, plot_learned_parameters, plot_sweep
from .posterior import plot_information_spectrum, plot_posterior_correlation, plot_posterior_samples, plot_prior_samples
from .rigid import plot_rigid_matches, plot_rigid_poses, plot_rigid_residuals, plot_rigid_summary
from .stack import (animate_stack, plot_anatomy_precision, plot_pair_weights, plot_section_errors, plot_stack_3d, plot_stack_fields, plot_stack_sd,
                    plot_stack_traces, plot_trajectories)
from .summary import plot_summary

__all__ = [name for name in dir() if name.startswith("plot_")] + [
    "PALETTES", "Theme", "get_theme", "set_theme", "domain_colors", "domain_palette", "ColorScale", "Panel", "Figure", "SINGLE", "DOUBLE", "compose",
    "panel_grid", "label_panels", "save_figure", "set_style", "correspondences", "density_level", "rigid_trace", "available_plot_backends",
    "get_plot_backend", "set_plot_backend", "displacement_grid", "affine_part", "domain_legend", "animate_stack"]
