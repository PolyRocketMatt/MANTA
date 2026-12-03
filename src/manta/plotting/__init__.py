from ._style import add_colorbar, domain_palette, set_style
from ._layout import compose, label_panels, panel_grid, save_figure

from .alignment import plot_overlay, plot_pairwise, plot_error_map
from .diagnostics import (
    plot_calibration, 
    plot_convergence, 
    plot_entropy,
    plot_outlier_probability,
    plot_support,
    plot_tear_map
)
from .displacement import plot_displacement_heatmap, plot_displacement_quiver, plot_displacement_sd, plot_jacobian
from .domains import domain_legend, plot_domain_hierarchy, plot_domain_posterior, plot_domains
from .embedding import plot_embedding_components, plot_feature
from .stack import animate_stack, plot_pair_weights, plot_section_errors, plot_stack_3d, plot_trajectories
from .summary import plot_summary