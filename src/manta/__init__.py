"""
MANTA: Multi-scale Alignment for N-dimensional Transcriptome Assembly.

Registration of spatial-transcriptomics sections and their assembly into a 3D reconstruction. The names below are the
public interface; figures are in :mod:`manta.plotting`, evaluation measures in :mod:`manta.metrics` and automated pipelines in
:mod:`manta.pipeline`.
"""
from . import metrics, pipeline, plotting
from ._version import __version__
from .backend import available_backends, get_backend, set_backend
from .config import DomainConfig, PairwiseConfig, RepresentationConfig, StackConfig
from .data import Slice
from .domains import DomainModel
from .metrics.truth import registration_error
from .preprocessing import JointRepresentation, center, fit_joint_representation
from .reconstruction.pipeline import PreparedStack, Reconstruction, prepare_stack, reconstruct, register_pair, section_pairs
from .registration import AlignmentWarning, NonRigidAlignment, RigidAlignment, align_non_rigid, align_rigid
from .utils import set_seed


__all__ = [
    "__version__",
    "Slice",
    "RepresentationConfig",
    "DomainConfig",
    "PairwiseConfig",
    "StackConfig",
    "center",
    "fit_joint_representation",
    "JointRepresentation",
    "DomainModel",
    "align_rigid",
    "align_non_rigid",
    "RigidAlignment",
    "NonRigidAlignment",
    "AlignmentWarning",
    "prepare_stack",
    "PreparedStack",
    "section_pairs",
    "register_pair",
    "reconstruct",
    "Reconstruction",
    "registration_error",
    "get_backend",
    "set_backend",
    "available_backends",
    "set_seed",
    "plotting",
    "metrics",
    "pipeline",
]
