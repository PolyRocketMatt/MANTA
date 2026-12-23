"""Pairwise registration of two sections: rigid alignment followed by a non-rigid displacement field."""
from ._checks import AlignmentWarning
from .pairwise_non_rigid import align_non_rigid
from .pairwise_rigid import align_rigid
from .result import NonRigidAlignment, RigidAlignment

__all__ = ["align_rigid", "align_non_rigid", "RigidAlignment", "NonRigidAlignment", "AlignmentWarning"]
