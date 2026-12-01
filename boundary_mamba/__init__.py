"""Boundary-Mamba: dense temporal boundary prediction for video grounding.

This package is intentionally independent from the UVCOM decoder.  It consumes
cached temporal video/text embeddings and predicts a dense start/end field.
"""

from .model import BoundaryMamba
from .losses import BoundaryMambaLoss

__all__ = ["BoundaryMamba", "BoundaryMambaLoss"]
