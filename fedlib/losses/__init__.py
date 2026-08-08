"""
Init file for losses module.

Authors: Matteo Caligiuri
         Francesco Barbato
"""

from .cosine_similarity_loss import CosineSimilarityLoss
from .cross_entropy import CrossEntropyLoss
from .msiw import MSIW
from .vector_reconstruction_loss import VectorReconstructionLoss

__all__ = [
    "CosineSimilarityLoss",
    "VectorReconstructionLoss",
    "CrossEntropyLoss",
    "MSIW",
]
