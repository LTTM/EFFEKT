"""
Init file for all the multi-domain modules.

Author: Matteo Caligiuri
"""

from .multi_loader import loader
from .plotting import plt_conf_matrix, plt_self_sim
from .prototypes_handling import (
    create_domains_prototypes,
    load_or_create_domains_prototypes,
)
from .task import inference

__all__ = [
    "create_domains_prototypes",
    "load_or_create_domains_prototypes",
    "loader",
    "plt_conf_matrix",
    "plt_self_sim",
    "inference",
]
