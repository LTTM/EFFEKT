"""
Init file for federated modules.

Author: Matteo Caligiuri
"""

from .server_app import generate_server_fn
from .visualization import plot_label_distributions

__all__ = ["generate_server_fn", "plot_label_distributions"]
