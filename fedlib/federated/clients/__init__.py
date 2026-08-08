"""
Init file for federated clients.

Author: Matteo Caligiuri
"""

from .base_client_app import BaseClient, generate_client_fn
from .ema_client_app import EMAClient
from .fedprox_client_app import FedProxClient
from .icp_client_app import ICPClient
from .moon_client_app import MoonClient
from .task import test, train
from .utils import get_weights, set_weights

__all__ = [
    "BaseClient",
    "generate_client_fn",
    "EMAClient",
    "FedProxClient",
    "ICPClient",
    "MoonClient",
    "test",
    "train",
    "get_weights",
    "set_weights",
]
