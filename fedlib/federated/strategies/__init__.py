"""
Init file for federated strategies.

Author: Matteo Caligiuri
"""

from .effekt import Effekt, get_distill_fn
from .dp_adaptive_clipping import DifferentialPrivacyServerSideAdaptiveClipping
from .dp_fixed_clipping import DifferentialPrivacyClientSideFixedClipping
from .fed_align import FedAlign, get_align_fn
from .fed_hpa import FedHPA
from .utils import (
    get_evaluate_fn,
    get_fit_metrics_aggregation_fn,
    get_on_evaluate_config,
    get_on_fit_config,
    set_strategy,
)

__all__ = [
    "Effekt",
    "get_distill_fn",
    "DifferentialPrivacyServerSideAdaptiveClipping",
    "DifferentialPrivacyClientSideFixedClipping",
    "FedAlign",
    "get_align_fn",
    "FedHPA",
    "get_evaluate_fn",
    "get_fit_metrics_aggregation_fn",
    "get_on_evaluate_config",
    "get_on_fit_config",
    "set_strategy",
]
