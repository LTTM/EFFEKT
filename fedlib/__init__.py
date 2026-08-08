"""
Init file for the fedlib package.

Author: Matteo Caligiuri
"""

## Import general modules
import logging
import os

from .decorators import get_dts, get_no_embeddings_strategies

## Set the necessary environment variables
# Matplotlib
# Set the backend for matplotlib to TkAgg
# This is needed to avoid that the debugger over the ssh connection crashes
# os.environ["MPLBACKEND"] = "TkAgg"  # pylint: disable=wrong-import-position

# RAY
# Allow to print the same log multiple times
os.environ["RAY_DEDUP_LOGS"] = "0"  # pylint: disable=wrong-import-position
os.environ["RAY_COLOR_PREFIX"] = "1"  # pylint: disable=wrong-import-position
# Enable ray debug mode
ray_debug = os.environ.get("RAY_DEBUG", "0")  # pylint: disable=wrong-import-position
if ray_debug == "1":
    os.environ["RAY_DEBUG"] = "1"  # pylint: disable=wrong-import-position
    os.environ["RAY_DEBUG_POST_MORTEM"] = "1"  # pylint: disable=wrong-import-position
else:
    os.environ["RAY_DEBUG"] = "0"
    os.environ["RAY_DEBUG_POST_MORTEM"] = "0"

## Uniform flwr logging
# Remove ONLY duplicate console handlers from flwr logger
# The file handler on root logger will capture all flwr logs
flwr_logger = logging.getLogger("flwr")

# Get root logger handlers to check what's already there
root_logger = logging.getLogger()
root_has_console = any(
    isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
    for h in root_logger.handlers
)

# If root logger already has console handler, remove flwr's console handlers
# to avoid duplicate output on console
if root_has_console:
    for handler in list(flwr_logger.handlers):
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            flwr_logger.removeHandler(handler)

# Set flwr logger to propagate to root (so file handler catches everything)
flwr_logger.propagate = True


__all__ = ["get_dts", "get_no_embeddings_strategies"]
