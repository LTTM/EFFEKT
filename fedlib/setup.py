"""
Module to set up the general configuration for the computations.

Classes:
    None

Functions:
    set_device: Set the device to use for the computations.
    set_seed: Set the seed for the random number generators.
    set_torch_hubs_cache_dir: Set the cache directory for torch hubs.

Constants:
    None

Exceptions:
    None

Author: Matteo Caligiuri
"""

import os
import random
from pathlib import Path

import numpy as np
import torch

from fedlib.logging import Logger

# Define what to export
__all__ = ["set_device", "set_seed", "set_torch_hubs_cache_dir"]


# Define the logger to use
logger = Logger(name=__name__, level="info").get_logger()


def _get_gpu_index() -> int:
    """
    Get the gpu index used checking also the env variable 'CUDA_VISIBLE_DEVICES'.
    If the variable is set, return the corresponding index based on torch.cuda.current_device(). If not set return directly torch.cuda.current_device().

    Args:
        None

    Returns:
        int: The gpu index to use.
    """

    # If cuda is not available, return -1
    if not torch.cuda.is_available():
        return -1

    # Get torch current device
    current_device = torch.cuda.current_device()

    # Check if the CUDA_VISIBLE_DEVICES environment variable is set
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible_devices is not None:
        # If it is set, use the first available GPU in the list
        return int(cuda_visible_devices.split(",")[current_device])
    else:
        return current_device

def set_device() -> torch.device:
    """
    Set the device to use for the computations.

    Args:
        None
    Returns:
        torch.device: The device to use for the computations.
    """

    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
        device_index = _get_gpu_index()
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Log the device to use
    logger.info("Device set to: %s", device)
    if torch.cuda.is_available():
        logger.info("Using GPU: %s (index: %d)", device_name, device_index)

    return device


def set_seed(seed: int) -> None:
    """
    Set the seed for the random number generators.

    Args:
        seed (int): The seed to use.
    Returns:
        torch.generator: The generator to use.
    """

    # Set the seed for the random number generators
    # Torch
    torch_gen = torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Random
    random.seed(seed)

    # Numpy
    np.random.seed(seed)

    logger.info("Seed set to: %d", seed)

    return torch_gen


def set_torch_hubs_cache_dir(cache_dir: str) -> None:
    """
    Set the cache directory for torch hubs.

    Args:
        cache_dir (str): The cache directory to use.

    Returns:
        None
    """

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(cache_dir)

    logger.info("Torch hubs cache directory set to: %s", cache_dir)
