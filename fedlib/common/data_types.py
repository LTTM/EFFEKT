"""
Module containing the custom typing definitions used in this work.

Author: Matteo Caligiuri
"""

from pathlib import Path
from typing import Dict, Union

import numpy as np
import numpy.typing as npt
import torch
from omegaconf import DictConfig
from torchvision.transforms.v2 import Compose

# Define what to export
__all__ = [
    "TorchModule",
    "TorchModuleObj",
    "TorchOptim",
    "TorchOptimObj",
    "TorchDevice",
    "NDArrayFloat",
    "PathLike",
    "TransformsDict",
]


# Define custom typing
TorchModule = torch.nn.Module
TorchDevice = torch.device
TorchModuleObj = Union[DictConfig, torch.nn.Module]
TorchOptim = torch.optim.Optimizer
TorchOptimObj = Union[DictConfig, torch.optim.Optimizer]

NDArrayFloat = npt.NDArray[np.float64]

PathLike = Union[Path, str]
TransformsDict = Dict[str, Compose]
