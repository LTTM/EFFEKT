"""
This module contains utility functions for the federated learning process.

Classes:
    None

Functions:
    get_weights: Function to get the weights of a model.
    set_weights: Function to set the weights of a model.

Constants:
    None

Exceptions:
    None

Author: Matteo Caligiuri
"""

from collections import OrderedDict
from copy import deepcopy as copy
from typing import List
from typing import OrderedDict as OrderedDictType

import numpy as np
import torch

# Define the element to export
__all__ = ["get_weights", "set_weights"]


# Constants
ALLOWED_MODEL_KEYS = {"model", "head"}


def get_weights(net: OrderedDictType[str, torch.nn.Module]) -> List[np.ndarray]:
    """
    Function to get the weights of a model.

    Args:
        net (OrderedDict[str, torch.nn.Module]): The model to get the weights from.
            The key is the name of the model and the value is the model itself.

    Returns:
        Dict[str, List[np.ndarray]]: The weights of the model.
            The key is the name of the model and the value is the list of weights
    """

    params = []
    for model in net.values():
        params += [param.cpu().numpy() for param in model.state_dict().values()]
    return params


def set_weights(
    net: OrderedDictType[str, torch.nn.Module], parameters: List[np.ndarray]
) -> None:
    """
    Function to set the weights of a model.

    Args:
        net (OrderedDict[str, torch.nn.Module]): The model to set the weights to.
            The key is the name of the model and the value is the model itself.
        parameters (List[np.ndarray]): The weights to set to the model.

    Returns:
        None
    """

    # Check that the model keys are accepted
    assert set(net.keys()).issubset(
        ALLOWED_MODEL_KEYS
    ), f"Invalid model keys found: {set(net.keys()) - ALLOWED_MODEL_KEYS}"

    # Copy the parameters to avoid modifying the original list
    parameters = copy(parameters)

    # Load the parameters in the correspondet state_dict
    # if model load the first <model_params> parameters
    # if head load the last <head_params> parameters
    if "model" in net:
        param_dict = OrderedDict()
        for i, param_name in enumerate(net["model"].state_dict()):
            param_dict[param_name] = torch.tensor(parameters[i])
        net["model"].load_state_dict(param_dict, strict=True)
    if "head" in net:
        param_dict = OrderedDict()
        shift = len(parameters) - len(net["head"].state_dict())
        for i, param_name in enumerate(net["head"].state_dict()):
            param_dict[param_name] = torch.tensor(parameters[shift + i])
        net["head"].load_state_dict(param_dict, strict=True)
