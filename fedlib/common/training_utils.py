"""
Module containing utility functions that could be usefull for all the trainer modules.

Classes:
    None

Functions:
    set_optimizer: Check if the module2train is allowed and load the corresponding optimizer.
    set_train_mode: Set the modules in training mode according to the module2train.
    set_eval_mode: Set all the modules in eval mode.
    normalize_tensor: Normalize a tensor to have norm 1.
    clean_grad: Clean gradients by replacing NaN and Inf values with 0 and normalizing the gradient.
    extract_prototypes: Extract and compute prototypes for a given dataset.

Constants:
    None

Exceptions:
    ValueError: If the module2train is not allowed.
    ValueError: If the mode is not 'train' or 'eval'.

Author: Matteo Caligiuri
        Francesco Barbato
"""

from typing import Dict, Optional, Union

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from tqdm import tqdm

from fedlib.common.data_types import TorchModule, TorchOptimObj
from fedlib.constants import ALLOWED_MODULE2TRAIN
from fedlib.logging import Logger

# Define what to export
__all__ = [
    "set_optimizer",
    "set_train_mode",
    "set_eval_mode",
    "normalize_tensor",
    "clean_grad",
    "extract_prototypes",
]

# Define the logger with the same format as main.py
logger = Logger(name=__name__, level="info").get_logger()


def set_optimizer(
    model: TorchModule,
    head: Union[TorchModule, Dict[str, TorchModule]],
    optimizer: TorchOptimObj,
    module2train: Optional[str] = None,
    lr: Optional[float] = None,
) -> torch.optim.Optimizer:
    """
    Check if the module2train is allowed.
    Then load the corresponding optimizer.

    Args:
        model (TorchModule): The model to train.
        head (Union[TorchModule, Dict[str, TorchModule]]): The head of the model.
            Or a dict containing the different heads of the model.
        optimizer (TorchOptimObj): The optimizer to use for the training.
            (Not initialized)
        module2train (Optional[str]): The module to train.
            Default is None -> load everything.
        lr (Optional[float]): The learning rate to use for the optimizer
            It will override the learning rate in the optimizer.
            Default is None.

    Raises:
        ValueError: If the module2train is not allowed.

    Returns:
        Tuple[torch.optim.Optimizer, str]: The optimizer and the string containing
            the module to train.
    """

    if module2train in ["all", "head"]:
        if isinstance(head, dict):
            head_params = []
            for h in head.values():
                head_params += [p for p in h.parameters() if p.requires_grad]
        else:
            head_params = [p for p in head.parameters() if p.requires_grad]

    # Set the correct model parameters in the optimizer
    if module2train == "all" or module2train is None:
        # Define a param_group for model and head
        params = [p for p in model.parameters() if p.requires_grad] + head_params
    elif module2train == "main":
        # Define a param_group for just the model
        params = [p for p in model.parameters() if p.requires_grad]
    elif module2train == "head":
        # Define a param_group for just the head
        params = head_params
    else:
        raise ValueError(f"module2train must be one of {ALLOWED_MODULE2TRAIN}")

    # Define the optimizer
    if isinstance(optimizer, DictConfig) and lr is not None:
        optimizer = instantiate(optimizer, lr=lr, params=params)
    elif isinstance(optimizer, DictConfig):
        optimizer = instantiate(optimizer, params=params)
    else:
        optimizer = optimizer(lr=lr, params=params)

    return optimizer, module2train


def set_train_mode(
    model: TorchModule,
    head: Union[TorchModule, Dict[str, TorchModule]],
    module2train: str,
    *args: Optional[TorchModule],
    **kwargs: Optional[TorchModule],
) -> None:
    """
    Set the modules in training or eval mode according to the module2train

    Args:
        model (TorchModule): The client model.
        head (Union[TorchModule, Dict[str, TorchModule]]): The head of the model.
            Or a dict containing the different heads of the model.
        module2train (str): The module to train.
        *args: Optional[TorchModule]: Additional modules to train.
        **kwargs: Optional[TorchModule]: Additional modules to train.

    Returns:
        None
    """

    # Set main model and head to train mode
    if module2train == "all":
        model.train()
        _set_head_mode(head, "train")
    elif module2train == "main":
        model.train()
        _set_head_mode(head, "eval")
    elif module2train == "head":
        model.eval()
        _set_head_mode(head, "train")
    else:
        raise ValueError(f"module2train must be one of {ALLOWED_MODULE2TRAIN}")

    # Set additional modules to train mode after checking that they are instances of TorchModule
    if args is not None and all(isinstance(m, TorchModule) for m in args):
        for m in args:
            m.train()
    if kwargs is not None and all(isinstance(m, TorchModule) for m in kwargs.values()):
        for m in kwargs.values():
            m.train()


def set_eval_mode(
    model: TorchModule,
    head: Union[TorchModule, Dict[str, TorchModule]],
    *args: Optional[TorchModule],
    **kwargs: Optional[TorchModule],
) -> None:
    """
    Set all the modules in eval mode.

    Args:
        model (TorchModule): The client model.
        head (Union[TorchModule, Dict[str, TorchModule]]): The head of the model.
            Or a dict containing the different heads of the model.
        *args: Optional[TorchModule]: Additional modules to evaluate.
        **kwargs: Optional[TorchModule]: Additional modules to evaluate.

    Returns:
        None
    """

    # Set main model and head to eval
    model.eval()
    _set_head_mode(head, "eval")

    # Set additional modules to eval mode
    if args is not None and all(isinstance(m, TorchModule) for m in args):
        for m in args:
            m.eval()
    if kwargs is not None and all(isinstance(m, TorchModule) for m in kwargs.values()):
        for m in kwargs.values():
            m.eval()


def normalize_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """
    Normalize a tensor to have norm 1.
    Args:
        tensor (Tensor): The tensor to normalize.
        Returns:
            Tensor: The normalized tensor.
    """
    norm = torch.norm(tensor.detach(), dim=-1, keepdim=True) + 1e-8
    return tensor / norm


def _set_head_mode(
    head: Union[TorchModule, Dict[str, TorchModule]],
    mode: str,
) -> None:
    """
    Set the head or heads to the given mode.

    Args:
        head (Union[TorchModule, Dict[str, TorchModule]]): The head of the model.
            Or a dict containing the different heads of the model.
        mode (str): The mode to set the head to.
            train or eval.

    Returns:
        None
    """

    # Check if the mode is correct
    if mode not in ["train", "eval"]:
        raise ValueError("mode must be one of ['train', 'eval']")

    # Set the head or heads to the given mode
    if isinstance(head, dict):
        for h in head.values():
            getattr(h, mode)()
    else:
        getattr(head, mode)()


@torch.no_grad()
def clean_grad(
    grad: torch.Tensor, m_norm: float = 1.0, epsilon: float = 1e-7
) -> torch.Tensor:
    """
    Utils function for cleaning gradients.
    Replaces NaN and Inf values with 0 and normalizes the gradient.

    Args:
        grad (torch.Tensor): The gradient tensor to clean.
        m_norm (float, optional): The maximum norm for the gradient. Defaults to 1.0.
        epsilon (float, optional): A small value to avoid division by zero. Defaults to 1e-7.

    Returns:
        torch.Tensor: The cleaned gradient tensor.
    """

    # Clean the gradient
    grad[torch.isnan(grad)] = 0
    grad[torch.isinf(grad)] = 0

    # Normalize the gradient
    norm = grad.norm()
    if norm > m_norm:
        grad /= (norm + epsilon)

    return grad


@torch.inference_mode()
def extract_prototypes(
    model: torch.nn.Module,
    dataloader: DataLoader,
    n_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Extract and compute prototypes for a given dataset.

    This function processes all samples in the dataloader, extracts features
    using the provided model, and computes per-class prototypes by averaging
    features of samples belonging to each class.

    Args:
        model (torch.nn.Module): The feature extraction model (MobileNetV3).
        dataloader (DataLoader): DataLoader for the dataset.
        n_classes (int): Number of classes in the dataset.
        device (torch.device): Device to run computations on.

    Returns:
        torch.Tensor: Tensor of shape (n_classes, feature_dim) containing
            the computed prototypes for each class.
    """

    # Set model to evaluation mode
    model.eval()

    # Get feature dimension from model
    # Process one sample to determine feature size
    if hasattr(model, "get_feats_shape"):
        feat_dim = model.get_feats_shape()
    else:
        sample_batch = next(iter(dataloader))
        sample_image = sample_batch["image"][0:1].to(device)
        sample_feats = model(sample_image)
        feat_dim = sample_feats.shape[1]
    # Initialize prototype accumulator and counters
    proto = torch.zeros(n_classes, feat_dim, device=device)
    counter = torch.zeros(n_classes, device=device)

    # Process all samples in the dataset
    for batch in tqdm(
        dataloader,
        desc="Computing prototypes",
        unit="batch",
    ):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        # Extract features
        feats = model(images)

        # Accumulate features for each class
        for feat, label in zip(feats, labels):
            proto[label] += feat
            counter[label] += 1

    # Compute average prototypes (divide by count)
    # Handle potential division by zero for classes with no samples
    counter = torch.clamp_min(counter, 1)
    proto /= counter.unsqueeze(1)

    logger.info(
        "✅ Prototypes extracted (%.2f%% classes have samples)",
        100.0 * (counter > 1).sum().item() / n_classes,
    )

    return proto
