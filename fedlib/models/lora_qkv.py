"""
Module implementing LoRA for DINOv2
modifying the attention layers.

Functions:
    None

Classes:
    LoRAQKV: LoRA for QKV attention layers.
    ProtoMultiLoraQWV: Prototype-based Multi-Domain LoRA for QKV attention layers.

Constants:
    ALLOWED_PROJECTIONS: Set of allowed projection types for LoRA.

Exceptions:
    None

Author: Matteo Caligiuri
        Francesco Barbato
"""

from collections import Counter
from typing import Dict, List, Union

import torch
from torch import nn

# Define what to export
__all__ = ["LoRAQKV", "ProtoMultiLoraQWV"]


# Constants
ALLOWED_PROJECTIONS = {"q", "k", "v"}


class LoRAQKV(nn.Module):
    """
    LoRA for QKV attention layers.

    Args:
        qkv: The original QKV linear layer.
        rank: The rank for the low-rank decomposition.
        alpha: The scaling factor for the low-rank updates.
        projections: The projections to apply LoRA to.
            Can be any combination of "q", "k", and "v".
    """

    def __init__(
        self, qkv: nn.Linear, rank: int = 8, alpha: float = 1.0, projections: str = "qk"
    ) -> None:
        # Validate inputs
        assert rank > 0, "Rank must be a positive integer."
        unique_projections = Counter(projections)
        assert (
            set(unique_projections).issubset(ALLOWED_PROJECTIONS)
            and len(unique_projections) > 0
            and all(v == 1 for v in unique_projections.values())
        ), "Invalid projections."

        # Call the parent constructor
        super().__init__()

        # Store the original alpha value
        self.alpha = alpha

        # Store the rank
        self.rank = rank

        # Store the original dimensions
        self.dim = qkv.in_features

        # Store the original weight and bias
        self.register_buffer("weight", qkv.weight)
        self.register_buffer("bias", qkv.bias)

        # Initialize the LoRA parameters
        self.lora_params_a = {}
        self.lora_params_b = {}
        for proj in unique_projections:
            a, b = self.init_lora_params(rank)
            param_a = nn.Parameter(a.clone())
            param_b = nn.Parameter(b.clone())
            self.lora_params_a[proj] = param_a
            self.lora_params_b[proj] = param_b

        # Convert to ParameterDict for easy access
        self.lora_params_a = nn.ParameterDict(self.lora_params_a)
        self.lora_params_b = nn.ParameterDict(self.lora_params_b)

    def init_lora_params(self, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Initialize LoRA parameters using SVD.

        Args:
            rank: The rank for the low-rank decomposition.

        Returns:
            A tuple containing the two low-rank matrices (a, b).
        """

        # Define the linear layer
        l_layer = nn.Linear(self.dim, self.dim, bias=False)

        # Perform SVD on the weight matrix
        u, s, v = torch.svd(l_layer.weight)
        u_prime = u @ torch.diag(s)

        # Extract the top-rank components
        a = u_prime[:, :rank]
        b = v[:, :rank].T

        return a, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the LoRA QKV layer.

        Args:
            x: The input tensor.

        Returns:
            The output tensor.
        """

        # Compute the low-rank updates
        low_up = {
            proj: (
                self.lora_params_a[proj] @ self.lora_params_b[proj]
                if proj in self.lora_params_a
                else torch.zeros((self.dim, self.dim), device=x.device)
            )
            for proj in ALLOWED_PROJECTIONS
        }

        w = torch.cat(
            [
                self.weight[: self.dim] + (self.alpha * low_up["q"]),
                self.weight[self.dim : 2 * self.dim] + (self.alpha * low_up["k"]),
                self.weight[2 * self.dim :] + (self.alpha * low_up["v"]),
            ]
        )

        return nn.functional.linear(x, w, self.bias)  # pylint: disable=not-callable


class ProtoMultiLoraQWV(nn.Module):
    """
    Prototype-based Multi-Domain LoRA for QKV attention layers.
    Apply a set of n_domains identical LoRA QKV layers, one for each domain.
    During the forward pass, the appropriate LoRA QKV layer is selected
    based on the domain index.

    Args:
        qkv: The original QKV linear layer.
        lora_config: The LoRA configuration dictionary.
        n_domains: The number of domains.
    """

    def __init__(
        self,
        qkv: nn.Linear,
        lora_config: Dict[str, Union[int, float, str]],
        n_domains: int,
    ) -> None:
        # Call the parent constructor
        super().__init__()

        # Check that the lora_config is valid
        assert (
            "rank" in lora_config
            and "alpha" in lora_config
            and "projections" in lora_config
        ), "Invalid LoRA configuration."

        # Store the original weight and bias
        self.register_buffer("weight", qkv.weight)
        self.register_buffer("bias", qkv.bias)

        # Define all the LoRA QKV objects
        self.loras = nn.ModuleList()
        for _ in range(n_domains):
            self.loras.append(
                LoRAQKV(
                    qkv=qkv,
                    rank=lora_config["rank"],
                    alpha=lora_config["alpha"],
                    projections=lora_config["projections"],
                )
            )

        # Define the curr_domain variable
        # This variable will be used to select the appropriate LoRA QKV layer
        self.curr_domain = NotImplemented

    def set_domain(self, domain_idx: Union[torch.Tensor, int, List[int]]) -> None:
        """
        Set the current domain index.

        Args:
            domain_idx: The domain index to set.
        """

        # Convert int to tensor if necessary
        if isinstance(domain_idx, int):
            domain_idx = torch.tensor(domain_idx)
        elif isinstance(domain_idx, list):
            if all(isinstance(i, int) for i in domain_idx):
                domain_idx = torch.tensor(domain_idx)
            else:
                raise ValueError("Domain index list must contain only integers.")

        # If domain_idx is a tensor with more than one element, and
        # all elements are the same, convert it to a single value
        if domain_idx.numel() > 1:
            if torch.all(domain_idx == domain_idx[0]):
                domain_idx = domain_idx[0]
            else:
                raise ValueError("Domain index tensor must contain a single value.")

        # Move the domain index to the correct device
        domain_idx = domain_idx.to(self.weight.device)

        # Set the current domain
        self.curr_domain = domain_idx

    def get_domain(self) -> Union[torch.Tensor, None]:
        """
        Get the current domain index.

        Returns:
            The current domain index.
        """

        return self.curr_domain

    def reset_domain(self) -> None:
        """
        Reset the current domain index.
        """

        self.curr_domain = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the ProtoMultiLoRA QKV layer.

        Args:
            x: The input tensor.

        Returns:
            The output tensor.
        """

        # Ensure that the current domain is set
        assert self.curr_domain is not None, "Current domain index not set."

        # Ensure that the current domain is a single value
        assert (
            isinstance(self.curr_domain, torch.Tensor) and self.curr_domain.numel() == 1
        ), "Current domain index must be a single value tensor."

        # Forward pass through the selected LoRA QKV layer
        lora_qkv = self.loras[self.curr_domain.item()]
        return lora_qkv(x)
