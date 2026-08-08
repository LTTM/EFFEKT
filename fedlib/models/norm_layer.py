"""
A module defining a normalization layer.

Functions:
    None

Classes:
    NormLayer: A normalization layer that normalizes the input tensor.

Constants:
    None

Authors: Matteo Caligiuri
        Francesco Barbato
"""

import torch

# Define what to export
__all__ = ["NormLayer"]


class NormLayer(torch.nn.Module):
    """
    A normalization layer that normalizes the input tensor.

    Args:
        dim (int): The dimension along which to normalize the input tensor.
            Defaults to 1 (i.e., normalize along the feature dimension).

    Returns:
        torch.Tensor: The normalized tensor.
    """

    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize the input tensor along the specified dimension.
        Args:
            x (torch.Tensor): The input tensor to normalize.

        Returns:
            torch.Tensor: The normalized tensor.
        """

        return x / torch.norm(x, dim=self.dim, keepdim=True)
