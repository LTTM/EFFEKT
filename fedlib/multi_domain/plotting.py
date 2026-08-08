"""
Module for plotting functions related to multi-domain eval.

Functions:
    plt_self_sim: Plot the self-similarity matrix of model weights.
    create_rgb_matrix: Create a RGB matrix from a confusion matrix.
    plt_conf_matrix: Plot the confusion matrix with dataset-specific colors.

Author: Matteo Caligiuri
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from matplotlib import colors as plt_colors
from matplotlib import pyplot as plt

from fedlib.logging import Logger

# Define what to export
__all__ = ["plt_self_sim", "plt_conf_matrix"]


# Define the logger
logger = Logger(name=__name__, level="info").get_logger()


def _create_rgb_matrix(
    confmat: torch.Tensor, domains: Dict[str, Any]
) -> Tuple[torch.Tensor, List[int]]:
    """
    Function to create a RGB matrix from the confusion matrix.

    Args:
        confmat (torch.Tensor): The confusion matrix to convert.
        domains (Dict[str, Any]): The dictionary containing domain information.
    Returns:
        Tuple[torch.Tensor, List[int]]: The RGB matrix and the class intervals.
    """

    # Load all the colors from the DATA dictionary and convert in RGB format
    colors = [plt_colors.to_rgb(domains[dts]["ref_color"]) for dts in domains]

    # Extract the correct range of the confusion matrix
    cls_intervals = [
        sum(domains[dts]["n_cls"] for dts in list(domains)[:i])
        for i in range(len(domains) + 1)
    ]

    # Create the RGBA matrix
    rgb_matrix = torch.zeros(
        confmat.shape[0],
        confmat.shape[1],
        4,  # RGBA format
        device=confmat.device,
        dtype=torch.float32,
    )

    # Fill the RGB matrix with the colors
    colors = torch.tensor(colors, device=confmat.device, dtype=torch.float32)
    cls_intervals = torch.tensor(
        cls_intervals, device=confmat.device, dtype=torch.float32
    )
    cols = (
        torch.arange(0, confmat.shape[0], device=confmat.device)
        .unsqueeze(1)
        .repeat(1, confmat.shape[1])
    )
    rows = (
        torch.arange(0, confmat.shape[1], device=confmat.device)
        .unsqueeze(0)
        .repeat(confmat.shape[0], 1)
    )

    label_dts_idxs = torch.bucketize(cols, cls_intervals) - 1
    pred_dts_idxs = torch.bucketize(rows, cls_intervals) - 1

    label_color = colors[label_dts_idxs]
    pred_color = colors[pred_dts_idxs]

    cell_color = torch.sqrt((label_color**2 + pred_color**2) / 2)
    cell_alpha = 0.1 + 0.9 * confmat

    rgb_matrix[..., :3] = cell_color
    rgb_matrix[..., 3] = cell_alpha

    return rgb_matrix, cls_intervals.tolist()


def plt_self_sim(
    model_weights: torch.Tensor,
    out_path: Union[str, Path],
    cmap: Optional[str] = "viridis",
) -> None:
    """
    Function to plot the self-similarity matrix of the model weights.

    Args:
        model_weights (torch.Tensor): The model weights to compute the self-similarity matrix.
        out_path (Union[str, Path]): The path to save the plot.
        cmap: (str, optional): The colormap to use for the plot.
            Defaults to "viridis".

    Returns:
        None
    """

    # Parse the output path, if needed
    if isinstance(out_path, str):
        out_path = Path(out_path)

    # Check that the colormap is valid
    if cmap not in plt.colormaps():
        raise ValueError(
            f"Invalid colormap: {cmap}. Available colormaps: {plt.colormaps()}"
        )

    # Create the figure and save it
    fig, ax = plt.subplots(figsize=(25, 25))
    w_norm = model_weights / torch.norm(model_weights, dim=1, keepdim=True)
    similarity = w_norm @ w_norm.T
    ax.imshow(similarity.cpu().numpy(), cmap=cmap)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("Model Weights", fontsize=20)
    ax.set_ylabel("Model Weights", fontsize=20)
    ax.grid(False)  # Disable grid lines
    fig.tight_layout()
    fig.savefig(out_path, dpi=600)
    plt.close(fig)


def plt_conf_matrix(
    confmat: torch.Tensor,
    out_path: Union[str, Path],
    domains: Dict[str, Any],
) -> None:
    """
    Function to plot the confusion matrix.

    Args:
        confmat (torch.Tensor): The confusion matrix to plot.
        out_path (Union[str, Path]): The path to save the plot.
        types (Union[str, List[str]]): The type of dataset to plot.
        data_config (DictConfig): Dataset configuration.

    Returns:
        None
    """

    # Parse the output path, if needed
    if isinstance(out_path, str):
        out_path = Path(out_path)

    # Normalize the conf matrix by rows
    confmat /= torch.clamp_min(confmat.sum(dim=1, keepdim=True), 1)

    # Define a custom colormap for each datast
    rgb_matrix, cls_intervals = _create_rgb_matrix(confmat, domains)

    # Define the line width of the dashed separator lines
    linewidth = 2

    # Create the figure
    fig, ax = plt.subplots(figsize=(25, 25))
    ax.imshow(rgb_matrix.cpu().numpy())

    # Add the dashed separator lines
    for pos in cls_intervals[1:-1]:
        shifted_pos = pos - 0.5
        ax.plot(
            [-0.5, rgb_matrix.shape[0] - 0.5],
            [shifted_pos, shifted_pos],
            color="black",
            linewidth=linewidth,
            linestyle="--",
        )
        ax.plot(
            [shifted_pos, shifted_pos],
            [-0.5, rgb_matrix.shape[0] - 0.5],
            color="black",
            linewidth=linewidth,
            linestyle="--",
        )
    ax.set_xlim(-0.5, rgb_matrix.shape[0] - 0.5)
    ax.set_ylim(rgb_matrix.shape[0] - 0.5, -0.5)

    # Customize the tics to show the dts names instead of the class indices
    n_classes = [domains[dts]["n_cls"] for dts in domains]
    ax.set_xticks(
        [i + c / 2 - 0.5 for i, c in zip(cls_intervals[:-1], n_classes)],
        labels=[domains[dts]["name"] for dts in domains],
        fontsize=18,
    )
    ax.set_yticks(
        [i + c / 2 - 0.5 for i, c in zip(cls_intervals[:-1], n_classes)],
        labels=[domains[dts]["name"] for dts in domains],
        rotation=90,
        va="center",
        ma="center",
        fontsize=18,
    )
    ax.tick_params(
        top=False,
        bottom=False,
        left=False,
        right=False,
        labelleft=True,
        labelbottom=True,
    )

    # Save the figure
    fig.tight_layout()
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
