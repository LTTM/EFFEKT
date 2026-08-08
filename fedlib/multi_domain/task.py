"""
Module for performing inference and related task on multi-domain datasets.

Classes:
    None

Functions:
    inference: Function to perform inference on a dataset using a model.

Constants:
    None

Exceptions:
    None

Author: Matteo Caligiuri
        Francesco Barbato
"""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm import tqdm

from fedlib.logging import Logger, TqdmLogger
from fedlib.multi_domain.plotting import plt_conf_matrix

# Define what to export
__all__ = ["inference"]

# Define the logger
logger = Logger(name=__name__, level="info").get_logger()
tqdm_logger = TqdmLogger(logger)


@torch.inference_mode
def estimate_domain(
    proto_model: torch.nn.Module,
    prototypes: Dict[str, torch.Tensor],
    images: torch.Tensor,
) -> torch.Tensor:
    """
    Function to estimate the domain of input images using prototypes.

    Args:
        proto_model (torch.nn.Module): The prototype model to extract features.
        prototypes (Dict[str, torch.Tensor]): The prototypes for each domain.
        images (torch.Tensor): The input images.

    Returns:
        torch.Tensor: The estimated domain indices for each image.
    """

    # Moves everything to the same device
    device = next(proto_model.parameters()).device
    images = images.to(device)
    for key, value in prototypes.items():
        prototypes[key] = value.to(device)

    with torch.no_grad():
        proto_outputs = proto_model(images)
        dists = []
        for prototype in prototypes.values():
            dist = torch.cdist(proto_outputs, prototype)
            dists.append(dist)
        dists = torch.stack(dists, dim=1)
        dataset_indices = torch.argmin(dists, dim=1)
    return dataset_indices


@torch.inference_mode
def inference(
    models: Dict[str, torch.nn.Module],
    dataloaders: List[torch.utils.data.DataLoader],
    domains: Dict[str, Any],
    torch_device: torch.device,
    output_folder: Path,
    prototypes: Optional[Dict[str, torch.Tensor]] = None,
    use_tqdm_logger: bool = True,
):
    """
    Function to perform inference on a dataset using a model.

    Args:
        models (Dict[str, torch.nn.Module]): Dictionary containing the models to use.
        dataloaders (List[torch.utils.data.DataLoader]): List of DataLoaders for the datasets.
        domains (Dict[str, Any]): Dictionary containing domain information.
        torch_device (torch.device): Device to perform inference on.
        output_folder (Path): Folder to save output files.
        prototypes (Optional[Dict[str, torch.Tensor]]): Prototypes for each domain.
        use_tqdm_logger (bool): Whether to use tqdm logger for progress bar.

    Returns:
        dict: Metrics including accuracy@1 and accuracy@5 for each dataset.
    """
    logger.info("🔄 Initializing inference metrics...")

    # Extract the domain names and dataset names
    domain_names = [d["domain"] for d in domains.values()]
    dts_names = list(domains.keys())

    # Extract the models
    proto_model = models.get("proto_model", None)
    s_model = models["s_model"]
    heads = models["head_model"]

    # Define a mapping from dataset index to rescale factor
    rescale_map = [0]
    for i in range(1, len(domains)):
        rescale_map.append(rescale_map[i - 1] + domains[dts_names[i - 1]]["n_cls"])

    # Extract the total number of classes and initialize an empty confusion matrix
    n_classes = rescale_map[-1] + domains[dts_names[-1]]["n_cls"]
    confmat = torch.zeros(n_classes, n_classes, device=torch_device)

    # Initialize metrics storage
    top_ks = {"total": []}
    labels_acc = {"total": []}
    for dataset_name in domains:
        top_ks[dataset_name] = []
        labels_acc[dataset_name] = []
    n_correct_domain_pred = {dts: 0 for dts in domain_names}

    # Perform inference with progress bar
    with (
        redirect_stdout(tqdm_logger),
        redirect_stderr(tqdm_logger) if use_tqdm_logger else nullcontext(),
    ):
        pbar = tqdm(
            desc="Performing inference",
            unit="batch",
            colour="green",
            total=sum(len(dl) for dl in dataloaders),
        )
        for domain_index, dataloader in enumerate(dataloaders):
            for batch in dataloader:
                # Update progress bar
                pbar.update(1)
                pbar.desc = f"Processing domain: {domain_names[domain_index]}"

                # Move the data to the device
                images, labels = (
                    batch["image"],
                    batch["label"],
                )
                domain_indices = torch.full(
                    (images.shape[0],),
                    domain_index,
                    device=torch_device,
                    dtype=torch.int16,
                )
                images, labels = images.to(torch_device), labels.to(torch_device)

                # If prototypes and proto model are provided, estimate the domain of the input images
                est_domain_indices = None
                if (
                    prototypes is not None
                    and proto_model is not None
                    and s_model[0].has_lora
                ):
                    est_domain_indices = estimate_domain(
                        proto_model=proto_model,
                        prototypes=prototypes,
                        images=images,
                    )

                    # Count correct domain predictions
                    for i in range(domain_indices.shape[0]):
                        if est_domain_indices[i] == domain_indices[i]:
                            domain_name = domain_names[domain_indices[i].item()]
                            n_correct_domain_pred[domain_name] += 1

                    if (
                        all(
                            est_domain_indices[i] == est_domain_indices[0]
                            for i in range(est_domain_indices.numel())
                        )
                        and hasattr(s_model[0], "has_lora")
                        and s_model[0].has_lora
                    ):
                        # If all estimated domain indices are the same, set the domain in the MultiLoRA object
                        s_model[0].update_domain_indices(
                            est_domain_indices[0], log=False
                        )
                        feats = s_model(images)
                    elif hasattr(s_model[0], "has_lora") and s_model[0].has_lora:
                        feats = torch.zeros(
                            images.shape[0],
                            s_model[0].get_feats_shape(),
                            device=torch_device,
                        )
                        # Process each domain separately
                        for i, img in enumerate(images):
                            # Unsqueeze the image tensor
                            single_img = img.unsqueeze(0)

                            # Set the domain for the current image
                            s_model[0].update_domain_indices(
                                est_domain_indices[0], log=False
                            )

                            # Extract the features
                            feat = s_model(single_img)
                            feats[i] = feat
                else:
                    # Extract features for all images
                    feats = s_model(images)

                # Perform inference
                if (
                    isinstance(heads, torch.nn.ModuleList)
                    and est_domain_indices is not None
                ):
                    # If multiple heads are provided, select the appropriate head for each sample
                    outputs = torch.zeros(
                        (images.shape[0], n_classes), device=torch_device
                    )  # shape [B, total_classes]
                    for domain_idx, head in enumerate(heads):
                        # Get the indices of the samples belonging to the current domain
                        sample_indices = (est_domain_indices == domain_idx).nonzero(
                            as_tuple=True
                        )[0]
                        if sample_indices.numel() == 0:
                            continue
                        # Select the features of the samples belonging to the current domain
                        domain_feats = feats[sample_indices]
                        # Compute the outputs for the current domain
                        domain_outputs = head(domain_feats)
                        # Rescale the outputs to match the global class indices
                        rescale_factor = rescale_map[domain_idx]
                        outputs[
                            sample_indices,
                            rescale_factor : rescale_factor + domain_outputs.shape[1],
                        ] = domain_outputs
                else:
                    # If a single head is provided, use it for all samples
                    outputs = heads(feats)

                # Rescale the labels
                for i in range(labels.shape[0]):
                    labels[i] += rescale_map[domain_indices[i].item()]

                # Get the class predictions
                _, top_k = torch.topk(outputs, k=5, dim=1)

                # Store the prediction and labels
                top_ks["total"].append(top_k.detach())
                labels_acc["total"].append(labels.detach())

                # Update the confusion matrix
                confmat[labels, top_k[:, 0]] += 1

                for domain_idx in domain_indices:
                    dataset_name = dts_names[domain_idx.item()]
                    top_ks[dataset_name].append(top_k.detach())
                    labels_acc[dataset_name].append(labels.detach())

            # Reset LoRA domain indices
            if hasattr(s_model[0], "has_lora") and s_model[0].has_lora:
                s_model[0].reset_domain_indices(log=False)

    # Save the confusion matrix
    logger.info("💾 Saving confusion matrix...")
    plt_conf_matrix(
        confmat=confmat,
        out_path=output_folder / "confusion_matrix.pdf",
        domains=domains,
    )

    logger.info("📊 Computing final metrics...")

    # Define the metrics dict
    out_metrics = {
        "accuracy-1": 0.0,
        "accuracy-5": 0.0,
    }
    for domain_name in domain_names:
        out_metrics[f"{domain_name}_accuracy-1"] = 0.0
        out_metrics[f"{domain_name}_accuracy-5"] = 0.0

    # Compute the final accuracies
    for dataset_key in top_ks:  # noqa PLC0206
        top_ks[dataset_key] = torch.cat(top_ks[dataset_key], dim=0)
        labels_acc[dataset_key] = torch.cat(labels_acc[dataset_key], dim=0)

    out_metrics["accuracy-1"] = torch.mean(
        1.0
        * (
            top_ks["total"][:, 0]  # pylint: disable=invalid-sequence-index
            == labels_acc["total"]
        )
    ).item()
    out_metrics["accuracy-5"] = torch.mean(
        1.0
        * torch.any(
            top_ks["total"]
            == labels_acc["total"].unsqueeze(1),  # pylint: disable=no-member
            dim=1,
        )
    ).item()

    for domain_name, dts_name in zip(domain_names, dts_names):
        out_metrics[f"{domain_name}_accuracy-1"] = torch.mean(
            1.0
            * (
                top_ks[dts_name][:, 0] == labels_acc[dts_name]
            )  # pylint: disable=invalid-sequence-index
        ).item()
        out_metrics[f"{domain_name}_accuracy-5"] = torch.mean(
            1.0
            * torch.any(top_ks[dts_name] == labels_acc[dts_name].unsqueeze(1), dim=1)
        ).item()
        if prototypes is not None and proto_model is not None and s_model[0].has_lora:
            out_metrics[f"{domain_name}_domain_acc"] = n_correct_domain_pred[
                domain_name
            ] / len(dataloaders[domain_names.index(domain_name)].dataset)

    return out_metrics
