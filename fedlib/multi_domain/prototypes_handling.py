"""
Module for handling multi-domain prototypes.

Classes:
    None

Functions:
    create_domains_prototypes: Create domain prototypes based on the provided configuration.

Constants:
    None

Exceptions:
    None

Author: Matteo Caligiuri
"""

from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Dict, Optional

import torch
from omegaconf import DictConfig

from fedlib.common.data_types import (
    PathLike,
    TorchDevice,
    TorchModule,
    TransformsDict,
)
from fedlib.common.training_utils import extract_prototypes
from fedlib.constants import ALLOWED_PROTO_SPLITS
from fedlib.datasets.data_handler import load_dts
from fedlib.logging import Logger, TqdmLogger

# Define what to export
__all__ = ["create_domains_prototypes", "load_or_create_domains_prototypes"]


# Define the logger with the same format as main.py
logger = Logger(name=__name__, level="info").get_logger()
tqdm_logger = TqdmLogger(logger)


def create_domains_prototypes(
    model: TorchModule,
    datasets: Dict[str, DictConfig],
    transforms: TransformsDict,
    device: TorchDevice,
    data_folder: PathLike,
    with_return: bool = False,
    prototype_out_folder: Optional[PathLike] = None,
    batch_size: int = 32,
    num_workers: int = 4,
    split: str = "all",
    log_split_lines: bool = False,
) -> Optional[Dict[str, torch.Tensor]]:
    """
    Create domain prototypes based on the provided configuration.

    Args:
        model (TorchModule): The model used for prototype extraction.
        datasets (Dict[DictConfig]): A dictionary containing dataset configurations.
        transforms (TransformsDict): A dictionary of data transformations.
        device (TorchDevice): The device to perform computations on.
        data_folder (PathLike): Path to the folder containing datasets.
        prototype_out_folder (Optional[PathLike]): Path to save the extracted prototypes.
        batch_size (int, optional): Batch size for data loading. Defaults to 32.
        num_workers (int, optional): Number of workers for data loading. Defaults to 4.
        split (str, optional): Data split to use for prototype extraction. Defaults to "all".
        log_split_lines (bool, optional): Whether to log separator lines between dataset processing. Defaults to False.

    Returns:
        Optional[Dict[str, torch.Tensor]]: A dictionary of extracted prototypes if with_return is True, else None.
    """

    # Parse the folders path
    data_folder = Path(data_folder)
    if prototype_out_folder is not None:
        prototype_out_folder = Path(prototype_out_folder)
        prototype_out_folder.mkdir(parents=True, exist_ok=True)

    # Assert valid split
    if split not in ALLOWED_PROTO_SPLITS:
        raise ValueError(
            f"Invalid split '{split}'. Allowed splits: {ALLOWED_PROTO_SPLITS}"
        )

    # Process each dataset
    proto_dict = {} if with_return else None
    for domain_name, dataset_config in datasets.items():
        if log_split_lines:
            logger.info("=" * 70)
        logger.info("📂 Processing dataset: %s", domain_name)

        try:
            # Load the dataset
            logger.info("📥 Loading dataset...")
            dataloader_dict, _ = load_dts(
                dts_info=dataset_config,
                batch_size=batch_size,
                cache_dir=data_folder,
                teacher_name=None,
                transforms=transforms,
                generator=None,
                num_workers=num_workers,
                drop_last=False,
                return_dataloader=True,
            )

            # Select the appropriate split
            if split in dataloader_dict:
                target_dataloaders = dataloader_dict[split]
            elif split == "val" and "test" in dataloader_dict:
                logger.warning("⚠️  'val' split not found, using 'test' split instead")
                target_dataloaders = dataloader_dict["test"]
            elif split == "all":
                logger.warning("⚠️  'all' split selected, using all available splits")
                target_dataloaders = dataloader_dict
            else:
                logger.error(
                    "❌ Split '%s' not found in dataset %s. Skipping.",
                    split,
                    domain_name,
                )
                continue

            # Get number of classes and samples
            n_classes = len(next(iter(target_dataloaders.values())).dataset.classes)
            if len(target_dataloaders) > 1:
                n_samples = sum(len(dl.dataset) for dl in target_dataloaders.values())
            else:
                n_samples = len(next(iter(target_dataloaders.values())).dataset)
            logger.info(
                "📊 Dataset loaded: %d samples, %d classes",
                n_samples,
                n_classes,
            )

            # Extract per-classes prototypes
            prototypes = None
            for curr_split, target_dataloader in target_dataloaders.items():
                logger.info("🔄 Processing split: %s", curr_split)
                if prototypes is None:
                    with redirect_stdout(tqdm_logger), redirect_stderr(tqdm_logger):
                        prototypes = extract_prototypes(
                            model=model,
                            dataloader=target_dataloader,
                            n_classes=n_classes,
                            device=device,
                        )
                else:
                    with redirect_stdout(tqdm_logger), redirect_stderr(tqdm_logger):
                        new_prototypes = extract_prototypes(
                            model=model,
                            dataloader=target_dataloader,
                            n_classes=n_classes,
                            device=device,
                        )
                    # Average prototypes across splits (element-wise mean)
                    prototypes = (prototypes + new_prototypes) / 2

            # Compute domain prototype as the mean of all class prototypes
            prototypes = prototypes.mean(dim=0, keepdim=True)
            logger.info("📊 Domain prototype computed.")

            # If requested, store the prototypes in the output dict
            if proto_dict is not None:
                proto_dict[domain_name] = prototypes.clone()

            # Save prototypes to disk
            if prototype_out_folder is None:
                logger.warning(
                    "⚠️  No output folder specified for prototypes, skipping saving."
                )
                continue
            else:
                output_file = (
                    prototype_out_folder / f"{domain_name}_{split}_prototypes.pth"
                )
                torch.save(prototypes.cpu(), output_file)
                logger.info("💾 Prototypes saved to: %s", output_file)
        except Exception as e:  # pylint: disable=broad-except
            logger.error(
                "❌ Error processing dataset %s: %s",
                domain_name,
                str(e),
                exc_info=True,
            )
            continue

    return proto_dict


def load_or_create_domains_prototypes(
    model: TorchModule,
    device: TorchDevice,
    split: str,
    transforms: TransformsDict,
    domains: Dict[str, DictConfig],
    proto_folder: PathLike,
    data_folder: PathLike,
) -> Dict[str, torch.Tensor]:
    """
    Load existing domain prototypes or create them if they do not exist.

    Args:
        model (TorchModule): The model used for prototype extraction.
        device (TorchDevice): The device to perform computations on.
        split (str): Data split to use for prototype extraction.
        transforms (TransformsDict): A dictionary of data transformations.
        domains (Dict[DictConfig]): A dictionary containing dataset configurations.
        proto_folder (PathLike): Path to the folder containing/saving prototypes.
        data_folder (PathLike): Path to the folder containing datasets.

    Returns:
        Dict[str, torch.Tensor]: A dictionary of domain prototypes.
    """

    # Check the split validity
    if split not in ALLOWED_PROTO_SPLITS:
        raise ValueError(
            f"Invalid split '{split}'. Allowed splits: {ALLOWED_PROTO_SPLITS}"
        )

    # Parse the prototypes folder path
    proto_folder = Path(proto_folder)

    # Instantiate the prototypes var
    prototypes = {}

    # Check if the domain prototypes for the given datasets already exist
    existing_domains = {}
    missing_domains = {}
    for dts in domains.values():
        domain_name = dts["domain"]
        proto_path = proto_folder / f"{domain_name}_{split}_prototypes.pth"
        if proto_path.exists():
            existing_domains[domain_name] = proto_path
        else:
            missing_domains[domain_name] = dts["in_domain_config"]

    # Load existing domain prototypes
    if len(existing_domains) > 0:
        logger.info(
            "✅ Found existing domain prototypes for %d/%d domains (%s)",
            len(existing_domains),
            len(domains),
            ", ".join(existing_domains.keys()),
        )
        logger.info("📥 Loading existing domain prototypes...")
        for domain_name, path in existing_domains.items():
            prototypes[domain_name] = torch.load(
                path, map_location="cpu", weights_only=True
            )

    # Create missing domain prototypes
    if len(missing_domains) > 0:
        logger.info(
            "⚠️ Missing domain prototypes for %d/%d domains (%s)",
            len(missing_domains),
            len(domains),
            ", ".join(missing_domains.keys()),
        )

        # Create the missing domain prototypes
        logger.info("📦 Creating missing domain prototypes...")
        new_prototypes = create_domains_prototypes(
            model=model,
            datasets=missing_domains,
            transforms=transforms,
            device=device,
            data_folder=data_folder,
            with_return=True,
            prototype_out_folder=proto_folder,
            batch_size=32,
            num_workers=4,
            split=split,
        )

        prototypes.update(new_prototypes)

    return prototypes
