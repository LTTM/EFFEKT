"""
Module to handle multiple datasets loading and concatenation.
This module provides functionality to load multiple datasets, concatenate them,
and create a unified DataLoader for evaluation or inference.

Functions:
    load_datasets: Load and concatenate multiple datasets into a single DataLoader.
    parse_dts_to_load: Parse the datasets to load based on the configuration.

Classes:
    None

Constants:
    None

Exceptions:
    None

Authors: Matteo Caligiuri
         Francesco Barbato
"""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Union

import torch
from omegaconf import DictConfig, ListConfig
from tqdm import tqdm

from fedlib.common.auxiliary_fn import load_sub_conf
from fedlib.common.data_types import TransformsDict
from fedlib.datasets.data_handler import load_dts
from fedlib.logging import Logger, TqdmLogger

# Define the standart modules to be exported
__all__ = ["parse_dts_to_load", "load_datasets"]


# Define the logger
logger = Logger(name=__name__, level="info").get_logger()
tqdm_logger = TqdmLogger(logger)


def parse_dts_to_load(
    datasets: DictConfig, dts_to_load: Union[str, ListConfig]
) -> Dict[str, Any]:
    """
    Parse the datasets to load based on the configuration.

    Args:
        datasets (DictConfig): The datasets configuration.
        dts_to_load (Union[str, ListConfig]): The datasets to load.

    Returns:
        Dict[str, Any]: The parsed datasets to load.
    """
    if dts_to_load is None:
        raise ValueError("No datasets specified to load.")
    elif dts_to_load == "all":
        domains = {
            k: load_sub_conf(v, "config", parent=datasets) for k, v in datasets.items()
        }
    elif isinstance(dts_to_load, str):
        if dts_to_load not in datasets:
            raise ValueError(f"Dataset {dts_to_load} not found in the configuration.")
        domains = {
            dts_to_load: load_sub_conf(datasets[dts_to_load], "config", parent=datasets)
        }
    elif isinstance(dts_to_load, ListConfig):
        domains = {}
        for dts_name in dts_to_load:
            if dts_name not in datasets:
                raise ValueError(f"Dataset {dts_name} not found in the configuration.")
            domains[dts_name] = load_sub_conf(
                datasets[dts_name], "config", parent=datasets
            )
    else:
        raise ValueError("Invalid type for datasets_to_load.")

    return domains


def load_datasets(
    domains_to_load: Dict[str, DictConfig],
    batch_size: int,
    data_folder: Path,
    num_workers: int,
    transforms: TransformsDict,
    split: str = "val",
    use_tqdm_logger: bool = True,
) -> List[torch.utils.data.DataLoader]:
    """
    Function to load the datasets.

    Args:
        domains_to_load (Dict[str, DictConfig]): Dictionary containing the domains to load.
        data_dict (Dict[str, Dict[str, Union[str, Path]]]): Dictionary
            containing dataset information.
        types (Union[str, List[str]]): The type of dataset to load. If "all", load all the datasets.
        batch_size (int): Batch size for the dataloader.
        data_folder (Path): Path to data folder.
        num_workers (int): Number of workers for the dataloader.
        transforms (TransformsDict): Composed transforms for the dataset.
            A dict with 'train' and 'val' keys containing the respective transforms.
        split (str): The split of the dataset to load. Defaults to "val".
        use_tqdm_logger (bool): Whether to use tqdm logger for progress bars.
            Defaults to True.

    Returns:
        List[torch.utils.data.DataLoader]: The list of data loaders for the datasets.
    """

    dataloaders = []
    with (
        redirect_stdout(tqdm_logger),
        redirect_stderr(tqdm_logger) if use_tqdm_logger else nullcontext(),
    ):
        for dts_name, domain_config in tqdm(
            domains_to_load.items(),
            desc="Loading datasets",
            unit="dataset",
            colour="green",
        ):
            # Load the dataloader
            split_dataloaders, _ = load_dts(
                dts_info=domain_config["config"],
                batch_size=batch_size,
                cache_dir=data_folder,
                teacher_name=None,
                transforms=transforms,
                generator=None,
                num_workers=num_workers,
                drop_last=False,
                return_dataloader=True,
            )

            # Remove the train split and keep only the test or validation split
            if split == "val":
                if "test" in split_dataloaders:
                    dataloader = split_dataloaders["test"]
                elif "val" in split_dataloaders:
                    dataloader = split_dataloaders["val"]
                else:
                    raise ValueError(
                        f"No test or validation split found in dataset {dts_name}."
                    )
            elif "train" in split_dataloaders:
                dataloader = split_dataloaders["train"]
            else:
                raise ValueError(f"No train split found in dataset {dts_name}.")

            # Remove the dataloader variable to free memory
            del split_dataloaders

            dataloaders.append(dataloader)

    return dataloaders
