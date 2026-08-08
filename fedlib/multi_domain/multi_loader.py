"""
Module for loading multiple domain checkpoints,
concatenatings heads and setting up foundation model
to use multiple LoRA adapters if present.

Functions:
    loader: Load multiple domain checkpoints and concatenate heads.
    load_ckpt: Load all the provided checkpoints.
    load_server_ckpt: Load the server model checkpoint or LoRA weights.
    instantiate_models: Instantiate the models with the loaded checkpoints.

Author: Matteo Caligiuri
"""

from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

from fedlib.common.auxiliary_fn import parse_ckpt_uri, safe_ckpt_load
from fedlib.common.training_utils import TorchModule
from fedlib.logging import Logger
from fedlib.models.norm_layer import NormLayer

# Define what to export
__all__ = ["loader"]


# Define the logger
logger = Logger(name=__name__, level="info").get_logger()


def load_ckpt(
    cdb: bool,
    domains: Dict[str, DictConfig],
    normalize: bool,
    data_folder: Path,
    main_server_domain: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """
    Function to load all the provided checkpoints.

    Args:
        cdb (bool): If True, load the checkpoints with CBD,
            otherwise load the checkpoints without CBD.
        domains (Dict[DictConfig]): The domains configuration.
        normalize (bool): If True, normalize the head weights.
        data_folder (Path): Path to data folder.
        main_server_domain (Optional[str]): If provided, the main server model to use
            when no prototypes/LoRA are used and the server model is different for each domain.
            If not and it is necessary to load the server model, the first domain model will be used.

    Returns:
        Dict[str, torch.Tensor]: loaded checkpoints with concatenated heads.
    """

    # Initialize the checkpoints dictionary
    ckpts = {
        "s_model_weights": None,
        "lora_config": None,
        "lora_weights": [],
        "heads": [],
    }

    # Define which model to use as main server model if needed
    dts_names = list(domains.keys())
    domains_name = [d.domain for d in domains.values()]
    if main_server_domain is None:
        main_server_domain = list(domains.keys())[0]
    elif main_server_domain not in dts_names and main_server_domain not in domains_name:
        raise ValueError(
            f"Main server domain {main_server_domain} not found in the provided domains."
        )
    elif main_server_domain in domains_name:
        main_server_domain = dts_names[domains_name.index(main_server_domain)]

    logger.info(f"🔍 Main server domain selected: {main_server_domain}")

    # Load all the datasets checkpoints
    for domain_name, domain_params in domains.items():
        if "ckpt_no_cbd" not in domain_params and not cdb:
            raise ValueError(
                f"Domain {domain_name} does not have a non-CBD checkpoint."
            )

        checkpoint_uri = domain_params["ckpt"] if cdb else domain_params["ckpt_no_cbd"]

        # Parse the checkpoint uri and download it if necessary
        checkpoint_uri = parse_ckpt_uri(checkpoint_uri, data_folder / "tmp")

        # Load the checkpoint
        state_dict = torch.load(checkpoint_uri, map_location="cpu", weights_only=True)

        # Load correspondent data
        head_weights = state_dict["head"]["fcn.0.weight"][: domain_params["n_cls"]]

        # Normalize the head weights
        if normalize:
            scale = head_weights.norm(dim=1, keepdim=True)
            head_weights = head_weights / scale

        ckpts["heads"].append(head_weights)

        # Load the server model weights and LoRA config if not already loaded
        curr_s_model_weights = state_dict.get("s_model", None)
        curr_lora_config = state_dict.get("lora_config", None)
        if curr_lora_config is not None:
            if ckpts["lora_config"] is None:
                ckpts["lora_config"] = curr_lora_config
            ckpts["lora_weights"].append(curr_s_model_weights)
        elif (
            ckpts["s_model_weights"] is None
            and curr_s_model_weights is not None
            and domain_name == main_server_domain
        ):
            ckpts["s_model_weights"] = curr_s_model_weights

    return ckpts


def load_server_ckpt(
    model: torch.nn.Module,
    weights: OrderedDict,
    lora_config: Optional[Dict],
    lora_weights: Optional[List[OrderedDict]],
    main_server_domain: Optional[str] = None,
) -> None:
    """
    Function to load the server model checkpoint or LoRA weights.

    Args:
        model (torch.nn.Module): The model to load the weights into.
        weights (OrderedDict): The full server model weights.
        lora_config (Optional[Dict]): The LoRA configuration.
        lora_weights (Optional[List[OrderedDict]]): The LoRA weights for each domain
        main_server_domain (Optional[str]): If provided, the main server model to use
            when no prototypes/LoRA are used and the server model is different for each domain.
            If not and it is necessary to load the server model, the first domain model will be used.

    Returns:
        None
    """

    # Don't load anything if no weights are provided
    if weights is None and lora_weights is None:
        logger.warning("⚠️ No server model weights provided, skipping loading.")
        return
    elif weights is not None:
        logger.info("📥 Loading full server model weights...")
        if main_server_domain is not None:
            logger.warning(
                f"⚠️ Loading the weights of the {main_server_domain} server model only."
            )
        else:
            logger.warning(
                "⚠️ No main server model provided, loading the weights of the first domain only."
            )
        safe_ckpt_load(model, weights, model_name_to_log="Server Model")
    elif lora_config is not None and lora_weights is not None:
        logger.info("📥 Loading LoRA weights into the server model...")

        # Load each LoRA weights into the model
        for domain_index, lora_weight in enumerate(lora_weights):
            # Update the LoRA weights key to include the domain index
            lora_weight_updated = OrderedDict()
            for key, value in lora_weight.items():
                lora_key = key.replace(
                    "lora_params", f"loras.{domain_index}.lora_params"
                )
                lora_weight_updated[lora_key] = value

            # Load the current LoRA weights into the model
            safe_ckpt_load(
                model,
                lora_weight_updated,
                model_name_to_log=f"{model.__class__.__name__} - LoRA domain {domain_index}",
            )

        logger.info("✅ LoRA weights loaded successfully.")
    else:
        logger.warning("⚠️ Incomplete server checkpoint params. Skipping loading.")


def instantiate_models(
    models_cfg: DictConfig,
    checkpoint: OrderedDict,
    torch_device: torch.device,
    main_server_domain: Optional[str] = None,
    proto_model: Optional[Union[DictConfig, TorchModule]] = None,
    n_domains: int = 1,
    normalize: bool = False,
) -> torch.nn.Module:
    """
    Function to instantiate the models.

    Args:
        model_cfg (DictConfig): The model configuration.
        checkpoint (OrderedDict): The checkpoint of the head.
        torch_device (torch.device): The device to load the model on.
        main_server_domain (Optional[str]): If provided, the main server model to use
            when no prototypes/LoRA are used and the server model is different for each domain.
            If not and it is necessary to load the server model, the first domain model will be used.
        proto_model (Optional[Union[DictConfig, TorchModule]]): If provided,
            the model used to extract prototypes.
        n_domains (int): The number of domains.
        normalize (bool): If True, apply normalization to the features.

    Returns:
        torch.nn.Module: The instantiated model with the head.
    """

    # Instantiate all the models
    # Server model
    s_model = instantiate(models_cfg.server_model, device=torch_device)

    # Check if LoRA weights are present
    if checkpoint["lora_weights"] is not None and checkpoint["lora_config"] is not None:
        s_model.apply_lora(
            rank=checkpoint["lora_config"]["rank"],
            alpha=checkpoint["lora_config"]["alpha"],
            projections=checkpoint["lora_config"]["projections"],
            n_domains=n_domains,
        )

    # Load server model ckpt or LoRA weights or nothing
    load_server_ckpt(
        s_model,
        checkpoint.get("s_model_weights", None),
        checkpoint.get("lora_config", None),
        checkpoint.get("lora_weights", None),
        main_server_domain=main_server_domain,
    )

    # Add normalization layer if required
    # Define the feats norm layer if needed
    if normalize:
        feats_norm = NormLayer(dim=1)
    else:
        feats_norm = torch.nn.Identity()

    # Append the normalization layer to the server model
    s_model = torch.nn.Sequential(s_model, feats_norm)

    # Move the server model to the device
    s_model.to(torch_device)

    # Head model
    feats_shape = s_model[0].get_feats_shape()

    if s_model[0].has_lora and n_domains > 1:
        # Initialize the head model for multiple domains as a ModuleList
        head_model = torch.nn.ModuleList()

        for domain_index in range(n_domains):
            # Compute the number of classes for the current domain
            n_classes = checkpoint["heads"][domain_index].shape[0]

            # Instantiate the head model
            head = instantiate(
                models_cfg.head_model,
                features=feats_shape,
                num_classes=n_classes,
            )

            # Load the state dict into the head
            head_state_dict = OrderedDict(
                {"fcn.0.weight": checkpoint["heads"][domain_index]}
            )
            head.load_state_dict(head_state_dict)

            # Move the head to the device
            head.to(torch_device)

            # Append the head to the ModuleList
            head_model.append(head)
    else:
        # Single head model
        # Concatenate all the heads weights
        logger.info("🔗 Concatenating heads from different domains...")

        # Concatenate all the heads
        concatenated_head = torch.cat(checkpoint["heads"], dim=0)

        # Update the ckpts dictionary
        checkpoint["heads"] = OrderedDict(
            {
                "fcn.0.weight": concatenated_head,
            }
        )

        logger.info(f"✅ Concatenated head shape: {concatenated_head.shape}")

        # Extract the number of classes from the checkpoint and the features size
        n_classes, features_size = concatenated_head.shape

        # Instantiate the head model
        head_model = instantiate(
            models_cfg.head_model,
            features=features_size,
            num_classes=n_classes,
        )

        # Load the state dict into the head
        head_model.load_state_dict(checkpoint["heads"])

        # Move the head to the device
        head_model.to(torch_device)

    # Initialize the prototype selector model if provided
    if proto_model is not None:
        if isinstance(proto_model, DictConfig):
            proto_model = instantiate(proto_model)

        # Move the prototype selector model to the device
        proto_model.to(torch_device)

    return {
        "s_model": s_model,
        "head_model": head_model,
        "proto_model": proto_model,
    }


def loader(
    cdb: bool,
    domains: Dict[str, DictConfig],
    normalize: bool,
    data_folder: Path,
    models_cfg: DictConfig,
    torch_device: torch.device,
    main_server_domain: Optional[str] = None,
    proto_model: Optional[TorchModule] = None,
) -> Dict[str, torch.nn.Module]:
    """
    Function to load all the provided checkpoints.

    Args:
        cdb (bool): If True, load the checkpoints with CBD,
            otherwise load the checkpoints without CBD.
        domains (Dict[DictConfig]): The domains configuration to load.
        normalize (bool): If True, normalize the head weights.
        data_folder (Path): Path to data folder.
        models_cfg (DictConfig): The models configuration.
        torch_device (torch.device): The device to load the model on.
        main_server_domain (Optional[str]): If provided, the main server model to use
            when no prototypes/LoRA are used and the server model is different for each domain.
            If not and it is necessary to load the server model, the first domain model will be used.
        proto_model (Optional[TorchModule]): If provided, the model used to extract prototypes.

    Returns:
        Dict[str, torch.nn.Module]: The instantiated models.
    """

    # Load all the checkpoints
    ckpts = load_ckpt(
        cdb=cdb,
        domains=domains,
        normalize=normalize,
        data_folder=data_folder,
        main_server_domain=main_server_domain,
    )

    # Log information about loaded server checkpoint
    if ckpts["lora_config"] is not None:
        logger.info("📦 LoRA configuration detected, ignoring full server model.")
    elif ckpts["s_model_weights"] is not None:
        logger.info("📦 Full server model detected, load only one of the domains ckpt.")
    else:
        logger.warning("⚠️ The server model checkpoint is not present.")

    # Load the correct model/s with the loaded checkpoints
    return instantiate_models(
        models_cfg=models_cfg,
        checkpoint=ckpts,
        main_server_domain=main_server_domain,
        torch_device=torch_device,
        proto_model=proto_model,
        n_domains=len(domains),
        normalize=normalize,
    )
