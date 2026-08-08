"""
Wrapper for the EfficeintNet model.

Classes:
    None

Functions:
    initialize_efficientnet: Initialize the EfficientNet model.
    main: Main function to run the simulation.

Constants:
    ALLOWED_SIZES: List of allowed versions.
    ALLOWED_WEIGHTS: List of allowed weights.

Exceptions:
    ValueError: Raised when the provided weight is not allowed.
    ValueError: Raised when the provided size is not allowed.

Author: Matteo Caligiuri
"""

import sys
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime as date
from importlib import import_module
from pathlib import Path
from typing import Optional, Union

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchvision import models
from torchvision.models.efficientnet import EfficientNet

# Add system path to import the modules when the script is executed as main
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from fedlib.common.auxiliary_fn import flatten_conf_dict, parse_def_conf
from fedlib.decorators import (
    get_dts,
    register_method,
    register_new_class_elements,
    register_property,
)
from fedlib.logging import Logger, TqdmLogger
from fedlib.setup import set_device, set_seed, set_torch_hubs_cache_dir
from fedlib.trainers.single_model_trainer import Trainer

# Define what to export
__all__ = ["initialize_efficientnet"]


# Define the logger to use
logger = Logger(name=__name__, level="info").get_logger()
tqdml = TqdmLogger(logger)


# Make sure that the 'modules' name points to 'fedlib' package
sys.modules["modules"] = sys.modules["fedlib"]


# Set the target class for the decorators
_target_class = EfficientNet  # pylint: disable=invalid-name


# Constants
ALLOWED_WEIGHTS = ["IMAGENET1K_V1", "IMAGENET1K_V2", "DEFAULT"]
ALLOWED_SIZES = ["b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7"]


def initialize_efficientnet(
    size: str,
    weight: Optional[str] = None,
    progress: bool = True,
    out_feats_size: Optional[int] = None,
    n_layers_translator: Optional[int] = 1,
    **kwargs,
) -> EfficientNet:
    """
    Initialize the EfficientNet model.

    Args:
        size (str): The size of the model.
        weight (str): The weight of the model.
        progress (bool): Whether to show the progress bar.
        num_classes (Optional[int]): The number of classes.
        out_feats_size (Optional[int]): The size of the output features.
        n_layers_translator (Optional[int]): The number of layers for the translator.
    Returns:
        EfficientNet: The EfficientNet model initialized.
    """

    # Check if the provided weights are allowed
    weight = weight.upper()
    if weight not in ALLOWED_WEIGHTS:
        raise ValueError(f"Unknown weight: {weight}")

    # Check if the provided size is allowed
    size = size.lower()
    if size not in ALLOWED_SIZES:
        raise ValueError(f"Unknown size: {size}")

    # Load the corresponding model
    with redirect_stderr(tqdml), redirect_stdout(tqdml):
        model = models.efficientnet.__dict__[f"efficientnet_{size}"](
            weights=models.__dict__[f"EfficientNet_{size.upper()}_Weights"].__dict__[weight],
            progress=progress,
            **kwargs,
        )

    # Add the new methods and properties to the model
    register_new_class_elements(model)

    # Define the feats_mapping property
    if out_feats_size is not None:
        model.set_feats_mapping(out_feats_size, n_layers_translator)

    # Remove the classifier
    model.classifier = nn.Identity()

    return model


@register_property
def feats_mapping() -> None:
    """
    Add the feats_mapping property to the MobileNetV3 class.
    """

    return None


@register_method
def set_feats_mapping(
    self, out_feats_size: Optional[int] = None, n_layers: Optional[int] = 1
) -> None:
    """
    Set the feats_mapping property.

    Args:
        out_feats_size (Optional[int]): The size of the output features.
        n_layers (Optional[int]): The number of layers.

    Returns:
        None
    """

    # Extract the number of features of the model before the mapping
    in_feats_size = self.features[-1][-2].num_features

    if out_feats_size is None:
        self.feats_mapping = None
    elif n_layers == 1:
        self.feats_mapping = nn.Linear(in_feats_size, out_feats_size, bias=False)
    elif n_layers >= 2:
        # Define the size of the intermediate layers based on the output size
        intermediate_size = out_feats_size * 2

        # Define the model
        layers = [nn.Linear(in_feats_size, intermediate_size), nn.ReLU()]
        for _ in range(n_layers - 2):
            layers.append(nn.Linear(intermediate_size, intermediate_size))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(intermediate_size, out_feats_size))
        self.feats_mapping = nn.Sequential(*layers)
    else:
        raise ValueError(f"Invalid number of layers: {n_layers}")


@register_method
def get_feats_shape(self) -> int:
    """
    Get the features shape.

    Args:
        None

    Returns:
        int: The features shape.
    """

    return self.features[-1].out_channels


@register_method
def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
    """
    Forward method for the MobileNetV3 model.
    (Overrided from the original one to return also the features)

    Args:
        x (torch.Tensor): The input tensor.

    Returns:
        torch.Tensor: The logits and the features.
    """

    x = self.features(x)

    x = self.avgpool(x)
    f = torch.flatten(x, 1)

    if self.feats_mapping is not None:
        f = self.feats_mapping(f)

    return f


@register_method
def get_device(self) -> torch.device:
    """
    Get the device of the model.

    Args:
        None

    Returns:
        torch.device: The device of the model.
    """

    return next(self.parameters()).device


###############################################################################


@hydra.main(config_path="../../conf", config_name="mobilenetv3", version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main function to run the simulation.

    Args:
        cfg (DictConfig): The configuration object.
    """

    ## Print general information about the simulation (Date number of available gpus etc)
    logger.info("Starting simulation %s", date.now())

    ## Get experiment output dir
    save_path = Path(HydraConfig.get().runtime.output_dir)
    logger.info("Experiment will be saved in: %s", save_path)

    ## Setup logging (if present use MLFlow otherwise use tensorboard)
    if cfg.mlflow is not None:
        run_name = instantiate(cfg.mlflow)
        if run_name is None:
            # Get client model name
            client_function = getattr(
                import_module(".".join(cfg.client_model._target_.split(".")[:2])),
                cfg.client_model._target_.split(".")[2],
            )
            client_module = sys.modules[client_function.__module__]
            client_name = (
                client_module._target_class.__name__  # pylint: disable=protected-access
            )

            # Define the default run name
            run_name = (
                f"{client_name}"
                + f"_{cfg.pretraining.dts.name}"
                + f"_{date.now():%d-%m-%Y@%H:%M:%S}"
            )

        # Extract tge full command executed
        full_command = " ".join([sys.executable] + sys.argv)

        # Extarct the configuration parameters
        # Flatten the configuration dictionary to a single level
        # This is useful to log the configuration parameters in MLFlow
        # and to avoid nested dictionaries
        config_params = flatten_conf_dict(cfg)

        data_logger = {
            "mlflow": {
                "run_name": run_name,
                "run_id": None,
                "executed_command": full_command,
                "config_params": config_params,
            }
        }
    else:
        data_logger = {"tensorboard": SummaryWriter(log_dir=save_path / "tensorboard")}

    ## Set the seed
    torch_gen = set_seed(cfg.random_seed)

    ## Set the device
    device = set_device()

    ## Set the cache directory for torch hubs
    set_torch_hubs_cache_dir(cfg.data_folder)

    ## Define the model
    # Get the features shape from the checkpoint if it is provided
    # otherwise get it from the configuration file
    if cfg.checkpoint is not None:
        f_size = _get_feats_shape(cfg.checkpoint["uri"])
    elif cfg.feats_size is not None:
        f_size = cfg.feats_size
    else:
        f_size = 2_048

    # Initialize the model
    model = instantiate(
        cfg.client_model,
        out_feats_size=f_size,
    )
    head = instantiate(
        cfg.classifier,
        features=f_size,
        num_classes=get_dts()[cfg.pretraining.dts.name]["n_classes"],
    )

    ## Training and evaluation step
    trainer = Trainer(
        model=model,
        head=head,
        n_classes=get_dts()[cfg.pretraining.dts.name]["n_classes"],
        device=device,
        loss=(
            cfg.pretraining.loss
            if not cfg.proto_train
            else cfg.pretraining.prototype_distance
        ),
        optimizer=cfg.pretraining.optim,
        module2train=cfg.module2train,
        proto_train=cfg.proto_train,
        data_folder=cfg.data_folder,
        save_folder=save_path,
        checkpoint=cfg.checkpoint,
        eval=cfg.eval_only,
        data_logger=data_logger,
        log_every=cfg.log_every,
        evaluate_every=cfg.eval_every,
        early_stopping=cfg.early_stopping,
    )

    # Load the pretraining dataset
    if (
        cfg.checkpoint is None
        or (cfg.resume_train and (cfg.checkpoint is not None))
        or (cfg.eval_only and (cfg.checkpoint is not None))
    ):
        trainer.set_data(
            dataset_info=cfg.pretraining.dts,
            batch_size=cfg.batch_size,
            generator=torch_gen,
            transforms={
                "train": instantiate(cfg.train_data_tr),
                "val": instantiate(cfg.val_data_tr),
            },
        )

        # Train the model
        trainer(
            n_epochs=cfg.epochs,
            scheduler=parse_def_conf(cfg.pretraining, "scheduler"),
        )


def _get_feats_shape(ckpt_path: Union[str, Path]) -> int:
    """
    Get the features shape from the checkpoint.

    Args:
        ckpt_path (Union[str, Path]): The path to the checkpoint.

    Returns:
        int: The features shape.
    """

    # Load the model
    model = torch.load(ckpt_path, weights_only=False, map_location="cpu")["model"]

    # Get the features shape
    try:
        return model["feats_mapping.weight"].shape[0]
    except KeyError:
        return model["feats_mapping.0.weight"].shape[0]


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
