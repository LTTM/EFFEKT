"""
This script is responsible for evaluating models across
multiple datasets in a federated learning setup.
It includes functionality for loading datasets, performing inference,
and computing metrics.

Classes:
    ConcatDataset: A dataset class that concatenates multiple datasets.

Functions:
    loader: Loads all the provided checkpoints and concatenates the heads.
    create_compose: Creates a transform module for preprocessing images.
    instantiate_models: Instantiates and loads models with the provided checkpoints.
    load_yaml_to_dict: Loads a YAML file into a Python dictionary.
    load_datasets: Loads datasets and returns a DataLoader for evaluation.
    inference: Performs inference on a dataset using a model and computes metrics.
    parse_datasets_to_load: Parses the datasets to load from the configuration.
    main: Main function coordinating the evaluation process.

Author: Matteo Caligiuri
        Francesco Barbato
"""

import os
from pathlib import Path

# Set higher logging level for Hydra (must be before importing hydra)
os.environ["HYDRA_FULL_ERROR"] = "1"

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from fedlib.common import parse_def_conf
from fedlib.datasets import load_datasets, parse_dts_to_load
from fedlib.logging import Logger
from fedlib.multi_domain import inference, load_or_create_domains_prototypes, loader
from fedlib.setup import set_device, set_seed, set_torch_hubs_cache_dir

# Define the logger
logger = Logger(name=__name__, level="info").get_logger()


@hydra.main(config_path="../../conf", config_name="multi_domain_eval", version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main function for multi-domain evaluation.

    Args:
        cfg (DictConfig): Configuration object from Hydra.
    """
    logger.info("=" * 70)
    logger.info("🚀 Starting Multi-Domain Evaluation...")
    logger.info("=" * 70)

    # Set random seed for reproducibility
    set_seed(cfg.random_seed)

    # Set device (GPU if available, else CPU)
    device = set_device()

    # Set torch.hub cache directory
    set_torch_hubs_cache_dir(cfg.data_folder)

    # Define which datasets to load
    try:
        domains = parse_dts_to_load(cfg.datasets, cfg.datasets_to_load)
    except ValueError as e:
        logger.error("❌ Error parsing datasets to load: %s", str(e))
        return

    logger.info("📊 Using the following domains: %s", ", ".join(domains))

    # Get the output folder from Hydra configuration
    output_folder = Path(HydraConfig.get().runtime.output_dir)
    output_folder.mkdir(parents=True, exist_ok=True)
    logger.info("📁 Output folder: %s", output_folder)

    # Create transforms
    logger.info("🎨 Loading image transforms...")
    tr = instantiate(cfg.data_tr)
    transforms = {"train": tr, "val": tr}
    logger.info("✅ Image transforms loaded successfully")

    # Loading or creating domain prototypes if needed
    if parse_def_conf(cfg, "domain_prototypes") is not None:
        logger.info("📦 Loading/Creating domain prototypes...")

        # Load the model to use for prototype creation
        logger.info("🤖 Loading model for prototype creation...")
        proto_model = instantiate(cfg.domain_prototypes.model)
        proto_model = proto_model.to(device)
        proto_model.eval()
        logger.info("✅ Model loaded successfully")

        # Create or load the domain prototypes
        prototypes = load_or_create_domains_prototypes(
            model=proto_model,
            device=device,
            split=cfg.domain_prototypes.split,
            transforms=transforms,
            domains=domains,
            proto_folder=cfg.domain_prototypes.folder_path,
            data_folder=cfg.data_folder,
        )

        logger.info("✅ Domain prototypes loaded/created successfully")
    else:
        logger.info("ℹ️ No domain prototypes configuration provided, skipping...")

        proto_model = None
        prototypes = None

    # Load all the checkpoints and instantiate the models
    logger.info("📦 Loading checkpoints and instantiating all the models...")
    models = loader(
        main_server_domain=parse_def_conf(cfg, "main_server_domain"),
        cdb=cfg.use_cbd,
        domains=domains,
        normalize=cfg.normalize_weights,
        data_folder=Path(cfg.data_folder),
        models_cfg=cfg.models_config,
        torch_device=device,
        proto_model=proto_model,
    )
    logger.info("✅ Models successfully loaded and instantiated")

    # Load the datasets
    logger.info("📂 Loading datasets...")
    dataloaders = load_datasets(
        domains_to_load=domains,
        batch_size=cfg.batch_size,
        data_folder=Path(cfg.data_folder),
        num_workers=cfg.num_workers,
        transforms=transforms,
    )
    logger.info("✅ Datasets loaded successfully")

    # Perform inference
    logger.info("🔄 Starting inference...")
    metrics = inference(
        models=models,
        dataloaders=dataloaders,
        domains=domains,
        torch_device=device,
        output_folder=output_folder,
        prototypes=prototypes,
    )
    logger.info("✨ Inference completed")

    # Log the metrics
    logger.info("=" * 70)
    logger.info("📊 INFERENCE METRICS")
    logger.info("=" * 70)
    logger.info("🧪 CDB Enabled: %s", "Yes" if cfg.use_cbd else "No")
    logger.info(
        "⚖️  Weights Normalization: %s", "Yes" if cfg.normalize_weights else "No"
    )
    logger.info("🔧 Feature Normalization: %s", "Yes" if cfg.normalize_feats else "No")
    if prototypes is not None:
        logger
    logger.info("-" * 70)
    for key, value in metrics.items():
        logger.info("📈 %-30s: %6.2f%%", key, value * 100)
    logger.info("=" * 70)
    logger.info("✅ Multi-Domain Evaluation Completed Successfully!")
    logger.info("=" * 70)

    # Save the metrics to a file keeping formatting
    metrics_file = output_folder / "multi_eval_metrics.txt"
    with open(metrics_file, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("📊 INFERENCE METRICS\n")
        f.write("=" * 70 + "\n")
        f.write("🧪 CDB Enabled: {}\n".format("Yes" if cfg.use_cbd else "No"))
        f.write(
            "⚖️  Weights Normalization: {}\n".format(
                "Yes" if cfg.normalize_weights else "No"
            )
        )
        f.write(
            "🔧 Feature Normalization: {}\n".format(
                "Yes" if cfg.normalize_feats else "No"
            )
        )
        if prototypes is not None:
            f.write("🔧 Domain Prototypes Used: Yes\n")
        else:
            f.write("🔧 Domain Prototypes Used: No\n")
        f.write("-" * 70 + "\n")
        for key, value in metrics.items():
            f.write("📈 {:<30}: {:6.2f}%\n".format(key, value * 100))
        f.write("=" * 70 + "\n")


if __name__ == "__main__":
    main()
