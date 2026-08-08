"""
Domain Prototype Extractor Script

This script extracts domain-specific prototypes from pretrained datasets using
a MobileNetV3-small model. The prototypes represent average feature representations
for each class in each dataset, which can be used for transfer learning or
federated learning initialization.

The script:
1. Loads multiple datasets specified in the Hydra configuration
2. Instantiates a MobileNetV3-small model
3. Extracts features for all samples in each dataset
4. Computes per-class prototypes by averaging features
5. Saves prototypes to disk organized by dataset name

Classes:
    None

Functions:
    main: Main function coordinating the prototype extraction process.

Constants:
    None

Exceptions:
    None

Author: Matteo Caligiuri
        Francesco Barbato
"""

import os
import warnings
from pathlib import Path

# Set higher logging level for Hydra (must be before importing hydra)
os.environ["HYDRA_FULL_ERROR"] = "1"

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from fedlib.common import load_yaml_to_dict
from fedlib.logging import Logger, TqdmLogger
from fedlib.multi_domain import create_domains_prototypes
from fedlib.setup import set_device, set_seed, set_torch_hubs_cache_dir

# Define the logger with the same format as main.py
logger = Logger(name=__name__, level="info").get_logger()
tqdm_logger = TqdmLogger(logger)

# Suppress warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


@hydra.main(config_path="../../conf", config_name="proto_extractor", version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main function for domain prototype extraction.

    This function:
    1. Sets up the environment (seed, device, output directories)
    2. Instantiates the MobileNetV3 model
    3. Loads each dataset specified in the configuration
    4. Extracts prototypes for each dataset
    5. Saves the prototypes to disk

    Args:
        cfg (DictConfig): Hydra configuration object containing all parameters.

    Returns:
        None
    """

    logger.info("🚀 Starting domain prototype extraction...")

    # Set random seed for reproducibility
    set_seed(cfg.random_seed)

    # Set device (GPU if available, else CPU)
    device = set_device()

    # Set torch.hub cache directory
    set_torch_hubs_cache_dir(cfg.data_folder)

    # Get output directory from Hydra
    save_path = Path(HydraConfig.get().runtime.output_dir)
    logger.info("📁 Hydra output directory: %s", save_path)

    # Create output directory for prototypes
    proto_output_dir = Path(cfg.proto_output_folder)
    logger.info("📦 Prototypes will be saved to: %s", proto_output_dir)

    # Instantiate the MobileNetV3 model
    logger.info("🤖 Instantiating MobileNetV3-small model...")
    model = instantiate(cfg.client_model)
    model = model.to(device)
    model.eval()
    logger.info("✅ Model instantiated successfully")
    logger.info("📊 Model feature dimension: %d", model.get_feats_shape())

    # Instantiate data transformations
    logger.info("🔧 Setting up data transformations...")
    tr = instantiate(cfg.data_tr)
    transforms = {"train": tr, "val": tr}

    # Load the datasets DictConfig
    logger.info("📥 Loading datasets configuration...")
    datasets = {}
    for dataset_config in cfg.datasets:
        dataset_domain = dataset_config["domain"]
        dataset_cfg_dict = load_yaml_to_dict(dataset_config["conf_path"])
        dataset_cfg = DictConfig(dataset_cfg_dict, parent=cfg)
        datasets[dataset_domain] = dataset_cfg
    logger.info("✅ Datasets configuration loaded.")

    # Process each dataset
    create_domains_prototypes(
        model=model,
        datasets=datasets,
        transforms=transforms,
        device=device,
        data_folder=cfg.data_folder,
        prototype_out_folder=proto_output_dir,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        split=cfg.split,
        log_split_lines=True,
    )

    logger.info("=" * 70)
    logger.info("✨ Domain prototype extraction completed!")
    logger.info("📦 All prototypes saved to: %s", proto_output_dir)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
