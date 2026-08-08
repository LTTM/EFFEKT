"""
Script for extracting and caching embeddings from pre-trained DINOv2 models.

This module generates feature embeddings for specified datasets using a pre-trained
DINOv2 model and caches them for later use in federated learning experiments.
The embeddings are computed on the training split and saved as PyTorch tensors.

Classes:
    None

Functions:
    main: Main function coordinating the embedding extraction process.

Author: Matteo Caligiuri
        Francesco Barbato
"""

import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

# Set higher logging level for Hydra (must be before importing hydra)
os.environ["HYDRA_FULL_ERROR"] = "1"

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig
from tqdm import tqdm

from fedlib.datasets import load_datasets, parse_dts_to_load
from fedlib.logging import Logger, TqdmLogger
from fedlib.setup import set_device, set_seed, set_torch_hubs_cache_dir

# Define the logger
logger = Logger(name=__name__, level="info").get_logger()
tqdm_logger = TqdmLogger(logger)


@hydra.main(config_path="../../conf", config_name="create_embeddings", version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main function for embedding extraction.

    Args:
        cfg (DictConfig): Configuration object from Hydra.
    """
    logger.info("=" * 70)
    logger.info("🚀 Starting Embedding Extraction...")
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

    logger.info("📊 Processing the following datasets: %s", ", ".join(domains.keys()))
    logger.info("📊 Considering split: %s", cfg.split)

    # Get the output folder from Hydra configuration
    output_folder = Path(HydraConfig.get().runtime.output_dir)
    output_folder.mkdir(parents=True, exist_ok=True)
    logger.info("📁 Output folder: %s", output_folder)

    # Create embeddings output directory
    embeddings_folder = Path(cfg.embeddings_folder)
    embeddings_folder.mkdir(parents=True, exist_ok=True)
    logger.info("💾 Embeddings will be saved to: %s", embeddings_folder)

    # Create transforms
    logger.info("🎨 Loading image transforms...")
    tr = instantiate(cfg.data_tr)
    transforms = {"train": tr, "val": tr}
    logger.info("✅ Image transforms loaded successfully")

    # Load and initialize the model
    logger.info("📦 Loading model...")
    model = instantiate(cfg.model)
    model = model.to(device)
    model.eval()
    logger.info("✅ Model loaded successfully")

    # Load the datasets
    logger.info("� Loading datasets...")
    dataloaders = load_datasets(
        domains_to_load=domains,
        batch_size=1,  # Use batch size 1 for per-sample embedding extraction
        data_folder=Path(cfg.data_folder),
        num_workers=cfg.num_workers,
        transforms=transforms,
        split=cfg.split,
        use_tqdm_logger=True,
    )
    logger.info("✅ Datasets loaded successfully")

    # Process each dataset
    for dts_name, dataloader in zip(domains.keys(), dataloaders):
        logger.info("=" * 70)
        logger.info("Processing dataset: %s", dts_name)
        logger.info("=" * 70)

        dataset = dataloader.dataset
        logger.info("📊 Dataset contains %d samples", len(dataset))

        # Initialize cache dictionary to store embeddings
        # Format: {image_path: (label, embedding_tensor)}
        cache = {}

        logger.info("🔄 Extracting embeddings...")

        # Process dataset with inference disabled for efficiency
        with torch.inference_mode():
            # Extract features for each image in the dataset
            with redirect_stdout(tqdm_logger), redirect_stderr(tqdm_logger):
                for fname, (x, y, _) in tqdm(
                    zip(dataset.image_paths, dataset),
                    total=len(dataset),
                    desc=f"Processing {dts_name}",
                    unit="img",
                    colour="green",
                ):
                    # Normalize file path format (handle Windows/Unix path differences)
                    file_name = fname.replace("\\", "/")

                    # Remove the first / if present
                    if file_name.startswith("/"):
                        file_name = file_name[1:]

                    # Prepare input tensor: add batch dimension and move to device
                    img = x.to(device).unsqueeze(0)

                    # Extract features using the model
                    f = model(img)

                    # Store the label and embedding in cache
                    # f[0] extracts the feature vector from the batch
                    cache[file_name] = (y, f[0])

        # Save the embeddings cache to disk
        embedding_name = dataset.__class__.__name__.lower()
        output_path = embeddings_folder / f"{embedding_name}.pth"
        logger.info("💾 Saving embeddings to: %s", output_path)
        torch.save(cache, str(output_path))

        logger.info("✨ Completed processing %s", dts_name)
        logger.info("✨ Total embeddings extracted: %d", len(cache))

    logger.info("=" * 70)
    logger.info("✅ Embedding Extraction Completed Successfully!")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
