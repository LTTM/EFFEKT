"""
Main script to run the simulation

Classes:
    None

Functions:
    main: Main function to run the simulation.

Constants:
    None

Exceptions:
    None

Authors: Matteo Caligiuri
         Francesco Barbato
"""

import os
import sys
import warnings
from datetime import datetime as date
from pathlib import Path

import torch.multiprocessing as mp

# Set deployment mode
os.environ["FLOWER_MODE"] = "deployment"
os.environ["FLOWER_DEVICE_TYPE"] = "client"

# Add system path to import the modules when the script is executed as main
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

# Setup file logging BEFORE importing any fedlib module
from fedlib.federated.setup_logging import setup_file_logging  # noqa: E402

save_path, log_file_path, cfg = setup_file_logging(log_file_name="client")

# Now import fedlib modules (Logger will pick up FEDLIB_LOG_FILE_PATH)
from fedlib import get_dts, get_no_embeddings_strategies  # noqa: E402
from fedlib.common import parse_def_conf  # noqa: E402
from fedlib.logging import Logger  # noqa: E402
from fedlib.setup import set_device, set_seed, set_torch_hubs_cache_dir  # noqa: E402
from fedlib.trainers import FedTrainer  # noqa: E402

# Define the logger to use
logger = Logger(name=__name__, level="info").get_logger()


# Set the warnings to be ignored
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Make sure that the 'modules' name points to 'fedlib' package
sys.modules["modules"] = sys.modules["fedlib"]


## Print general information about the simulation
logger.info("[STARTING THE CLIENT]")
logger.info("Current date and time: %s", date.now())
logger.info("Experiment will be saved in: %s", save_path)
logger.info("File log path set to: %s", log_file_path)

## Set the multiprocessing start method
try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass  # Already set

## Set the seed
torch_gen = set_seed(cfg.random_seed)

## Set the device
device = set_device()

## Set the cache directory for torch hubs
set_torch_hubs_cache_dir(cfg.data_folder)

fed_client_model = cfg.client_model
fed_head_model = cfg.classifier
fed_checkpoint = parse_def_conf(cfg, "federated_checkpoint")

# Create the fed-trainer object
fed_trainer = FedTrainer(
    s_model=cfg.server_model,
    c_model=fed_client_model,
    head=fed_head_model,
    n_classes=get_dts()[cfg.federated.dts.name]["n_classes"],
    criterion=cfg.federated.loss,
    optimizer=cfg.federated.optim,
    device=device,
    data_folder=cfg.data_folder,
    save_path=save_path,
    checkpoint=fed_checkpoint,
    dataloader_workers=parse_def_conf(cfg, "federated_dataloader_workers"),
    client_dataloader_workers=parse_def_conf(cfg, "federated_client_dataloader_workers"),
    data_logger=None,
)

# Load the federated dataset
# Check if the used strategy allows the use of embeddings or not
no_embeddings_strategies = get_no_embeddings_strategies()
strategy_name = cfg.federated.strategy._target_.split(".")[-1]
use_embeddings = strategy_name not in no_embeddings_strategies.keys()
logger.info(
    "Federated strategy: %s will %s embeddings",
    strategy_name,
    "ignore" if not use_embeddings else "use",
)
fed_trainer.set_data(
    dataset_info=cfg.federated.dts,
    batch_size=cfg.batch_size,
    client_batch_size=parse_def_conf(cfg, "client_batch_size"),
    partitioner=cfg.federated.partitioner,
    transforms=cfg.val_data_tr,
    seed=cfg.random_seed,
    generator=torch_gen,
    load_embeddings=use_embeddings,
)

## Define the client
fed_trainer.set_client(
    client_type=cfg.federated.client_type,
    client_dp=parse_def_conf(cfg.federated, "client_dp"),
)

## Get the client app
app = fed_trainer.get_client_app()


# Required for multiprocessing
if __name__ == "__main__":
    pass
