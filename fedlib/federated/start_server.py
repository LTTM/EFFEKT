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

import atexit
import os
import sys
import warnings
from datetime import datetime as date
from importlib import import_module
from pathlib import Path

import mlflow
from hydra.utils import instantiate
from torch.utils.tensorboard.writer import SummaryWriter

# Set deployment mode
os.environ["FLOWER_MODE"] = "deployment"
os.environ["FLOWER_DEVICE_TYPE"] = "server"

# Add more time for MLFlow HTTP requests
os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = "300"
os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "5"
os.environ["MLFLOW_SAFE_LOG"] = "1"

# Add system path to import the modules when the script is executed as main
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

# Setup file logging BEFORE importing any fedlib module
from fedlib.federated.setup_logging import setup_file_logging  # noqa: E402

save_path, log_file_path, cfg = setup_file_logging(log_file_name="server")

# Now import fedlib modules (Logger will pick up FEDLIB_LOG_FILE_PATH)
from fedlib import get_dts, get_no_embeddings_strategies  # noqa: E402
from fedlib.common import flatten_conf_dict, parse_def_conf  # noqa: E402
from fedlib.logging import Logger, safe_mlflow_run  # noqa: E402
from fedlib.logging.mqtt_power_logger import PowerMonitor  # noqa: E402
from fedlib.setup import set_device, set_seed, set_torch_hubs_cache_dir  # noqa: E402
from fedlib.trainers import FedTrainer  # noqa: E402

# Define the logger to use (now with file handler configured)
logger = Logger(name=__name__, level="info").get_logger()


# Set the warnings to be ignored
warnings.filterwarnings("ignore", category=DeprecationWarning)


# Make sure that the 'modules' name points to 'fedlib' package
sys.modules["modules"] = sys.modules["fedlib"]


## Print general information about the simulation
logger.info("[STARTING THE SERVER]")
logger.info("Current date and time: %s", date.now())
logger.info("Experiment will be saved in: %s", save_path)
logger.info("File log path set to: %s", log_file_path)

## Setup logging (if present use MLFlow otherwise use tensorboard)
if cfg.mlflow is not None:
    # Define the run name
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
            + f"_{cfg.federated.dts.name}"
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

    # Start the MLFlow run and get the id
    # Check if should be used save logger or not
    mlflow_safe_log = os.environ.get("MLFLOW_SAFE_LOG", "0")
    if mlflow_safe_log == "1":
        mlflow_log_func = safe_mlflow_run
    else:
        mlflow_log_func = mlflow.start_run

    with mlflow_log_func(
        run_id=data_logger["mlflow"]["run_id"],
        run_name=data_logger["mlflow"]["run_name"],
        log_system_metrics=False,
    ):
        # Log all the params
        tags = {
            "federated_dts": cfg.federated.dts.name,
        }
        params = {
            "executed_command": data_logger["mlflow"]["executed_command"],
            "experiment_save_folder": save_path,
            **data_logger["mlflow"]["config_params"],
        }
        mlflow.log_params(params)
        run = mlflow.active_run()
        run_id = run.info.run_id if run is not None else None
        data_logger["mlflow"]["run_id"] = run_id

    # Log the run id
    logger.info(
        "MLFlow logging enabled with run name: %s | run id: %s",
        data_logger["mlflow"]["run_name"],
        data_logger["mlflow"]["run_id"],
    )
else:
    data_logger = {"tensorboard": SummaryWriter(log_dir=save_path / "tensorboard")}
    logger.info("TensorBoard logging enabled with log dir: %s", save_path / "tensorboard")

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
    client_dataloader_workers=parse_def_conf(
        cfg, "federated_client_dataloader_workers"
    ),
    data_logger=data_logger,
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

## Define the server
fed_trainer.set_server(
    strategy=cfg.federated.strategy,
    num_rounds=cfg.num_rounds,
    log_every=cfg.save_fed_model_interval,
    eval_every=cfg.fed_eval_every_round,
    class_debias=cfg.fed_server_class_debias,
    class_debias_weight=cfg.fed_server_class_debias_weight,
    server_dp=parse_def_conf(cfg.federated, "server_dp"),
)

## If required start also the power logging
power_monitor = os.environ.get("FEDLIB_ENABLE_POWER_MONITORING", "0")
mqtt_broker = os.environ.get("FEDLIB_MQTT_BROKER_URL", None)
if power_monitor == "1" and mqtt_broker is not None and mqtt_broker != "":
    power_monitor = PowerMonitor(
        mqtt_broker=mqtt_broker,
        log_interval=1,
        log_power2console=False,
    )
    power_monitor.start(
        mlflow_run_id=(
            data_logger["mlflow"]["run_id"] if "mlflow" in data_logger else None
        ),
        mlflow_run_name=(
            data_logger["mlflow"]["run_name"] if "mlflow" in data_logger else None
        ),
        csv_file=save_path / "power_monitor.csv",
    )

    # Make sure to stop the power monitor at exit
    atexit.register(power_monitor.stop)

## Get the server app
app = fed_trainer.get_server_app()


# Required for multiprocessing
if __name__ == "__main__":
    pass
