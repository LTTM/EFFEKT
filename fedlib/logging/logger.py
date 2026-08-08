"""
Module that contains the code to initialize the
logger and the console handler.

Classes:
    Logger: Logger class that allows
        to create a logger with a specific name and format.
    TqdmLogger: File-like
        class redirecting tqdm progress bar to given logging logger.
    MLFlowNameFilter: Formatter class that changes the logger name to "mlflow".

Functions:
    instantiate_mlflow: Instantiate the mlflow logging.
    log2logger: Log the data to the logger.

Constants:
    LOG_LEVELS: Dictionary that maps the log levels to their corresponding values.
    LOGGER_FORMAT: Default format for the logger.
    LOGGER_DATE_FORMAT: Default date format for the logger.

Exceptions:
    ValueError (Exception): Raised when the logger is not accepted.

Author: Matteo Caligiuri
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

try:
    from colorlog import ColoredFormatter
except ImportError:  # pragma: no cover
    ColoredFormatter = None

import mlflow
from matplotlib import figure
from matplotlib import pyplot as plt
from torch.utils.tensorboard import SummaryWriter

from fedlib.constants import ACCEPTED_DATA_LOGGER

# Define what to export
__all__ = [
    "Logger",
    "TqdmLogger",
    "instantiate_mlflow",
    "safe_mlflow_run",
    "log2logger",
    "MLFlowNameFilter",
    "FlowerSpacingFilter",
]


# Constants
LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}
LOGGER_FORMAT = "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s"
LOGGER_DATE_FORMAT = "%d/%m/%Y %H:%M:%S"


class Logger:
    """
    Logger class that allows to create a logger with a
    specific name and format.

    Args:
        name (str): The name of the logger.
        level (str): The level of the logger.
        f (Optional[str]): The format of the logger.
    """

    def __init__(self, name: str, level: str, f: Optional[str] = None) -> None:
        # Parse the name
        name = name.split(".")[-1]

        # Create the logger
        self.logger = logging.getLogger(name)

        # Get root logger
        root_logger = logging.getLogger()

        # Configure file handler FIRST (once, using environment variable as flag)
        # This ensures ALL logs (including Flower's) go to the file
        if os.environ.get("FEDLIB_FILE_HANDLER_CONFIGURED") != "1":
            log_file = os.environ.get("FEDLIB_LOG_FILE_PATH", None)

            if log_file is not None:
                # Create directory if it doesn't exist
                log_file_path = Path(log_file)
                log_file_path.parent.mkdir(parents=True, exist_ok=True)

                # Create and add file handler to root logger
                file_handler = logging.FileHandler(log_file_path, mode="a")
                file_handler.addFilter(FlowerSpacingFilter())
                file_handler.setFormatter(
                    logging.Formatter(
                        fmt="[%(asctime)s][%(levelname)s]%(flwr_spacer)s[%(name)s] %(message)s",
                        datefmt=LOGGER_DATE_FORMAT,
                    )
                )
                root_logger.addHandler(file_handler)

                # Set environment variable to mark file handler as configured
                os.environ["FEDLIB_FILE_HANDLER_CONFIGURED"] = "1"

        # Ensure that at least the root logger has a console handler when Hydra
        # is not orchestrating logging. Hydra injects handlers automatically, so
        # we only create a fallback handler if none are configured yet.

        # Check if there's already a console StreamHandler (not FileHandler)
        has_console_handler = any(
            isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
            for h in root_logger.handlers
        )

        if not has_console_handler:
            # Remove Flower's console handlers to avoid duplication
            flwr_logger = logging.getLogger("flwr")
            for handler in flwr_logger.handlers[:]:
                if isinstance(handler, logging.StreamHandler) and not isinstance(
                    handler, logging.FileHandler
                ):
                    flwr_logger.removeHandler(handler)

            # Add our console handler to root
            handler = logging.StreamHandler()
            handler.addFilter(FlowerSpacingFilter())
            if ColoredFormatter is not None:
                handler.setFormatter(
                    ColoredFormatter(
                        fmt="%(log_color)s%(levelname)s%(reset)s :%(flwr_spacer)s[%(name)s] %(message)s",
                        log_colors={
                            "DEBUG": "purple",
                            "INFO": "green",
                            "WARNING": "yellow",
                            "ERROR": "red",
                            "CRITICAL": "red",
                        },
                    )
                )
            else:
                handler.setFormatter(
                    logging.Formatter(
                        fmt="%(levelname)s :%(flwr_spacer)s[%(name)s] %(message)s"
                    )
                )
            root_logger.addHandler(handler)

            # Set the root logger level
            root_logger.setLevel(LOG_LEVELS[level.upper()])

        # Set the logger level
        self.logger.setLevel(LOG_LEVELS[level.upper()])

        # Set the format
        self.set_format(f)

    def get_logger(self) -> logging.Logger:
        """Return the logger."""
        return self.logger

    def set_format(self, f: Optional[str] = None) -> None:
        """
        Set the format of the logger.

        Args:
            f (Optional[str]): The format of the logger.

        Returns:
            None
        """

        # Set the default format
        if f is None:
            f = LOGGER_FORMAT

        # Define the formatter
        formatter = logging.Formatter(fmt=f, datefmt=LOGGER_DATE_FORMAT)

        # Set the formatter
        for handler in self.logger.handlers:
            handler.setFormatter(formatter)


class TqdmLogger:
    """
    File-like class redirecting tqdm progress bar to given logging logger.
    To use it, create an instance of this class and pass it to the
    `file` argument of the tqdm function.

    Args:
        logger (logging.Logger): The logger to redirect the tqdm progress bar.
    """

    def __init__(self, logger: logging.Logger) -> None:
        self.logger = logger

    def write(self, msg: str) -> None:
        """
        Use the logger to write the message.

        Args:
            msg (str): The message to write.
        """

        self.logger.info(msg.lstrip("\r"))

    def flush(self) -> None:
        """
        Do nothing.
        """


class MLFlowNameFilter(logging.Filter):
    """
    Formatter class that changes the logger name to 'mlflow'.
    """

    def filter(self, record):
        record.name = "mlflow"
        return True


class FlowerSpacingFilter(logging.Filter):
    """Compute Flower-style spacing between colon and message."""

    def filter(self, record):
        record.flwr_spacer = " " * max(0, 8 - len(record.levelname))
        return True


def instantiate_mlflow(
    tracking_uri: str,
    experiment_name: str,
    experiment_description: Optional[str] = None,
    experiment_tags: Optional[Dict[str, str]] = None,
    run_name: Optional[str] = None,
) -> Optional[str]:
    """
    Instantiate the mlflow object.

    Args:
        tracking_uri (str): The uri of the mlflow server.
        experiment_name (str): The name of the experiment.
        experiment_description (Optional[str]): The description of the experiment.
        experiment_tags (Optional[Dict[str, str]]): The tags of the experiment.
        run_name (Optional[str]): The name of the run.

    Returns:
        Optional[str]: The name of the run.
    """

    # Set the experiment tags
    if experiment_tags is None:
        experiment_tags = {}

    # Set the tracking uri
    mlflow.set_tracking_uri(tracking_uri)

    # Check if the experiment already exists
    if mlflow.get_experiment_by_name(experiment_name) is None:
        # Create the experiment
        mlflow_client = mlflow.MlflowClient(tracking_uri=tracking_uri)

        experiment_tags["mlflow.note.content"] = experiment_description

        artifact_location = f"mlflow-artifacts:/{experiment_name}"

        mlflow_client.create_experiment(
            experiment_name, artifact_location=artifact_location, tags=experiment_tags
        )

    # Set the experiment
    mlflow.set_experiment(experiment_name)

    # Return the run name (could be None)
    return run_name


# Define the logger to use
default_logger = Logger(name=__name__, level="info").get_logger()


def safe_mlflow_run(*args, **kwargs):
    """
    Wrapper sicuro per mlflow.start_run() che non fa fallire in caso di errori.

    Può essere usato sia come context manager che come chiamata diretta:

    Con with:
        with safe_mlflow_run(...) as run:
            mlflow.log_metric(...)

    Senza with:
        run = safe_mlflow_run(...)
        mlflow.log_metric(...)
        mlflow.end_run()

    Returns:
        ActiveRun o None se c'è un errore.
    """
    try:
        return mlflow.start_run(*args, **kwargs)
    except Exception as e:
        default_logger.warning(f"MLflow error: {e}. Continuing without logging.")
        return None


def log2logger(
    logger_service: Dict[str, Any],
    data: Dict[str, Union[str, int, float, figure.Figure]],
    epoch: Optional[int] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    Log the data to the logger.

    Args:
        logger_service (Dict[str, Any]): The logger to use.
        epoch (Optional[int], optional): The current epoch. Defaults to None.
        data (Dict[str, Union[str, int, float, matplotlib.figure.Figure]): The data to log.
        logger (Optional[logging.Logger], optional): The logger to use. Defaults to None.

    Returns:
        None
    """

    # Check if the logger_service is accepted
    if list(logger_service.keys())[0] not in ACCEPTED_DATA_LOGGER:
        raise ValueError(
            f"Logger {logger_service} not accepted. Choose one of {ACCEPTED_DATA_LOGGER}"
        )
    elif list(logger_service.keys())[0] == "tensorboard":
        # Check that the writer is present and is a SummaryWriter
        writer = logger_service["tensorboard"]
        if not isinstance(writer, SummaryWriter):
            raise ValueError("The writer must be a SummaryWriter.")

    logger_service = list(logger_service.keys())[0]

    # Define the logger_service function
    if logger_service == "mlflow":

        def log_metric_with_sync(*args, **kwargs):
            kwargs["synchronous"] = False
            mlflow.log_metric(*args, **kwargs)

        def log_figure_with_sync(*args, **kwargs):  # pylint: disable=unused-argument
            file_name = f"{args[0]}_{args[2]}.pdf"
            mlflow.log_figure(figure=args[1], artifact_file=file_name)

        log = log_metric_with_sync
        log_fig = log_figure_with_sync
    elif logger_service == "tensorboard":
        log = writer.add_scalar
        log_fig = writer.add_figure
    else:
        raise ValueError(
            f"Logger {logger_service} not accepted. Choose one of {ACCEPTED_DATA_LOGGER}"
        )

    # Check if the logger is provided
    if logger is None:
        logger = default_logger

    # Check if should be used save logger or not
    mlflow_safe_log = os.environ.get("MLFLOW_SAFE_LOG", "0")

    # Log the data
    for key, value in data.items():
        try:
            if isinstance(value, figure.Figure):
                log_fig(key, value, epoch)
                plt.close(value)
            else:
                log(key, value, epoch)
        except Exception as e:
            if mlflow_safe_log == "1":
                default_logger.error(
                    f"Failed to log {key} at epoch {epoch} due to {e}, skipping logging for this item."
                )
            else:
                raise e
