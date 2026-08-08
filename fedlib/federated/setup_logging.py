"""
Setup logging configuration before any logger is instantiated.

This module must be imported BEFORE any fedlib module that creates loggers.

Functions:
    setup_file_logging: Configure file logging path from Hydra config.

Author: Matteo Caligiuri
"""

import os
from datetime import datetime as date
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from hydra import compose, initialize_config_dir


def setup_file_logging(log_file_name: Optional[str] = None) -> Tuple[Path, Path, Dict[str, Any]]:
    """
    Setup file logging by loading Hydra config and setting FEDLIB_LOG_FILE_PATH.

    This function must be called BEFORE any Logger instance is created.

    Args:
        log_file_name (Optional[str]): Name of the log file. If None, defaults to

    Returns:
        save_path (Path): The directory where logs and outputs will be saved.
        log_file_path (Path): The path to the log file.
        cfg (Dict[str, Any]): The loaded Hydra configuration.
    """
    # Loading Hydra
    config_dir = os.environ.get("FEDLIB_CONFIG_DIR", None)
    assert config_dir is not None, "FEDLIB_CONFIG_DIR environment variable must be set"

    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name="base_deploy")

    # Get experiment output dir
    now = date.now()
    save_path = (
        Path(cfg.flwr_run_out_dir)
        / Path(f"{now:%d-%m-%Y}")
        / Path(f"{now:%H-%M-%S-%f}")
    )

    # Define the file logger path
    log_file_name = f"{log_file_name}.log" if log_file_name is not None else "experiment.log"
    log_file_path = save_path / log_file_name
    os.environ["FEDLIB_LOG_FILE_PATH"] = str(log_file_path)

    return save_path, log_file_path, cfg
