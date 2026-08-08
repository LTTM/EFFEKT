"""
This file contains the constants that are used in the project

Author: Matteo Caligiuri
"""

# Define what to export
__all__ = ["ALLOWED_MODULE2TRAIN", "ACCEPTED_DATA_LOGGER", "ALLOWED_PROTO_SPLITS"]

# During the FED training, the client will train only the specified module
ALLOWED_MODULE2TRAIN = ["all", "main", "head"]

# Accepted logger types for the data logger
ACCEPTED_DATA_LOGGER = ["mlflow", "tensorboard"]

# Allowed split types for prototype extraction
ALLOWED_PROTO_SPLITS = ["train", "val", "test", "all"]
