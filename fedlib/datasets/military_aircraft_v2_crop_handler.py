"""
Module to handle the MilitaryAircraft dataset.
The module provide all the tools necessary to download
and initilize the dataset.
https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset

Classes:
    MilitaryAircraft: MilitaryAircraft dataset wrapper.

Functions:
    None

Constants:
    SUPPORTED_SPLITS: List of supported splits.
    NUM_CLASSES: Number of classes in the dataset.
    NUM_SAMPLES: Number of samples for each split.

Exceptions:
    ValueError: Raised when the split is not supported.
    RuntimeError: Raised when the download fails.

Author: Matteo Caligiuri
"""

from fedlib.datasets.military_aircraft_handler import MilitaryAircraft
from fedlib.decorators import add_dts
from fedlib.logging import Logger, TqdmLogger

# Define what to export
__all__ = ["MilitaryAircraftV2Crop"]


# Define the logger to use
logger = Logger(name=__name__, level="info").get_logger()
tqdml = TqdmLogger(logger)


# Constants
SUPPORTED_SPLITS = ["train", "val"]
NUM_CLASSES = 95
NUM_SAMPLES = {"train": 25947, "val": 8568}


@add_dts
class MilitaryAircraftV2Crop(MilitaryAircraft):
    """
    MilitaryAircraftV2Crop dataset wrapper.
    MilitaryAircraftV2 is an updated version of the previous one with more data and better annotations.
    The cropped version uses only the cropped images around the aircraft.
    This class downlaod the correct data automatically if the root folder doesn't exist.
    Extarct it and split it in the correct folders.
    Following the format expected by the ImageFolder class.
    It also process the classes to put them in the same format of the other datasets.

    Args:
        root (Union[str, Path]): The root folder where the dataset will be saved.
        split (str, optional): The split of the dataset.
            Defaults to "train".
        transform (Optional[Callable]): None.
        target_transform (Optional[Callable]): None.
        download (bool): If True, downloads the dataset from the internet and puts it
            in root directory. If dataset is already downloaded, it is not downloaded
            again. Default: False.
    """

