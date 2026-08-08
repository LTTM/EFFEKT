"""
Init file for the datasets packages.

Author: Matteo Caligiuri
"""

from .central_asian_food_handler import CentralAsianFood
from .compcars_handler import CompCars, CompCarsYear
from .cub200_handler import CUB200
from .data_handler import load_dts, load_fed_dts
from .def_dataset import DefDataset
from .fgvc_aircraft_handler import FGVCAircraft
from .food101_handler import Food101
from .imagenet_handler import ImageNet
from .imagenet_pets import ImageNetPets
from .inaturalist_handler import INaturalist
from .military_aircraft_crop_handler import MilitaryAircraftCrop
from .military_aircraft_handler import MilitaryAircraft
from .military_aircraft_v2_crop_handler import MilitaryAircraftV2Crop
from .military_aircraft_v2_handler import MilitaryAircraftV2
from .mnist_handler import MNIST
from .multi_dts_handler import load_datasets, parse_dts_to_load
from .na_birds_handler import NABirds
from .oxford_pets_handler import OxfordPets
from .stanford_dogs_handler import StanfordDogs
from .stanfordcars_handler import StanfordCars
from .uecfood256_handler import UECFOOD256

__all__ = [
    "DefDataset",
    "load_dts",
    "load_fed_dts",
    "ImageNet",
    "ImageNetPets",
    "MNIST",
    "INaturalist",
    "Food101",
    "StanfordCars",
    "CompCars",
    "CompCarsYear",
    "CentralAsianFood",
    "UECFOOD256",
    "CUB200",
    "FGVCAircraft",
    "OxfordPets",
    "NABirds",
    "MilitaryAircraftCrop",
    "MilitaryAircraft",
    "MilitaryAircraftV2Crop",
    "MilitaryAircraftV2",
    "StanfordDogs",
    "load_datasets",
    "parse_dts_to_load",
]
