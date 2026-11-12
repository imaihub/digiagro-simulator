from enum import Enum


class DataType(Enum):
    """
    Type of the simulation data, either a format which Pillow can load in or .tiff.
    """
    GEOTIFF = 1
    BASIC = 2
