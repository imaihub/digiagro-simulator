from elements.camera_parameters import CameraParameters
from elements.datatypes.data_type import DataType


class DatasetConfig:
    """
    Class which contains info one the simulation data.
    """
    def __init__(self, config_name: str, creator: str, name: str, path: str, data_type: str, camera_parameters: CameraParameters) -> None:
        self.config_name = config_name
        self.name = name
        self.creator = creator
        self.path = path
        self.data_type: DataType = DataType[data_type.upper()]
        self.camera_parameters: CameraParameters = camera_parameters
