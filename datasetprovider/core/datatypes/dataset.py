from elements.datatypes.data_type import DataType


class Dataset:
    """
    Dataset metadata used by the DatasetProvider.

    :param name: Dataset display name.
    :param path: Path to the dataset file or image directory.
    :param data_type: Dataset type name. Must match a member of `DataType`.
    """

    def __init__(self, name: str, path: str, data_type: str) -> None:
        self.name = name
        self.path = path
        self.data_type = DataType[data_type.upper()]