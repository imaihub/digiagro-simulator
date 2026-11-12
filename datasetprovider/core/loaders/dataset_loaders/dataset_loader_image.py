import math
import os
from typing import Callable, Optional

import cv2
import numpy as np

from datasetprovider.core.loaders.base.dataset_loader import (
    BaseDatasetLoader,
    CancelCheck,
    DatasetBuildCancelled,
    remove_if_exists,
    temp_path_for,
    write_image_atomically,
)
from elements.dataset_config import DatasetConfig
from elements.image_io import DATASET_IMAGE_EXTENSIONS, list_dataset_images, load_image_numpy
from elements.utils.logger import Logger


class DatasetLoaderImage(BaseDatasetLoader):
    """
    This class concerns itself with preparing a dataset from a folder of images (see `DATASET_IMAGE_EXTENSIONS`) in a way that the processing of the data is done can be done in an optimized way.
    """

    def __init__(
        self,
        dataset_config: DatasetConfig,
        minimap_save_scale: float,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        should_cancel: CancelCheck | None = None,
    ) -> None:
        """
        :param progress_callback: Optional `(current, total)` callback invoked
            while building the memmap/minimap cache (only called when that
            cache doesn't already exist -- most loads are a no-op here).
        :param should_cancel: Optional check polled per image while building;
            returning True aborts the build with `DatasetBuildCancelled`.
        """
        super().__init__(
            dataset_config=dataset_config,
            minimap_save_scale=minimap_save_scale,
        )
        self.logger = Logger.setup_logger()
        self.output_path_dataset, self.output_path_minimap = self.cache_paths_for(self.dataset_config.path)

        self.files = []
        self.grid = []

        self.load_files()
        self.create_image_grid()

        self.width_img, self.height_img = self.get_shape_image()
        self.bounds = self.compute_bounds()

        if not self.check_if_memmap_exists(path=self.output_path_dataset) or not os.path.exists(self.output_path_minimap):
            self.save_dataset_as_memmap(output_path_dataset=self.output_path_dataset, output_path_minimap=self.output_path_minimap, progress_callback=progress_callback, should_cancel=should_cancel)

        try:
            self.dataset = self.read_dataset_as_memmap(self.output_path_dataset)
        except Exception as e: # Safety measure to save time
            self.save_dataset_as_memmap(output_path_dataset=self.output_path_dataset, output_path_minimap=self.output_path_minimap, progress_callback=progress_callback, should_cancel=should_cancel)
            self.load_files()
            self.create_image_grid()
            self.dataset = self.read_dataset_as_memmap(self.output_path_dataset)

            self.width_img, self.height_img = self.get_shape_image()
            self.bounds = self.compute_bounds()

        self.minimap = load_image_numpy(self.output_path_minimap)

    def is_ready(self) -> bool:
        """
        Return whether the image dataset is loaded and ready.

        :return: True when the memmap dataset and minimap are available.
        """
        return self.dataset is not None and self.minimap is not None

    @staticmethod
    def cache_paths_for(folder: str) -> tuple[str, str]:
        """`(memmap path, minimap path)` of the cache built for the image folder `folder`."""
        return os.path.join(folder, "dataset.bin"), os.path.join(folder, "minimap.png")

    @classmethod
    def cache_exists(cls, folder: str) -> bool:
        """Whether the image folder `folder` already has its memmap and minimap built."""
        return all(os.path.exists(path) for path in cls.cache_paths_for(folder))

    def check_if_memmap_exists(self, path: str) -> bool:
        """
        Helper function to check if the given file exists.

        :param path: Path to check

        :return: Whether that file exists or not
        """
        return os.path.exists(path)

    def save_dataset_as_memmap(
        self,
        output_path_dataset: str,
        output_path_minimap: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        should_cancel: CancelCheck | None = None,
    ) -> None:
        """
        Creates the .bin file containing the memory map of the entire dataset, can easily get bigger than 100GB.

        :param output_path_dataset: Where the .bin file should be stored on disk
        :param output_path_minimap: Where the .png minimap file should be stored on disk
        :param progress_callback: Optional `(current, total)` callback invoked once per grid tile.
        :param should_cancel: Optional check polled once per grid tile.

        Both files are built under temporary names and only moved into place
        once complete, so an interrupted build never leaves a partial cache
        that later loads would treat as finished.
        """
        partial_dataset = temp_path_for(output_path_dataset)
        try:
            # Create memory-mapped dataset
            fp = np.memmap(partial_dataset, mode='w+', shape=(len(self.grid) * self.height_img, len(self.grid[0]) * self.width_img, 3), dtype=np.uint8)

            # Prepare minimap array
            minimap = np.empty(shape=(int(len(self.grid) * self.height_img * self.minimap_save_scale), int(len(self.grid[0]) * self.width_img * self.minimap_save_scale), 3), dtype=np.uint8)

            count_items = np.prod(np.asarray(self.grid).shape)
            z = 0
            for i, row in enumerate(self.grid):
                for j, file_name in enumerate(row):
                    if should_cancel is not None and should_cancel():
                        raise DatasetBuildCancelled()

                    z += 1
                    current_y = i * self.height_img
                    current_x = j * self.width_img

                    if file_name is None:
                        # Padding cell: the file count didn't divide evenly into a
                        # square grid, so this cell has no source image. Leave it
                        # black instead of dropping a real image to force a square.
                        numpy_array = np.zeros((self.height_img, self.width_img, 3), dtype=np.uint8)
                        self.logger.info(f"Padding empty grid cell with a black tile, {count_items - z} items to go")
                    else:
                        numpy_array = load_image_numpy(file_name)
                        self.logger.info(f"Processing image {file_name}, {count_items - z} items to go")

                    if progress_callback is not None:
                        progress_callback(z, int(count_items))

                    # Fill main dataset
                    fp[current_y:current_y + numpy_array.shape[0], current_x:current_x + numpy_array.shape[1], :] = numpy_array

                    # Create scaled-down image for minimap
                    scaled_img = cv2.resize(numpy_array, (int(numpy_array.shape[1] * self.minimap_save_scale), int(numpy_array.shape[0] * self.minimap_save_scale)))

                    scaled_y = int(current_y * self.minimap_save_scale)
                    scaled_x = int(current_x * self.minimap_save_scale)

                    minimap[scaled_y:scaled_y + scaled_img.shape[0], scaled_x:scaled_x + scaled_img.shape[1], :] = scaled_img

            fp.flush()
            del fp  # Release the mapping before renaming (required on Windows).
            os.replace(partial_dataset, output_path_dataset)
            self.logger.info(f"Stored dataset as memmap at {output_path_dataset}")

            # Save minimap
            write_image_atomically(output_path_minimap, cv2.cvtColor(minimap, cv2.COLOR_BGR2RGB))
            self.logger.info(f"Stored minimap at {output_path_minimap}")

        except DatasetBuildCancelled:
            fp = None
            remove_if_exists(partial_dataset, temp_path_for(output_path_minimap))
            self.logger.info(f"Cancelled building the cache for {self.dataset_config.path}")
            raise

        except Exception as e:
            fp = None
            # The finished files may be stale or mismatched now, so drop them too.
            remove_if_exists(
                partial_dataset,
                output_path_dataset,
                temp_path_for(output_path_minimap),
                output_path_minimap,
            )
            self.logger.exception("Disk is likely out of memory, causing an error while creating the memory map", exc_info=True)
            raise

    def read_dataset_as_memmap(self, output_path) -> np.memmap:
        """
        Reads a numpy memmap using the output_path given, self.grid and the dimensions of an image.

        :param output_path: Location of the .bin file

        :return: numpy memmap, acts as a normal array
        """
        shape = (len(self.grid) * self.height_img, len(self.grid[0]) * self.width_img, 3)
        fp = np.memmap(output_path, mode="r", shape=shape, dtype=np.uint8)
        print(f"Read dataset as memmap from {output_path}")
        return fp

    def get_shape_image(self) -> tuple[int, int]:
        """
        Returns the width and height of one of the images.

        :return: Width and height of one of the images in the dataset_path folder
        """
        self.height_img, self.width_img, _ = load_image_numpy(self.grid[0][0]).shape
        return self.width_img, self.height_img

    def compute_bounds(self) -> tuple[int, int]:
        """
        Calculate the boundaries based on the grid and image dimensions.

        :return: Width and height of the complete (square) grid of images
        """
        width = self.width_img * len(self.grid[0])
        height = self.height_img * len(self.grid)
        return width, height

    def load_files(self) -> None:
        """
        Load image file paths from the dataset directory.

        Images can either be placed directly in the dataset folder or inside
        immediate subdirectories. Supported extensions are listed in
        `DATASET_IMAGE_EXTENSIONS` (case-insensitive). Generated minimap files
        are ignored.

        :raises RuntimeError: If no image files are found.
        :return: None.
        """
        self.files = list_dataset_images(self.dataset_config.path)

        if not self.files:
            raise RuntimeError(f"No image files ({', '.join(DATASET_IMAGE_EXTENSIONS)}) found in dataset path: {self.dataset_config.path}")

    def create_image_grid(self) -> None:
        """
        Create a square grid of image file paths, in row-major order.

        The file count rarely divides evenly into a square, so the grid is
        sized up to the next perfect square (instead of down, which used to
        silently drop however many trailing images didn't fit). Cells beyond
        the real file count are left as `None`, which `save_dataset_as_memmap`
        fills with a black tile instead of a loaded image -- every source
        image ends up in the dataset.

        :return: None.
        """
        grid_size = math.ceil(math.sqrt(len(self.files)))
        padded_files = self.files + [None] * (grid_size * grid_size - len(self.files))
        self.grid = [
            padded_files[row * grid_size:(row + 1) * grid_size]
            for row in range(grid_size)
        ]

    def close(self) -> None:
        """Release references to loaded dataset resources (NumPy memmaps are released by dropping references)."""
        self.dataset = None
        self.minimap = None