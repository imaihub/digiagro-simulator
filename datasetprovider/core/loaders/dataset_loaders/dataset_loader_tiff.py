import gc
import os
import traceback

import cv2
import numpy as np
import psutil
import rasterio
from rasterio import DatasetReader
from rasterio.windows import Window
from tqdm import tqdm

from datasetprovider.core.loaders.base.dataset_loader import (
    BaseDatasetLoader,
    CancelCheck,
    DatasetBuildCancelled,
    ProgressCallback,
    remove_if_exists,
    temp_path_for,
    write_image_atomically,
)
from elements.dataset_config import DatasetConfig
from elements.image_io import load_image_numpy
from elements.utils.logger import Logger

rasterio.Env(GDAL_CACHEMAX=128)

class DatasetLoaderTIFF(BaseDatasetLoader):
    """
    This class concerns itself with preparing the .tiff dataset in a way that the processing of the data is done can be done in an optimized way.
    """

    def __init__(
        self,
        dataset: DatasetConfig,
        minimap_save_scale: float,
        progress_callback: ProgressCallback | None = None,
        should_cancel: CancelCheck | None = None,
    ) -> None:
        """
        Open the TIFF/GeoTIFF dataset and build its minimap if missing.

        :param progress_callback: Optional `(blocks_done, total_blocks)`
            callback, only called while building the minimap.
        :param should_cancel: Optional check polled per block while building;
            returning True aborts the build with `DatasetBuildCancelled`.
        """
        super().__init__(
            dataset_config=dataset,
            minimap_save_scale=minimap_save_scale,
        )
        self.logger = Logger.setup_logger()
        self.output_path_minimap = self.minimap_path_for(self.dataset_config.path)

        self.dataset: DatasetReader = self.read_tiff(self.dataset_config.path)
        self.indexes = self.dataset.indexes

        if not os.path.exists(self.output_path_minimap):
            self.save_dataset_as_memmap(progress_callback=progress_callback, should_cancel=should_cancel)

        if not os.path.exists(self.output_path_minimap):
            raise RuntimeError("Minimap file not found")

        self.bounds = self.dataset.bounds
        self.minimap = load_image_numpy(self.output_path_minimap)

    @staticmethod
    def minimap_path_for(tif_path: str) -> str:
        """
        Where the minimap cache for the GeoTIFF at `tif_path` lives:
        `<name>_minimap.png` next to it, so several GeoTIFFs can share a folder
        (e.g. two flight dates of the same field) without overwriting each
        other's minimap.

        A minimap built by an older version as plain `minimap.png` is still
        used, but only when the GeoTIFF is alone in its folder; otherwise there
        is no telling which GeoTIFF it belongs to.
        """
        folder = os.path.dirname(tif_path)
        stem = os.path.splitext(os.path.basename(tif_path))[0]
        path = os.path.join(folder, f"{stem}_minimap.png")

        legacy = os.path.join(folder, "minimap.png")
        if not os.path.exists(path) and os.path.exists(legacy):
            tifs = [name for name in os.listdir(folder or ".") if name.lower().endswith((".tif", ".tiff"))]
            if len(tifs) == 1:
                return legacy
        return path

    @classmethod
    def cache_exists(cls, tif_path: str) -> bool:
        """Whether the GeoTIFF at `tif_path` already has its minimap built."""
        return os.path.exists(cls.minimap_path_for(tif_path))

    def check_if_memmap_exists(self, path: str) -> bool:
        """
        Helper function to check if the given file exists.

        :param path: Path to check

        :return: Whether that file exists or not
        """
        return os.path.exists(path)


    def save_dataset_as_memmap(
        self,
        progress_callback: ProgressCallback | None = None,
        should_cancel: CancelCheck | None = None,
    ) -> None:
        """
        Creates a smaller representation of the dataset that is used as a minimap.
        Uses tiled processing to minimize memory usage with progress bar.

        The minimap is only written once complete (atomically, see
        `write_image_atomically`), so an interrupted build never leaves a
        partial `minimap.png` that later loads would treat as finished.
        """
        try:
            max_scale = min(8000 / self.dataset.width, 8000 / self.dataset.height)
            actual_scale = min(self.minimap_save_scale, max_scale)

            target_width = int(self.dataset.width * actual_scale)
            target_height = int(self.dataset.height * actual_scale)

            # In colour when the map has RGB bands, like the camera view
            # (`ImageLoaderTIFF`); it used to read band 1 only, so every
            # RGB(A) map got a grey minimap.
            is_color = self.dataset.count >= 3

            # Use a smaller block size for memory efficiency
            block_size = 1024

            # Create the output image
            result = np.zeros((target_height, target_width, 3), dtype=np.uint8)

            # Calculate total number of blocks for progress bar
            total_blocks = ((self.dataset.height + block_size - 1) // block_size) * \
                           ((self.dataset.width + block_size - 1) // block_size)

            # Create progress bar
            pbar = tqdm(total=total_blocks, desc="Creating minimap", unit="block")

            blocks_processed = 0

            for i in range(0, self.dataset.height, block_size):
                for j in range(0, self.dataset.width, block_size):
                    if should_cancel is not None and should_cancel():
                        raise DatasetBuildCancelled()

                    actual_block_height = min(block_size, self.dataset.height - i)
                    actual_block_width = min(block_size, self.dataset.width - j)

                    # Read a small block
                    window = Window(j, i, actual_block_width, actual_block_height)
                    if is_color:
                        # (bands, h, w) -> (h, w, RGB); any alpha band is dropped.
                        block = np.ascontiguousarray(self.dataset.read([1, 2, 3], window=window).transpose(1, 2, 0))
                    else:
                        block = self.dataset.read(1, window=window)

                    # Calculate minimap region for this block
                    min_i_start = int(i * actual_scale)
                    min_i_end = min(int((i + actual_block_height) * actual_scale), target_height)
                    min_j_start = int(j * actual_scale)
                    min_j_end = min(int((j + actual_block_width) * actual_scale), target_width)

                    if min_i_end > min_i_start and min_j_end > min_j_start:
                        # Downsample this small block
                        downsampled = cv2.resize(
                            block,
                            (min_j_end - min_j_start, min_i_end - min_i_start),
                            interpolation=cv2.INTER_AREA
                        )

                        # To 3-channel BGR (written with OpenCV) and assign.
                        conversion = cv2.COLOR_RGB2BGR if is_color else cv2.COLOR_GRAY2BGR
                        result[min_i_start:min_i_end, min_j_start:min_j_end] = cv2.cvtColor(downsampled, conversion)

                    # Update progress bar
                    blocks_processed += 1
                    pbar.update(1)
                    if progress_callback is not None:
                        progress_callback(blocks_processed, total_blocks)

                    # Force garbage collection periodically
                    if blocks_processed % 50 == 0:
                        gc.collect()
                        pbar.set_postfix({
                            'Memory': f"{psutil.Process().memory_info().rss / 1024 / 1024:.1f}MB",
                            'Row': f"{i}/{self.dataset.height}"
                        })

            # Close progress bar
            pbar.close()

            write_image_atomically(self.output_path_minimap, result)
            self.logger.info(f"Stored minimap at {self.output_path_minimap}")

        except DatasetBuildCancelled:
            if 'pbar' in locals():
                pbar.close()
            remove_if_exists(temp_path_for(self.output_path_minimap))
            self.logger.info(f"Cancelled building minimap for {self.dataset_config.path}")
            raise

        except Exception:
            # Ensure progress bar is closed even on error
            if 'pbar' in locals():
                pbar.close()
            remove_if_exists(temp_path_for(self.output_path_minimap))
            self.logger.exception(traceback.format_exc())
            raise RuntimeError("Error while creating the minimap")

    def is_ready(self) -> bool:
        """
        Return whether the TIFF dataset is open and ready.

        :return: True when the raster dataset and minimap are available.
        """
        return self.dataset is not None and self.minimap is not None

    def read_tiff(self, output_path: str) -> DatasetReader:
        """
        Open a TIFF/GeoTIFF dataset with rasterio.

        :param output_path: Path to the TIFF file.
        :return: Rasterio dataset reader.
        """
        dataset = rasterio.open(output_path)
        self.logger.info(f"Read TIFF dataset from {output_path}")
        return dataset
    def compute_bounds(self) -> tuple[int, int]:
        """
        Calculate the boundaries based on the grid and image dimensions.

        :return: Width and height of the complete (square) grid of images
        """
        return self.dataset.width, self.dataset.height

    def close(self) -> None:
        """
        Close the raster dataset and release references.
        """
        if self.dataset is not None:
            self.dataset.close()
            self.dataset = None

        self.minimap = None