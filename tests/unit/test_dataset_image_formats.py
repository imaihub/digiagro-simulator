"""
Image-folder datasets can be made from JPEG, PNG, JPEG XL and AVIF files.

The Dataset Provider (`DatasetLoaderImage`) and the Client's Datasets screen
(image count, size estimate and photo browser) both list a folder's images
with `elements.image_io.list_dataset_images`, so they always agree on which
files belong to a dataset. Qt can't read AVIF or JPEG XL itself, so the
Client's thumbnails fall back to the same decoder as the Dataset Provider.
"""

import os

import imagecodecs
import numpy as np
import pytest

from tests.conftest import use_component_sys_path

use_component_sys_path("datasetprovider")

from datasetprovider.core.loaders.dataset_loaders.dataset_loader_image import DatasetLoaderImage  # noqa: E402
from elements.dataset_config import DatasetConfig  # noqa: E402
from elements.image_io import list_dataset_images, load_image_numpy  # noqa: E402

pytestmark = pytest.mark.unit

TILE_HEIGHT, TILE_WIDTH = 48, 64


def tile(value: int) -> np.ndarray:
    """A flat RGB tile; each channel differs so a channel swap would show."""
    image = np.empty((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    image[...] = (value, value // 2, 255 - value)
    return image


def write(path, image: np.ndarray, **kwargs) -> str:
    imagecodecs.imwrite(str(path), image, **kwargs)
    return str(path)


def assert_close(actual: np.ndarray, expected: np.ndarray, tolerance: int = 4) -> None:
    """AVIF and JPEG XL are lossy even at top quality, so allow a few levels off."""
    assert actual.shape == expected.shape
    assert actual.dtype == np.uint8
    assert np.abs(actual.astype(int) - expected.astype(int)).max() <= tolerance


@pytest.mark.parametrize("extension", [".avif", ".AVIF", ".jxl", ".jpeg", ".JPG", ".png", ".PNG"])
def test_every_supported_extension_is_listed(tmp_path, extension):
    path = write(tmp_path / f"image{extension}", tile(100))
    assert list_dataset_images(str(tmp_path)) == [path]


def test_other_files_and_minimaps_are_ignored(tmp_path):
    image = write(tmp_path / "a.avif", tile(100))
    write(tmp_path / "minimap.png", tile(0))
    (tmp_path / "notes.txt").write_text("not an image")
    (tmp_path / "dataset.bin").write_bytes(b"\0")
    assert list_dataset_images(str(tmp_path)) == [image]


def test_images_in_subfolders_are_used_first(tmp_path):
    write(tmp_path / "flat.png", tile(0))
    (tmp_path / "flight_2").mkdir()
    (tmp_path / "flight_1").mkdir()
    second = write(tmp_path / "flight_2" / "a.avif", tile(10))
    first = write(tmp_path / "flight_1" / "b.avif", tile(20))
    assert list_dataset_images(str(tmp_path)) == sorted([first, second])


def test_missing_folder_lists_nothing(tmp_path):
    assert list_dataset_images(str(tmp_path / "missing")) == []


def test_avif_decodes_to_rgb(tmp_path):
    expected = tile(200)
    assert_close(load_image_numpy(write(tmp_path / "a.avif", expected, level=100)), expected)


def test_avif_with_transparency_drops_the_alpha_channel(tmp_path):
    rgba = np.dstack([tile(120), np.full((TILE_HEIGHT, TILE_WIDTH), 128, np.uint8)])
    assert_close(load_image_numpy(write(tmp_path / "a.avif", rgba, level=100)), tile(120))


def test_10_bit_avif_is_scaled_to_8_bits(tmp_path):
    ten_bit = np.full((TILE_HEIGHT, TILE_WIDTH, 3), 1000, dtype=np.uint16)
    image = load_image_numpy(write(tmp_path / "a.avif", ten_bit, level=100, bitspersample=10))
    assert_close(image, np.full((TILE_HEIGHT, TILE_WIDTH, 3), round(1000 * 255 / 1023), np.uint8))


def test_16_bit_and_greyscale_png_become_8_bit_rgb(tmp_path):
    sixteen_bit = np.full((TILE_HEIGHT, TILE_WIDTH, 3), 40000, dtype=np.uint16)
    assert_close(load_image_numpy(write(tmp_path / "a.png", sixteen_bit)), np.full((TILE_HEIGHT, TILE_WIDTH, 3), 40000 >> 8, np.uint8), 0)

    grey = np.full((TILE_HEIGHT, TILE_WIDTH), 77, dtype=np.uint8)
    assert_close(load_image_numpy(write(tmp_path / "b.png", grey)), np.full((TILE_HEIGHT, TILE_WIDTH, 3), 77, np.uint8), 0)


def test_dataset_from_an_avif_folder(tmp_path):
    """A folder of .avif tiles becomes a dataset: tiles in a grid, a minimap, correct pixels."""
    folder = tmp_path / "avif_dataset"
    folder.mkdir()
    tiles = [tile(value) for value in (30, 90, 150, 210)]
    for index, image in enumerate(tiles):
        write(folder / f"tile_{index}.avif", image, level=100)

    config = DatasetConfig(config_name="Avif", creator="test", name="Avif", path=str(folder), data_type="basic", camera_parameters=None)
    loader = DatasetLoaderImage(dataset_config=config, minimap_save_scale=0.5)
    try:
        assert loader.is_ready()
        assert loader.bounds == (2 * TILE_WIDTH, 2 * TILE_HEIGHT)
        dataset = np.asarray(loader.dataset)
        for index, expected in enumerate(tiles):
            row, column = divmod(index, 2)
            actual = dataset[row * TILE_HEIGHT:(row + 1) * TILE_HEIGHT, column * TILE_WIDTH:(column + 1) * TILE_WIDTH]
            assert_close(actual, expected)
        assert loader.minimap.shape == (TILE_HEIGHT, TILE_WIDTH, 3)
        assert os.path.exists(folder / "minimap.png")
    finally:
        loader.close()

    # The generated minimap.png isn't taken for a tile on the next load.
    assert len(list_dataset_images(str(folder))) == len(tiles)


def test_client_thumbnails_show_avif(tmp_path):
    """Qt can't read AVIF; `load_pixmap` falls back to the dataset decoder."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    use_component_sys_path("client")
    from client.gui.image_loading import load_pixmap

    app = QApplication.instance() or QApplication([])  # noqa: F841 -- QPixmap needs an application.
    path = write(tmp_path / "a.avif", tile(200), level=100)

    pixmap = load_pixmap(path)
    assert (pixmap.width(), pixmap.height()) == (TILE_WIDTH, TILE_HEIGHT)
    colour = pixmap.toImage().pixelColor(5, 5)
    assert_close(np.array([colour.red(), colour.green(), colour.blue()], np.uint8), tile(200)[5, 5])

    assert load_pixmap(str(tmp_path / "missing.avif")).isNull()
