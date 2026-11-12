"""
Unit tests for editing datasets in DatasetProvider's `Controller`:
renaming a dataset, regenerating a deleted cache when an entry is saved
again with an unchanged path, cancelling a build (rolled back, no partial
files left behind), and the GeoTIFF minimap build reporting progress.
"""

import threading

import cv2
import numpy as np
import pytest
import rasterio
import yaml

from tests.conftest import use_component_sys_path

use_component_sys_path("datasetprovider")

from datasetprovider.controller import Controller  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A DatasetProvider working directory with an empty config and two small source datasets."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "config.yaml").write_text("datasets: {}\n", encoding="utf-8")

    images = tmp_path / "images"
    images.mkdir()
    for index in range(4):
        cv2.imwrite(str(images / f"img_{index}.png"), np.full((40, 40, 3), index * 60, dtype=np.uint8))

    tif_dir = tmp_path / "tif"
    tif_dir.mkdir()
    tif_path = tif_dir / "field.tif"
    # Wider than one 1024px block, so the minimap is built in several blocks.
    with rasterio.open(
        tif_path, "w", driver="GTiff", width=2500, height=40, count=1, dtype="uint8"
    ) as dataset:
        dataset.write(np.full((1, 40, 2500), 128, dtype=np.uint8))

    return tmp_path, images, tif_path


def _drain(iterator) -> list[dict]:
    return list(iterator)


def _datasets(root) -> dict:
    return yaml.safe_load((root / "config" / "config.yaml").read_text())["datasets"] or {}


class TestRename:
    def test_rename_keeps_entry_and_position(self, workspace):
        root, images, tif_path = workspace
        controller = Controller(minimap_save_scale=0.5)
        _drain(controller.add_dataset("first", str(images), "me", "basic"))
        _drain(controller.add_dataset("second", str(tif_path), "me", "geotiff"))

        _drain(controller.update_dataset("first", str(images), "you", "basic", new_key="renamed"))

        datasets = _datasets(root)
        assert list(datasets) == ["renamed", "second"]
        assert datasets["renamed"]["creator"] == "you"

    def test_rename_to_existing_key_is_rejected(self, workspace):
        _root, images, tif_path = workspace
        controller = Controller(minimap_save_scale=0.5)
        _drain(controller.add_dataset("first", str(images), "me", "basic"))
        _drain(controller.add_dataset("second", str(tif_path), "me", "geotiff"))

        with pytest.raises(ValueError, match="already exists"):
            _drain(controller.update_dataset("first", str(images), "me", "basic", new_key="second"))

    def test_renaming_the_active_dataset_keeps_it_active(self, workspace):
        _root, images, _tif_path = workspace
        controller = Controller(minimap_save_scale=0.5)
        _drain(controller.add_dataset("first", str(images), "me", "basic"))
        controller.load_dataset("first")

        _drain(controller.update_dataset("first", str(images), "me", "basic", new_key="renamed"))

        assert controller.config.dataset.config_name == "renamed"
        assert controller.get_dataset_options() == ["renamed"]


class TestConfigComments:
    """config.yaml ships commented-out entries for downloadable datasets; editing in the GUI must keep them."""

    CONFIG = (
        "# Header comment\n"
        "datasets:\n"
        "  # Download first, then uncomment:\n"
        "  # Lettuce:\n"
        "  #   path: Datasets/lettuce\n"
        "\n"
        "  existing:\n"
        "    path: {images}\n"
        "    type: basic  # inline note\n"
        "blurs: {{}}\n"
    )

    @pytest.fixture
    def commented(self, workspace):
        root, images, tif_path = workspace
        (root / "config" / "config.yaml").write_text(self.CONFIG.format(images=images), encoding="utf-8")
        return root, images, tif_path

    @staticmethod
    def _comments_kept(root) -> bool:
        text = (root / "config" / "config.yaml").read_text()
        return all(part in text for part in ("# Header comment", "# Download first", "#   path: Datasets/lettuce"))

    def test_adding_a_dataset_keeps_comments(self, commented):
        root, _images, tif_path = commented
        _drain(Controller(minimap_save_scale=0.5).add_dataset("field", str(tif_path), "me", "geotiff"))

        assert self._comments_kept(root)
        assert list(_datasets(root)) == ["existing", "field"]

    def test_renaming_and_removing_keep_comments(self, commented):
        root, images, tif_path = commented
        controller = Controller(minimap_save_scale=0.5)
        _drain(controller.add_dataset("field", str(tif_path), "me", "geotiff"))

        _drain(controller.update_dataset("existing", str(images), "me", "basic", new_key="renamed"))
        assert list(_datasets(root)) == ["renamed", "field"]
        controller.remove_dataset("field")

        assert self._comments_kept(root)
        assert list(_datasets(root)) == ["renamed"]


class TestTifMinimapPerFile:
    def test_two_tifs_in_one_folder_get_their_own_minimap(self, workspace):
        _root, _images, tif_path = workspace
        second = tif_path.parent / "second.tif"
        with rasterio.open(second, "w", driver="GTiff", width=100, height=40, count=1, dtype="uint8") as dataset:
            dataset.write(np.full((1, 40, 100), 30, dtype=np.uint8))
        controller = Controller(minimap_save_scale=0.5)

        _drain(controller.add_dataset("first", str(tif_path), "me", "geotiff"))
        _drain(controller.add_dataset("second", str(second), "me", "geotiff"))

        assert (tif_path.parent / "field_minimap.png").exists()
        assert (tif_path.parent / "second_minimap.png").exists()

    def test_rgba_tif_gets_a_colour_minimap(self, workspace):
        # Orthomosaics are usually RGBA; the minimap used to show band 1 only (grey).
        _root, _images, tif_path = workspace
        rgba = tif_path.parent / "rgba.tif"
        bands = np.zeros((4, 40, 100), dtype=np.uint8)
        bands[0], bands[1], bands[2], bands[3] = 200, 120, 30, 255  # Orange, opaque.
        with rasterio.open(rgba, "w", driver="GTiff", width=100, height=40, count=4, dtype="uint8") as dataset:
            dataset.write(bands)

        _drain(Controller(minimap_save_scale=0.5).add_dataset("rgba", str(rgba), "me", "geotiff"))

        minimap = cv2.imread(str(tif_path.parent / "rgba_minimap.png"))  # BGR
        assert tuple(int(value) for value in minimap[10, 25]) == (30, 120, 200)

    def test_old_shared_minimap_name_is_used_for_a_lone_tif(self, workspace):
        _root, _images, tif_path = workspace
        cv2.imwrite(str(tif_path.parent / "minimap.png"), np.zeros((4, 250, 3), np.uint8))
        controller = Controller(minimap_save_scale=0.5)

        updates = _drain(controller.add_dataset("field", str(tif_path), "me", "geotiff"))

        assert not any(update["stage"] == "building minimap" for update in updates)
        assert not (tif_path.parent / "field_minimap.png").exists()


class TestRebuildMissingCache:
    def test_saving_again_regenerates_a_deleted_tif_minimap(self, workspace):
        _root, _images, tif_path = workspace
        controller = Controller(minimap_save_scale=0.5)
        _drain(controller.add_dataset("field", str(tif_path), "me", "geotiff"))
        minimap = tif_path.parent / "field_minimap.png"
        assert minimap.exists()

        minimap.unlink()
        _drain(controller.update_dataset("field", str(tif_path), "me", "geotiff"))

        assert minimap.exists()

    def test_saving_again_regenerates_a_deleted_folder_cache(self, workspace):
        _root, images, _tif_path = workspace
        controller = Controller(minimap_save_scale=0.5)
        _drain(controller.add_dataset("folder", str(images), "me", "basic"))

        (images / "minimap.png").unlink()
        _drain(controller.update_dataset("folder", str(images), "me", "basic"))

        assert (images / "minimap.png").exists()
        assert (images / "dataset.bin").exists()

    def test_metadata_only_edit_with_cache_present_does_not_rebuild(self, workspace):
        _root, _images, tif_path = workspace
        controller = Controller(minimap_save_scale=0.5)
        _drain(controller.add_dataset("field", str(tif_path), "me", "geotiff"))

        updates = _drain(controller.update_dataset("field", str(tif_path), "someone", "geotiff"))

        assert [update["stage"] for update in updates] == ["done"]


class TestProgressAndCancel:
    def test_tif_minimap_build_reports_block_progress(self, workspace):
        _root, _images, tif_path = workspace
        controller = Controller(minimap_save_scale=0.5)

        updates = _drain(controller.add_dataset("field", str(tif_path), "me", "geotiff"))

        building = [update for update in updates if update["stage"] == "building minimap"]
        assert [update["current"] for update in building] == [1, 2, 3]
        assert all(update["total"] == 3 for update in building)

    @pytest.mark.parametrize("kind", ["geotiff", "basic"])
    def test_cancelled_add_is_rolled_back_without_partial_files(self, workspace, kind):
        root, images, tif_path = workspace
        path = tif_path if kind == "geotiff" else images
        controller = Controller(minimap_save_scale=0.5)
        cancel_event = threading.Event()
        cancel_event.set()

        with pytest.raises(RuntimeError, match="Cancelled"):
            _drain(controller.add_dataset("new", str(path), "me", kind, cancel_event=cancel_event))

        assert "new" not in _datasets(root)
        cache_dir = path.parent if kind == "geotiff" else path
        leftovers = {p.name for p in cache_dir.iterdir()} - {"field.tif"} - {f"img_{i}.png" for i in range(4)}
        assert leftovers == set()

    def test_cancelled_rename_restores_the_old_entry(self, workspace):
        root, _images, tif_path = workspace
        controller = Controller(minimap_save_scale=0.5)
        _drain(controller.add_dataset("field", str(tif_path), "me", "geotiff"))
        (tif_path.parent / "field_minimap.png").unlink()
        cancel_event = threading.Event()
        cancel_event.set()

        with pytest.raises(RuntimeError, match="Cancelled"):
            _drain(controller.update_dataset(
                "field", str(tif_path), "me", "geotiff", new_key="renamed", cancel_event=cancel_event,
            ))

        assert list(_datasets(root)) == ["field"]
