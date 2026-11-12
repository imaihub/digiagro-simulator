"""
Unit tests for the pure helper functions in `image_analysis.py`.

Includes regression coverage for two bugs fixed in this session:

1. `response_to_output_image` returned a 2-tuple for segmentation results but
   a bare single value (or `None`) for detection and empty-response results,
   while `analyze_image` always unpacked the result as a 2-tuple -- so every
   detection-model image silently failed with a `ValueError` on the mismatched
   unpack. Fixed by making every path return `(cvat_mask, output_image)`.
2. Detection box coordinates from the Analyzer are in the coordinate space of
   whatever image was actually sent to it (which may have been resized), and
   need to be scaled back to the original image's coordinate space before
   drawing -- added via `scale_x`/`scale_y` on `draw_detection_result`.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "analyzer") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "analyzer"))

import image_analysis
from analyzer.proto.analyzer_pb2 import PredictResponse
from elements.image_io import encode_image

pytestmark = pytest.mark.unit


class TestNormalizeExtensions:
    def test_adds_missing_leading_dot(self):
        assert image_analysis.normalize_extensions(["jpg"]) == {".jpg"}

    def test_lowercases_and_strips(self):
        assert image_analysis.normalize_extensions([" .JPG ", "PNG"]) == {".jpg", ".png"}

    def test_ignores_empty_entries(self):
        assert image_analysis.normalize_extensions(["jpg", "", "  "]) == {".jpg"}

    def test_already_normalized_extensions_pass_through(self):
        assert image_analysis.normalize_extensions([".jpg", ".png"]) == {".jpg", ".png"}


class TestParseParamAssignment:
    def test_simple_key_value(self):
        assert image_analysis.parse_param_assignment("threshold=0.5") == ("threshold", "0.5")

    def test_strips_whitespace_around_key_and_value(self):
        assert image_analysis.parse_param_assignment(" threshold = 0.5 ") == ("threshold", "0.5")

    def test_value_may_itself_contain_an_equals_sign(self):
        assert image_analysis.parse_param_assignment("filter=a=b") == ("filter", "a=b")

    def test_missing_equals_sign_raises(self):
        with pytest.raises(ValueError, match="key=value"):
            image_analysis.parse_param_assignment("threshold")

    def test_empty_key_raises(self):
        with pytest.raises(ValueError, match="empty"):
            image_analysis.parse_param_assignment("=0.5")


class TestCollectImagePaths:
    def test_finds_only_supported_extensions_recursively(self, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "a" / "img1.jpg").write_bytes(b"x")
        (tmp_path / "img2.png").write_bytes(b"x")
        (tmp_path / "notes.txt").write_bytes(b"x")

        found = image_analysis.collect_image_paths(tmp_path, {".jpg", ".png"})

        assert {p.name for p in found} == {"img1.jpg", "img2.png"}

    def test_returns_empty_list_for_empty_folder(self, tmp_path):
        assert image_analysis.collect_image_paths(tmp_path, {".jpg"}) == []


class TestBuildOutputPath:
    def test_mirrors_relative_structure_under_output_folder(self):
        input_folder = Path("/data/input_images")
        output_folder = Path("/data/results")
        input_path = Path("/data/input_images/plot_1/day_1/image.png")

        result = image_analysis.build_output_path(input_folder, output_folder, input_path)

        assert result == Path("/data/results/plot_1/day_1/image.png")

    def test_flat_file_directly_in_input_folder(self):
        input_folder = Path("/data/input_images")
        output_folder = Path("/data/results")
        input_path = Path("/data/input_images/image.png")

        result = image_analysis.build_output_path(input_folder, output_folder, input_path)

        assert result == Path("/data/results/image.png")


class TestDrawDetectionResultScaling:
    def test_box_coordinates_are_scaled_to_original_image_space(self):
        # A 640x640 model-space box should land at exactly (200,150)-(400,300)
        # in a 1280x960 original image with scale_x=2.0, scale_y=1.5.
        response = PredictResponse()
        prediction = response.detection.predictions.add()
        prediction.x1, prediction.y1, prediction.x2, prediction.y2 = 100, 100, 200, 200
        prediction.class_name = "leaf"
        prediction.confidence = 0.9

        original_image = np.zeros((960, 1280, 3), dtype=np.uint8)

        output = image_analysis.draw_detection_result(
            original_image=original_image,
            response=response,
            draw_confidence=False,
            scale_x=1280 / 640,
            scale_y=960 / 640,
        )

        def is_green(y, x):
            return tuple(output[y, x]) == (0, 255, 0)

        assert is_green(150, 300)  # top edge midpoint
        assert is_green(300, 300)  # bottom edge midpoint
        assert is_green(225, 200)  # left edge midpoint
        assert is_green(225, 400)  # right edge midpoint

    def test_default_scale_is_identity(self):
        response = PredictResponse()
        prediction = response.detection.predictions.add()
        prediction.x1, prediction.y1, prediction.x2, prediction.y2 = 10, 10, 20, 20
        prediction.class_name = "leaf"

        original_image = np.zeros((50, 50, 3), dtype=np.uint8)

        output = image_analysis.draw_detection_result(
            original_image=original_image,
            response=response,
        )

        assert tuple(output[10, 20]) == (0, 255, 0)


class TestResponseToOutputImageReturnsConsistentTuples:
    """
    Every branch of `response_to_output_image` must return a `(cvat_mask,
    output_image)` 2-tuple, matching what `analyze_image` always unpacks --
    this is the exact contract mismatch that silently broke every detection
    model image (see module docstring).
    """

    def test_detection_response_returns_a_two_tuple(self):
        response = PredictResponse()
        prediction = response.detection.predictions.add()
        prediction.x1, prediction.y1, prediction.x2, prediction.y2 = 1, 1, 2, 2
        prediction.class_name = "leaf"

        original_image = np.zeros((10, 10, 3), dtype=np.uint8)

        result = image_analysis.response_to_output_image(
            original_image=original_image,
            response=response,
            save_original_on_empty=False,
            draw_confidence=False,
            filter_segmentation=False,
            invert_segmentation=False,
            model_width=10,
            model_height=10,
        )

        assert isinstance(result, tuple) and len(result) == 2
        cvat_mask, output_image = result
        assert cvat_mask is None
        assert output_image is not None
        assert output_image.shape == original_image.shape

    def test_empty_response_without_save_original_returns_none_none(self):
        response = PredictResponse()
        original_image = np.zeros((10, 10, 3), dtype=np.uint8)

        result = image_analysis.response_to_output_image(
            original_image=original_image,
            response=response,
            save_original_on_empty=False,
            draw_confidence=False,
            filter_segmentation=False,
            invert_segmentation=False,
            model_width=10,
            model_height=10,
        )

        assert result == (None, None)

    def test_empty_response_with_save_original_returns_the_original_image(self):
        response = PredictResponse()
        original_image = np.zeros((10, 10, 3), dtype=np.uint8)

        cvat_mask, output_image = image_analysis.response_to_output_image(
            original_image=original_image,
            response=response,
            save_original_on_empty=True,
            draw_confidence=False,
            filter_segmentation=False,
            invert_segmentation=False,
            model_width=10,
            model_height=10,
        )

        assert cvat_mask is None
        assert output_image is original_image

    def test_segmentation_response_returns_mask_and_output_at_original_size(self):
        original_height, original_width = 20, 30
        model_height, model_width = 8, 8  # Deliberately different, as if resized before inference.

        mask_image = np.zeros((model_height, model_width, 3), dtype=np.uint8)
        mask_image[2:6, 2:6] = 255  # A block of "foreground" pixels.

        response = PredictResponse()
        response.segmentation.image_data = encode_image(image=mask_image, image_quality=100)

        original_image = np.zeros((original_height, original_width, 3), dtype=np.uint8)

        cvat_mask, output_image = image_analysis.response_to_output_image(
            original_image=original_image,
            response=response,
            save_original_on_empty=False,
            draw_confidence=False,
            filter_segmentation=False,
            invert_segmentation=False,
            model_width=model_width,
            model_height=model_height,
        )

        assert cvat_mask is not None
        assert cvat_mask.shape == (original_height, original_width, 3)
        assert output_image is not None
        assert output_image.shape == (original_height, original_width, 3)


class TestMaskFlagsFollowTheModel:
    """
    Batch analysis must draw a mask model's output the way the live view
    does: with the model's own `invert_segmentation`/`filter_segmentation`
    values (mask models default to invert = 1), not only the script's flags.
    """

    class FakeStub:
        def __init__(self, values: dict[str, str]):
            self.values = values

        def GetParameter(self, request):
            from analyzer.proto.analyzer_pb2 import GetParameterResponse
            return GetParameterResponse(value=self.values[request.key])

    NAMES = ["filter_segmentation", "invert_segmentation", "threshold"]

    def test_model_defaults_are_used_without_flags(self):
        stub = self.FakeStub({"filter_segmentation": "0.0", "invert_segmentation": "1.0"})

        assert image_analysis.model_mask_flags(stub, self.NAMES, False, False) == (False, True)

    def test_flags_still_switch_an_option_on(self):
        stub = self.FakeStub({"filter_segmentation": "0.0", "invert_segmentation": "0.0"})

        assert image_analysis.model_mask_flags(stub, self.NAMES, True, True) == (True, True)

    def test_models_without_mask_parameters_are_not_asked(self):
        stub = self.FakeStub({})

        assert image_analysis.model_mask_flags(stub, ["threshold"], False, False) == (False, False)


class TestAvifAndJxlImages:
    """`image_analysis.py` reads AVIF/JPEG XL inputs and saves results in the same format."""

    @pytest.mark.parametrize("extension", [".avif", ".jxl", ".png"])
    def test_result_is_saved_in_the_input_format(self, tmp_path, extension):
        import imagecodecs
        from elements.image_io import load_image_numpy

        image = np.zeros((32, 40, 3), dtype=np.uint8)
        image[..., 0] = 200
        path = tmp_path / "out" / f"result{extension}"
        image_analysis.save_image(path, image)

        saved = load_image_numpy(str(path))
        assert saved.shape == image.shape
        assert np.abs(saved.astype(int) - image.astype(int)).max() <= 8
        assert imagecodecs.imread(str(path)).shape[:2] == (32, 40)

    def test_avif_is_collected_by_default(self, tmp_path):
        (tmp_path / "a.avif").write_bytes(b"")
        extensions = image_analysis.normalize_extensions([".jpg", ".png", ".avif"])
        assert image_analysis.collect_image_paths(tmp_path, extensions) == [tmp_path / "a.avif"]
