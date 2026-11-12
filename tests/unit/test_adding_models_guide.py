"""
The handler examples in analyzer/docs/ADDING_MODELS.md must work as written.

The guide's Python blocks start with a comment naming the file they belong
in; the YAML block is the matching config entry. This test writes them to a
temporary package, loads them through the Analyzer's own `ConfigLoader`, and
runs a prediction, so the guide can't drift from the code again.
"""

import importlib
import re
import sys

import numpy as np
import pytest

from tests.conftest import REPO_ROOT, use_component_sys_path

use_component_sys_path("analyzer")

from analyzer.config.loader import ConfigLoader  # noqa: E402
from analyzer.proto.analyzer_pb2 import PredictRequest  # noqa: E402
from elements.image_io import encode_image  # noqa: E402
from elements.shared_frame import resolve_image  # noqa: E402

pytestmark = pytest.mark.unit

GUIDE = (REPO_ROOT / "analyzer" / "docs" / "ADDING_MODELS.md").read_text()
PYTHON_BLOCKS = re.findall(r"```python\n# (analyzer/\S+\.py)\n(.*?)```", GUIDE, re.S)
YAML_BLOCK = next(b for b in re.findall(r"```yaml\n(.*?)```", GUIDE, re.S) if b.startswith("models:"))


@pytest.fixture
def guide_models(tmp_path, monkeypatch):
    """The guide's handlers as an importable `guide_example` package, and its config file."""
    package = tmp_path / "guide_example"
    package.mkdir()
    (package / "__init__.py").write_text("")
    for path, code in PYTHON_BLOCKS:
        (package / path.rsplit("/", 1)[1]).write_text(code)
    monkeypatch.syspath_prepend(str(tmp_path))
    config = YAML_BLOCK.replace("analyzer.interfaces.handlers.segmentation.", "guide_example.")
    config = config.replace("analyzer.interfaces.handlers.detection.", "guide_example.")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config)
    yield str(config_path)
    for name in [m for m in sys.modules if m.startswith("guide_example")]:
        del sys.modules[name]


def load_handler(config_path: str, model_key: str):
    loader = ConfigLoader(config_path)
    loader.load_model_config(model_key)
    module_path, _, class_name = loader.get("handler").rpartition(".")
    return getattr(importlib.import_module(module_path), class_name)(config_loader=loader)


def field_image() -> np.ndarray:
    """Brown soil with one green 40 x 40 plant and one 3 x 3 speck."""
    image = np.full((120, 160, 3), (120, 90, 60), np.uint8)
    image[20:60, 30:70] = (40, 160, 40)
    image[100:103, 140:143] = (40, 160, 40)
    return image


def request_for(image: np.ndarray) -> PredictRequest:
    # The JPEG path (shared memory is what the running simulator uses).
    return PredictRequest(image_data=encode_image(image, image_quality=100))


def test_guide_has_both_examples():
    assert [path for path, _ in PYTHON_BLOCKS] == [
        "analyzer/interfaces/handlers/segmentation/excess_green.py",
        "analyzer/interfaces/handlers/detection/green_areas.py",
    ]


def test_segmentation_example_marks_the_plant(guide_models):
    handler = load_handler(guide_models, "Excess-Green-CPU")
    response = handler.predict(request_for(field_image()))

    assert response.model_type == "segmentation"
    mask = resolve_image(response.segmentation)
    assert mask.shape == (120, 160, 3)
    assert mask[40, 50].sum() > 0  # plant kept
    assert mask[5, 5].sum() == 0  # soil black


def test_segmentation_example_follows_its_threshold(guide_models):
    handler = load_handler(guide_models, "Excess-Green-CPU")
    handler.config_loader.set("threshold", 0.99)
    mask = resolve_image(handler.predict(request_for(field_image())).segmentation)
    assert mask.sum() == 0


def test_detection_example_boxes_the_plant_only(guide_models):
    handler = load_handler(guide_models, "Green-Areas-CPU")
    response = handler.predict(request_for(field_image()))

    assert response.model_type == "object-detection"
    boxes = [(p.x1, p.y1, p.x2, p.y2) for p in response.detection.predictions]
    assert len(boxes) == 1  # the 3 x 3 speck is under min_area
    x1, y1, x2, y2 = boxes[0]
    assert abs(x1 - 30) <= 2 and abs(y1 - 20) <= 2 and abs(x2 - 70) <= 2 and abs(y2 - 60) <= 2


def test_config_example_options_are_complete(guide_models):
    loader = ConfigLoader(guide_models)
    for model in ("Excess-Green-CPU", "Green-Areas-CPU"):
        loader.load_model_config(model)
        options, model_type = loader.get_options()
        assert options and model_type in {"segmentation", "object-detection"}
