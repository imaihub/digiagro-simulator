"""
The "Adding a new blur effect" example in datasetprovider/README.md must
work as written: the class is loaded through the DatasetProvider's own blur
registry from the README's config entry, and changes the image.
"""

import re
import sys

import numpy as np
import pytest
import yaml

from tests.conftest import REPO_ROOT, use_component_sys_path

use_component_sys_path("datasetprovider")

from datasetprovider.controller import Controller  # noqa: E402

pytestmark = pytest.mark.unit

README = (REPO_ROOT / "datasetprovider" / "README.md").read_text()
CODE = re.search(r"```python\n   # datasetprovider/blurs/(\w+)\.py\n(.*?)   ```", README, re.S)
CONFIG = re.search(r"```yaml\n(   blurs:\n.*?)   ```", README, re.S)


def dedent(block: str) -> str:
    return "\n".join(line[3:] for line in block.splitlines()) + "\n"


@pytest.fixture
def controller_with_guide_blur(tmp_path, monkeypatch):
    package = tmp_path / "guide_blurs"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / f"{CODE.group(1)}.py").write_text(dedent(CODE.group(2)))
    monkeypatch.syspath_prepend(str(tmp_path))

    blurs = yaml.safe_load(dedent(CONFIG.group(1)))["blurs"]
    for entry in blurs.values():
        entry["handler"] = entry["handler"].replace("datasetprovider.blurs.", "guide_blurs.")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "config.yaml").write_text(yaml.safe_dump({"datasets": {}, "blurs": blurs}))
    monkeypatch.chdir(tmp_path)
    yield Controller(minimap_save_scale=0.1)
    for name in [m for m in sys.modules if m.startswith("guide_blurs")]:
        del sys.modules[name]


def test_readme_has_the_example():
    assert CODE and CONFIG


def test_example_blur_is_offered_with_its_range(controller_with_guide_blur):
    options = {o["parameter"]: o for o in controller_with_guide_blur.get_blur_options()}
    assert options["overexposure"] == {
        "parameter": "overexposure", "minimum": 0.0, "maximum": 200.0, "step": 5.0, "value": 0.0,
    }


def test_example_blur_changes_the_image(controller_with_guide_blur):
    controller = controller_with_guide_blur
    blur = controller.blurs["overexposure"]
    image = np.full((10, 10, 3), 100, np.uint8)
    assert blur.apply(image) is image  # amount 0: off

    controller.set_blur_parameter("overexposure", 50)
    brighter = blur.apply(image, velocity_x=1.0, velocity_y=0.0, velocity_z=0.0)
    assert brighter.shape == image.shape and brighter.dtype == np.uint8
    assert int(brighter[0, 0, 0]) == 150
    assert controller._crop_padding() == 0
