"""
Every model in analyzer/config/config.yaml must be loadable.

Checked without loading the models themselves (the CUDA ones need a GPU):
the handler module and class exist, the weights file exists, and every
runtime option has the four fields the GUI needs.
"""

import ast
import importlib.util

import pytest
import yaml

from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.unit

ANALYZER = REPO_ROOT / "analyzer"
MODELS = yaml.safe_load((ANALYZER / "config" / "config.yaml").read_text())["models"]


@pytest.mark.parametrize("name", list(MODELS))
def test_handler_class_exists(name):
    module_path, _, class_name = MODELS[name]["handler"].rpartition(".")
    spec = importlib.util.find_spec(module_path)
    assert spec is not None and spec.origin, f"{module_path} not found"
    tree = ast.parse(open(spec.origin).read())
    assert class_name in {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}


@pytest.mark.parametrize("name", list(MODELS))
def test_weights_file_exists(name):
    weights = MODELS[name].get("weights_file")
    if weights is None:
        pytest.skip("no weights file")
    assert (ANALYZER / weights).is_file()


@pytest.mark.parametrize("name", list(MODELS))
def test_model_type_and_options(name):
    model = MODELS[name]
    assert model["model_type"] in {"segmentation", "object-detection"}
    for option, fields in model.get("dynamic_options", {}).items():
        assert set(fields) == {"value", "minimum", "maximum", "step"}, option
        assert fields["minimum"] <= fields["value"] <= fields["maximum"], option


@pytest.mark.parametrize("name", list(MODELS))
def test_cuda_models_are_marked(name):
    # Unmarked CUDA models would be offered without a working GPU and freeze the app.
    if "cuda" in MODELS[name]["handler"].lower():
        assert MODELS[name].get("requires_digiagro") is True
