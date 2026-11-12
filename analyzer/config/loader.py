import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Any

import yaml

from analyzer.proto.analyzer_pb2 import ParameterOption
from elements.utils.logger import Logger
from elements.utils.misc import smart_round

_digiagro_available: Optional[bool] = None

# Seconds the GPU self-test may take. A broken driver can hang the first CUDA
# call instead of failing, which is why the test runs in a separate process.
CUDA_PROBE_TIMEOUT_S = 60

# Run in a child process: import `digiagro`, copy known bytes to the GPU and
# back, and check they survived. Without a working GPU `digiagro` does not
# raise: it logs the CUDA error and carries on, so models would return garbage
# (or hang) instead of failing. Only a successful round trip proves the GPU
# really works.
_CUDA_PROBE = """
import logging, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import analyzer.models.architectures.alvq.digiagro as digiagro
log = logging.getLogger("cuda-probe")
source = np.arange(256, dtype=np.uint8)
result = np.zeros_like(source)
device = digiagro.device_vector(log, source.nbytes)
digiagro.memcpy(log, device, source, source.nbytes)
digiagro.memcpy(log, result, device, source.nbytes)
sys.exit(0 if np.array_equal(source, result) else 3)
"""


def _probe_cuda(timeout_s: float = CUDA_PROBE_TIMEOUT_S) -> tuple[bool, str]:
    """
    Run the GPU self-test (`_CUDA_PROBE`) in a separate process.

    :param timeout_s: Seconds before a hanging test counts as a failure.
    :return: `(works, reason)`; `reason` explains a failure.
    """
    repo_root = str(Path(__file__).resolve().parents[2])
    try:
        result = subprocess.run(
            [sys.executable, "-c", _CUDA_PROBE, repo_root],
            capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, f"the GPU did not respond within {timeout_s:.0f} s (driver problem?)"
    except OSError as e:
        return False, f"the GPU self-test could not be started: {e}"

    if result.returncode == 0:
        return True, ""
    if result.returncode == 3:
        return False, "no working CUDA GPU (data copied to the GPU did not come back)"
    last_line = (result.stderr.strip().splitlines() or ["no output"])[-1]
    return False, f"the digiagro CUDA extension failed to load: {last_line}"


def is_digiagro_available() -> bool:
    """
    Whether the `digiagro` CUDA extension can be imported *and* the GPU it
    needs actually works.

    `digiagro` is compiled from `third_party/rug` by the setup scripts into
    `analyzer/models/architectures/alvq` (`digiagro.so` on Linux,
    `digiagro.pyd` on Windows), which needs the CUDA Toolkit. Models whose
    config sets `requires_digiagro: true` are hidden from
    `ConfigLoader.get_available_models()` and skipped as startup/fallback
    defaults when this is False.

    Importing is not enough: with missing or broken GPU drivers the import
    still succeeds, but every CUDA call silently fails or hangs, which froze
    the application as soon as such a model was selected. So this also runs
    a short GPU self-test in a separate process, with a timeout (see
    `_probe_cuda`). Set `DRONE_SIMULATOR_DISABLE_CUDA=1` to hide the CUDA
    models without testing.

    The result is cached after the first call, since this can't change while
    the process is running.

    :return: True if `digiagro` imported and the GPU self-test passed.
    """
    global _digiagro_available

    if _digiagro_available is None:
        logger = Logger.setup_logger()
        if os.environ.get("DRONE_SIMULATOR_DISABLE_CUDA", "").strip() not in ("", "0"):
            works, reason = False, "DRONE_SIMULATOR_DISABLE_CUDA is set"
        else:
            works, reason = _probe_cuda()
        if not works:
            logger.warning(f"CUDA models are hidden: {reason}. The CPU models still work.")
        _digiagro_available = works

    return _digiagro_available


class ConfigLoader:
    """
    Load and manage analyzer model configuration from a YAML file.

    The loader reads the analyzer configuration file, selects an active model
    configuration, and exposes helper methods for retrieving static settings,
    updating dynamic runtime options, and exporting those options as gRPC
    `ParameterOption` messages.

    The expected YAML structure contains a top-level `models` mapping, where
    each key identifies a model configuration. Each model configuration may
    contain regular configuration values as well as a `dynamic_options` section
    for runtime-adjustable parameters.

    Example expected structure:

        models:
          model_name:
            model_type: detection
            model_path: path/to/model.pt
            dynamic_options:
              threshold:
                minimum: 0
                maximum: 1
                step: 0.01
                value: 0.5

    This class is typically used internally by analyzer handlers when loading
    object detection or segmentation models.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize the configuration loader.

        The YAML file is read immediately. The first model configuration in the
        file is selected as the active model by default. An empty/missing
        `models:` section leaves `model_key=""` instead of raising.

        :param config_path: Path to the analyzer YAML configuration file.
        """
        self.model_key = ""
        self.model_config: dict[str, Any] = {}
        self.logger = Logger.setup_logger()
        with open(config_path, "r") as file:
            self.models_config = (yaml.safe_load(file) or {}).get("models") or {}

        if self.models_config:
            self.load_model_config(model_key=self._default_model_key())

    def load_model_config(self, model_key: str):
        """
        Select and load a model configuration by key.

        If the requested key does not exist, or requires something this
        platform can't provide (see `is_model_available`), the loader falls
        back to a model that is actually usable here.

        :param model_key: Name of the model configuration to activate.
        :return: The active model configuration dictionary.
        """
        try:
            if model_key not in self.models_config:
                raise KeyError(model_key)
            if not self.is_model_available(model_key):
                raise ValueError(
                    f"Model '{model_key}' is not available on this platform."
                )
            self.model_config = self.models_config[model_key]
            self.model_key = model_key
        except Exception:  # Fallback to a usable model if the given key doesn't work here
            self.model_key = self._default_model_key()
            self.model_config = self.models_config[self.model_key]
        return self.model_config

    def is_model_available(self, model_key: str) -> bool:
        """
        Whether a model configuration can actually run on this platform.

        A model is unavailable when its config sets `requires_digiagro: true`
        and the `digiagro` CUDA extension can't be imported here.

        :param model_key: Model configuration key to check.
        :return: True if the model is configured and can be loaded here.
        """
        if model_key not in self.models_config:
            return False
        config = self.models_config[model_key]
        if config.get("requires_digiagro") and not is_digiagro_available():
            return False
        return True

    def _default_model_key(self) -> str:
        """
        Pick a default model key, preferring the first available one in
        `config.yaml` order, and only falling back to a model that isn't
        actually usable here if nothing else is defined.

        :return: A model configuration key, or "" if none are configured.
        """
        for key in self.models_config:
            if self.is_model_available(key):
                return key

        if not self.models_config:
            return ""

        return list(self.models_config.keys())[0]

    def get(self, key: str, default: Optional[Any] = None) -> Any:
        """
        Retrieve a configuration value from the active model configuration.

        The lookup first checks the top level of the active model configuration.
        If the key is not found there, it checks `dynamic_options` and returns
        the nested `value` field when present.

        :param key: Configuration key to retrieve.
        :param default: Value returned when the key is not found.
        :return: The configured value, the dynamic option value, or `default`.
        """
        value = self.model_config.get(key, default)

        if value == default:
            # Try again but then in dynamic_options
            value = self.model_config.get("dynamic_options", None)
            if value:
                value = value.get(key, None)
                if value:
                    value = value["value"]
                    return value
        else:
            return value

        return default

    def set(self, key: str, value: float = None) -> Any:
        """
        Update a runtime-adjustable dynamic option.

        Only keys present in the active model configuration's `dynamic_options`
        section can be updated. Values are converted to float and rounded using
        `smart_round` before being stored.

        :param key: Name of the dynamic option to update.
        :param value: New numeric value for the dynamic option.
        :return: None.
        """
        value = smart_round(float(value))
        exists = self.model_config.get("dynamic_options", None)
        if exists and key in list(exists.keys()):
            self.model_config["dynamic_options"][key]["value"] = value
        else:
            self.logger.exception(f"{key} not found in the configuration file.")

    def get_available_models(self) -> list[str]:
        """
        Return the available model configuration keys.

        The returned list is deduplicated while preserving the YAML order,
        and excludes models that aren't available on this platform (see
        `is_model_available`). If an active model is set, it is intended to
        be placed first in the list.

        :return: List of available model configuration names.
        """
        configurations = self.models_config.keys()

        # Deduplicate in case of overlaps across sections
        configurations = list(dict.fromkeys(configurations))
        configurations = [key for key in configurations if self.is_model_available(key)]

        if self.model_key in configurations:
            configurations.remove(self.model_key)
            configurations.insert(0, self.model_key)

        return configurations

    def get_options(self) -> tuple[list[ParameterOption], str]:
        """
        Convert dynamic model options to gRPC parameter option messages.

        Each entry in `dynamic_options` is converted into a `ParameterOption`
        containing its name, minimum value, maximum value, step size, and current
        value. The active model type is returned alongside the option list.

        :return: Tuple containing the list of parameter options and the model type.
        """
        options = []
        dyn_opts = self.model_config.get("dynamic_options", {})
        for option, params in dyn_opts.items():
            if not isinstance(params, dict):
                continue  # skip any bad keys
            configuration_option = ParameterOption(
                parameter=option,
                minimum=float(params["minimum"]),
                maximum=float(params["maximum"]),
                step=float(params["step"]),
                value=float(params["value"]),
            )
            options.append(configuration_option)
        return options, self.model_config["model_type"]