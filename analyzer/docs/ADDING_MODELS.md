# Adding Models to the Analyzer

This guide explains how to add a new model to the Analyzer component.

A model in the Analyzer consists of:

* A configuration entry in `analyzer/config/config.yaml`. Its `handler:` field names the handler class.
* A handler class under `analyzer/interfaces/handlers/`. It receives a camera image, runs the model and returns the result.
* Optionally, model code and weights under `analyzer/models/architectures/<model>/`.

`_init_model()` in `analyzer/interfaces/servicer.py` reads the active model's `handler:` field, imports that class and creates it. Nothing else has to be registered. If an existing handler already does what your model needs (for example the ALVQ handlers with new weights), adding a config entry that points at it is the whole job.

The examples below are complete, working handlers that need no trained weights, so you can copy one and replace the image processing with your model. The automated tests (`tests/unit/test_adding_models_guide.py`) run these exact examples, so they stay in sync with the code.

## 1. Choose the Model Type

The Analyzer supports two model types:

| `model_type`       | Handler returns                                   | Shown in the simulator as                        |
|--------------------|---------------------------------------------------|--------------------------------------------------|
| `segmentation`     | An image the same size as the input (a mask)      | The mask, or the camera view with the mask on it |
| `object-detection` | Bounding boxes in input-image pixel coordinates   | Boxes drawn on the camera view                   |

The `model_type` is set in `config/config.yaml` and is also returned with every prediction.

## 2. Create a Handler

Handlers live in:

```text
analyzer/interfaces/handlers/segmentation/
analyzer/interfaces/handlers/detection/
```

Every handler inherits from `BaseHandler` (`analyzer/interfaces/handlers/base.py`) and implements `predict(request) -> PredictResponse`. The base class provides:

* `self.config_loader`: the model's config entry. `self.config_loader.get("name")` returns a field, or the current value of a `dynamic_options` entry.
* `self._decode_request_image(request)`: the camera image as an RGB `uint8` NumPy array (H x W x 3). Images normally arrive through shared memory; this handles that and the JPEG fallback.
* `self._build_segmentation_response(mask)`: packs a mask image for the reply, again through shared memory with a JPEG fallback (it uses the `image_quality` option for that).

Load the model once in `__init__`, not in `predict`: `predict` runs for every frame. A handler that takes a `device` argument in `__init__` gets `"cuda"` passed in; leave it out for a CPU-only handler.

### Segmentation example

This handler marks plants with the excess-green index (2G - R - B): plant pixels keep their colour and the rest becomes black.

```python
# analyzer/interfaces/handlers/segmentation/excess_green.py
import numpy as np

from analyzer.config.loader import ConfigLoader
from analyzer.interfaces.handlers.base import BaseHandler
from analyzer.proto.analyzer_pb2 import PredictRequest, PredictResponse


class ExcessGreenHandler(BaseHandler):
    """Marks green pixels (plants) using the excess-green index 2G - R - B."""

    def __init__(self, config_loader: ConfigLoader):
        super().__init__(config_loader=config_loader)
        # Load the model once here, for example:
        # self.net = torch.load(self.config_loader.get("weights_file"))

    def predict(self, request: PredictRequest) -> PredictResponse:
        image = self._decode_request_image(request)[..., :3]
        rgb = image.astype(np.float32) / 255
        excess_green = 2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]
        plants = excess_green > self.config_loader.get("threshold")

        mask = np.zeros_like(image)
        mask[plants] = image[plants]

        response = PredictResponse(model_name="Excess green", model_type="segmentation")
        response.segmentation.CopyFrom(self._build_segmentation_response(mask))
        return response
```

### Object detection example

This handler puts a box around every green area of at least `min_area` pixels.

```python
# analyzer/interfaces/handlers/detection/green_areas.py
import cv2
import numpy as np

from analyzer.config.loader import ConfigLoader
from analyzer.interfaces.handlers.base import BaseHandler
from analyzer.proto.analyzer_pb2 import ObjectDetectionPrediction, PredictRequest, PredictResponse


class GreenAreaDetector(BaseHandler):
    """Draws a box around every green area of at least `min_area` pixels."""

    def __init__(self, config_loader: ConfigLoader):
        super().__init__(config_loader=config_loader)

    def predict(self, request: PredictRequest) -> PredictResponse:
        image = self._decode_request_image(request)[..., :3]
        rgb = image.astype(np.float32) / 255
        plants = (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) > self.config_loader.get("threshold")

        count, _, stats, _ = cv2.connectedComponentsWithStats(plants.astype(np.uint8), connectivity=8)

        response = PredictResponse(model_name="Green areas", model_type="object-detection")
        response.detection.SetInParent()
        for x, y, width, height, area in stats[1:]:  # Label 0 is the background.
            if area >= self.config_loader.get("min_area"):
                response.detection.predictions.append(ObjectDetectionPrediction(
                    x1=x, y1=y, x2=x + width, y2=y + height, confidence=1.0, class_name="plant",
                ))
        return response
```

Box coordinates are pixels of the image the handler received.

## 3. Add a Configuration Entry

Add an entry under `models:` in `analyzer/config/config.yaml`:

```yaml
models:
  Excess-Green-CPU:
    model_type: segmentation
    handler: analyzer.interfaces.handlers.segmentation.excess_green.ExcessGreenHandler
    dynamic_options:
      invert_segmentation:
        value: 1
        minimum: 0
        maximum: 1
        step: 1
      filter_segmentation:
        value: 0
        minimum: 0
        maximum: 1
        step: 1
      threshold:
        value: 0.1
        minimum: -1
        maximum: 1
        step: 0.01
      image_quality:
        value: 100
        minimum: 1
        maximum: 100
        step: 1
  Green-Areas-CPU:
    model_type: object-detection
    handler: analyzer.interfaces.handlers.detection.green_areas.GreenAreaDetector
    dynamic_options:
      threshold:
        value: 0.1
        minimum: -1
        maximum: 1
        step: 0.01
      min_area:
        value: 500
        minimum: 0
        maximum: 100000
        step: 10
```

The top-level key, such as `Excess-Green-CPU`, is the model name shown in the GUI and used with `server.py --model`. `handler:` is a dotted `module.path.ClassName`.

Other fields:

| Field               | Meaning                                                                                                    |
|---------------------|------------------------------------------------------------------------------------------------------------|
| `weights_file`      | Path to the model weights, relative to the `analyzer/` folder. Read it in the handler with `self.config_loader.get("weights_file")`. |
| `requires_digiagro` | `true` for models that use the `digiagro` CUDA extension. They are only listed when the GPU self-test passes (see below). |
| anything else       | Free to use: every field can be read in the handler with `self.config_loader.get(...)`.                   |

## 4. Runtime Parameters (`dynamic_options`)

Every entry under `dynamic_options` becomes a control in the GUI and can be changed while the simulator runs. Each entry needs exactly these four fields:

```yaml
parameter_name:
  value: 0.5
  minimum: 0
  maximum: 1
  step: 0.01
```

Read the current value with `self.config_loader.get("parameter_name")`. The GUI shows an option as a slider, or as a checkbox when it has `minimum: 0`, `maximum: 1` and `step: 1` (an on/off switch; the value is then 0 or 1).

Two option names change how a segmentation result is shown:

With either option present, the handler's image is treated as a mask (non-black pixels are "marked") and laid over the camera view:

* `invert_segmentation`: at 1 the unmarked area is darkened, so the marked pixels stand out. At 0 the marked pixels are darkened instead.
* `filter_segmentation`: at 1 the darkened area becomes fully black instead of shaded.

Without either option the handler's image is shown as it is. Batch analysis (`image_analysis.py`) follows the same options.

`image_quality` is the JPEG quality used when shared memory isn't available. Give segmentation models this option (or a plain `image_quality:` field).

## 5. Make It Selectable

Restart the simulator (or only the Analyzer) and the model appears in the GUI's model list. To start the Analyzer with it:

```bash
cd analyzer
python server.py --model Excess-Green-CPU
```

To offer it as a ready-made template (dataset + model) in the GUI's Template list, add it to `client/config/config.yaml`:

```yaml
templates:
  Potato-Sample-Excess-Green:
    dataset: Croptimal-Potato-Sample
    model: Excess-Green-CPU
```

A template only shows up when both its dataset and its model are available.

## 6. Test the Model

* Automated: add your model to the tests, or run the existing ones with `pytest`. `tests/unit/test_analyzer_config.py` checks every configured model: handler class present, weights file present, options complete.
* On a folder of images: `image_analysis.py` sends each image to the Analyzer and saves the results, see [IMAGE_ANALYSIS.md](../../IMAGE_ANALYSIS.md):

  ```bash
  python image_analysis.py --input-folder <images> --output-folder <results> --model Excess-Green-CPU
  ```

* In the simulator: pick the model, fly over a dataset and change its options in the model panel.

## CUDA Models

A model whose config sets `requires_digiagro: true` is only listed when the Analyzer's GPU self-test passes at startup: a separate process imports `digiagro` and copies data to the GPU and back, with a 60 s timeout. With missing or broken drivers the extension still imports, but its CUDA calls fail silently or hang, which used to freeze the application. If the model is missing from the list, the Analyzer log says why (`CUDA models are hidden: ...`). Set `requires_digiagro: true` on every model that uses the extension. Set `DRONE_SIMULATOR_DISABLE_CUDA=1` to hide the CUDA models without testing.

The extension is built with `third_party/rug/build.sh` (Linux) or `third_party\rug\build.ps1` (Windows); see `third_party/rug/README.md`.

## Common Problems

### The model does not appear

* Check that the entry is under the top-level `models:` key in `analyzer/config/config.yaml`.
* For a CUDA model, check the Analyzer log for `CUDA models are hidden`.

### Switching to the model fails

Check that `handler:` is an importable `module.path.ClassName`, spelled exactly right. The Analyzer log shows the import error, and the previous model stays active.

### Runtime parameters do not appear

Check that they are under `dynamic_options` and each has `value`, `minimum`, `maximum` and `step`. A plain `threshold: 0.5` can be read by the handler but isn't shown in the GUI.

### Segmentation output looks empty or inverted

Check the `threshold`, whether the model expects RGB (what `_decode_request_image` returns) or BGR, and the `invert_segmentation` / `filter_segmentation` options.

### Detection boxes are shifted or scaled

Return coordinates in pixels of the image the handler received. If the model runs on a resized image, scale the boxes back.

## Review Checklist

Before merging a new model, verify:

* The config entry has `model_type` and `handler`, and `requires_digiagro: true` if it uses CUDA.
* `pytest` passes, including `tests/unit/test_analyzer_config.py`.
* The model works in the simulator and with `image_analysis.py`.
* Tunable values come from `dynamic_options`, not constants in the handler.
* Model weights and their source are documented.
