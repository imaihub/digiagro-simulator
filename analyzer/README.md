# Analyzer Component

The Analyzer component provides image analysis services for the Drone Simulator. It receives images over gRPC (normally through a zero-copy shared-memory handle, falling back to JPEG-encoded bytes when shared memory isn't available), runs the selected computer vision model, and returns either object detection results or segmentation masks (segmentation masks use the same shared-memory-or-JPEG transport on the way back).

It currently supports:

* Object detection models (none is configured at the moment; see [Adding Models](docs/ADDING_MODELS.md)).
* Segmentation using ALVQ-based models.
* Runtime model switching.
* Runtime parameter updates for configurable thresholds and postprocessing options.
* Large image payloads through increased gRPC message limits.

The Analyzer is designed as a standalone service. Other components communicate with it through the generated protobuf interfaces in `analyzer/proto`.

## Repository Structure

```text
analyzer/
├── config/
│   ├── config.yaml
│   └── loader.py
├── docs/
│   └── ADDING_MODELS.md
├── interfaces/
│   ├── handlers/
│   │   ├── base.py
│   │   ├── detection/
│   │   └── segmentation/
│   └── servicer.py
├── models/
│   └── architectures/
│       └── alvq/        ALVQ model code, weights and the digiagro extension
├── proto/
└── server.py
```

## Responsibilities

The Analyzer is responsible for:

* Loading model configuration from `config/config.yaml`.
* Initializing the active model handler.
* Running inference on incoming image requests.
* Returning model outputs as protobuf-compatible responses.
* Exposing model and parameter options to other components.

Model-specific inference logic is implemented in handlers. For example, the ALVQ handlers perform segmentation.

## Running the Analyzer Server

Start the Analyzer service from the `analyzer` directory:

```bash
python server.py
```

Without `--model` it starts with ALVQ-Plants-CUDA, or with the first model that can run when the GPU doesn't work. A specific model can be selected at startup:

```bash
python server.py --model ALVQ-Discolored-Plants-CPU
```

A model that isn't configured or can't run here falls back to that default (the log says so). The model key must exist in:

```text
analyzer/config/config.yaml
```

The server listens on the Analyzer port defined in:

```python
elements.ports.PortConfig.PORT_ANALYZER
```
## Configuration

Model configurations are stored in:

```text
analyzer/config/config.yaml
```

A model configuration names the handler class that runs the model and the runtime parameters other components can change.

Example:

```yaml
models:
  MODEL_KEY:
    model_type: segmentation
    handler: analyzer.interfaces.handlers.segmentation.my_model.MyHandler
    weights_file: models/architectures/my_model/weights.pt
    dynamic_options:
      threshold:
        minimum: 0
        maximum: 1
        step: 0.01
        value: 0.5
      image_quality:
        minimum: 1
        maximum: 100
        step: 1
        value: 100
```

Configuration fields:

| Field               | Purpose                                                                                                         |
|---------------------|-----------------------------------------------------------------------------------------------------------------|
| `model_type`        | How the result is interpreted: `segmentation` or `object-detection`.                                            |
| `handler`           | Dotted `module.path.ClassName` of the handler class.                                                            |
| `weights_file`      | Path to the trained weights, relative to `analyzer/`. Read by the handler.                                      |
| `requires_digiagro` | `true` for models that need the `digiagro` CUDA extension; hidden when the GPU self-test fails.                 |
| `dynamic_options`   | Runtime-adjustable parameters, shown as controls in the GUI.                                                    |

Any other field can be read by the handler with `self.config_loader.get(...)`. Two option names have a special meaning for segmentation models (`invert_segmentation`, `filter_segmentation`: how the mask is laid over the camera view), and `image_quality` sets the JPEG quality used when shared memory isn't available; see [Adding Models](docs/ADDING_MODELS.md#4-runtime-parameters-dynamic_options).

The `dynamic_options` section defines parameters that can be changed while the application is running. These options are exposed to the Client UI as sliders, or as checkboxes for options with `minimum: 0`, `maximum: 1` and `step: 1`.

Each dynamic option should contain:

```yaml
minimum:
maximum:
step:
value:
```

The handler can read runtime values through `ConfigLoader`, for example:

```python
threshold = self.config_loader.get("threshold")
```

## Supported Model Types

### Object Detection

Object detection handlers return bounding boxes, rescaled to the original image size. No detection model is configured at the moment (the YOLO leaf detector was removed together with the dataset it was trained on); `docs/ADDING_MODELS.md` shows a minimal detection handler.

### Segmentation

Segmentation handlers return an encoded segmentation image. The ALVQ handlers decode the image, run pixel-wise classification or CUDA-accelerated segmentation, encode the result, and return it as a prediction response.

Relevant files:

```text
interfaces/handlers/segmentation/alvq_plants_cuda.py             ALVQ-Plants-CUDA: plants vs. soil
interfaces/handlers/segmentation/alvq_discolored_plants_cuda.py  ALVQ-Discolored-Plants-CUDA: yellowing plants
interfaces/handlers/segmentation/alvq_discolored_plants_cpu.py   ALVQ-Discolored-Plants-CPU: the same, without a GPU
interfaces/handlers/segmentation/alvq_plant_stats_cuda.py        ALVQ-Plant-Stats-CUDA: plant outlines with size and colour per plant
models/architectures/alvq/
```

## Model Handlers

All handlers inherit from `BaseHandler`.

A handler is responsible for:

* Loading model-specific resources.
* Decoding incoming images.
* Running inference.
* Formatting prediction responses.
* Reading runtime parameters from `ConfigLoader`.

Shared image conversion and encoding helpers are provided by the base class.

## Adding a New Model

For a detailed walkthrough, see:

```text
docs/ADDING_MODELS.md
```

At a high level, adding a model requires:

1. Add the model weights and architecture code under `models/`.
2. Add the model configuration to `config/config.yaml`, including a `handler:` field pointing at the handler class to use.
3. If no existing handler fits, create one under `interfaces/handlers/` (otherwise point `handler:` at the existing one and skip this).
4. Test model loading, parameter updates, and prediction responses.

## Troubleshooting

### Runtime parameters do not appear in the UI

Check that the selected model has a `dynamic_options` section in `config/config.yaml`.

Each option must include:

```yaml
minimum:
maximum:
step:
value:
```

### CUDA models are missing from the list

At startup the Analyzer tests the GPU in a separate process (import `digiagro`, copy data to the GPU and back, 60 s timeout). If that fails, every model with `requires_digiagro: true` is hidden and the log says `CUDA models are hidden: ...` with the reason. With broken drivers the extension still imports but its calls fail or hang, which used to freeze the application. Set `DRONE_SIMULATOR_DISABLE_CUDA=1` to skip the test and hide the CUDA models.

### CUDA segmentation fails to import

The ALVQ CUDA handlers depend on the native `digiagro` extension. Make sure it has been built for this machine (`digiagro.so` on Linux, `digiagro.pyd` on Windows, in `models/architectures/alvq`); rebuild it with `third_party/rug/build.sh` or `third_party\rug\build.ps1`.
