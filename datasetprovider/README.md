# DatasetProvider Component

The DatasetProvider component provides image data to the Drone Simulator. It loads configured datasets, prepares minimaps, crops the current drone camera view from the dataset, applies optional visual effects, and exposes the result through a gRPC service.

The DatasetProvider does not control the drone and does not run model inference. Its job is to act as the image and data source for the rest of the system.

It currently supports:

* Image-folder datasets made from `.jpg`, `.jpeg`, `.png`, `.jxl` (JPEG XL) and `.avif` files (any letter case). 16-bit and 10/12-bit images are converted to 8 bits, and transparency is dropped.
* TIFF/GeoTIFF datasets through `rasterio`.
* Minimap generation and loading.
* Cropping the current drone view from large datasets.
* Runtime blur effects.
* Dataset switching through gRPC.
* Dataset metadata retrieval.
* Coordinate conversion for GeoTIFF datasets.
* Saving raw and processed image pairs.

## Repository Structure

```text
datasetprovider/
├── blurs/
│   ├── base.py
│   ├── gaussian.py
│   ├── motion.py
│   └── shake.py
├── config/
│   ├── config.py
│   └── config.yaml
├── controller.py
├── core/
│   ├── datatypes/
│   └── loaders/
│       ├── base/
│       ├── dataset_loaders/
│       └── image_loaders/
├── proto/
└── server.py
```

The component is organized around four main areas:

```text
blurs/       Runtime image effects.
config/      Dataset configuration loading.
core/        Dataset metadata, dataset loaders, and image croppers.
server.py    gRPC server entry point.
```

## Responsibilities

The DatasetProvider is responsible for:

* Loading dataset configuration from `config/config.yaml`.
* Opening or preparing the active dataset.
* Creating or loading a minimap.
* Cropping the requested camera view from the dataset.
* Applying optional blur and shake effects.
* Returning encoded image data over gRPC.
* Returning dataset metadata and coordinates.

Image-folder datasets are prepared as a large memory-mapped image grid. TIFF/GeoTIFF datasets are opened with `rasterio` and cropped using raster windows.

## Running the DatasetProvider Server

Start the DatasetProvider from the `datasetprovider` directory:

```bash
python server.py
```

Load a specific dataset configuration:

```bash
python server.py --template Croptimal-Potato-Sample
```

Change the minimap generation scale:

```bash
python server.py --minimap-save-scale 0.1
```

The dataset key passed through `--template` must exist in:

```text
datasetprovider/config/config.yaml
```

The server listens on the DatasetProvider port defined in:

```python
elements.ports.PortConfig.PORT_DATASET_PROVIDER
```

## Configuration

Dataset configuration is stored in:

```text
datasetprovider/config/config.yaml
```

`path` is the only required field. Every other field falls back to a default, so the smallest possible entry is:

```yaml
datasets:
  DATASET_KEY:
    path: path/to/dataset
```

A fully specified entry looks like:

```yaml
datasets:
  DATASET_KEY:
    creator: Dataset Creator
    name: Human Readable Dataset Name
    path: path/to/dataset
    type: geotiff
    fov: 60
    focal_length: 21
    sensor_width_metric: 24
    sensor_height_metric: 24
    sensor_width_pixels: 1920
    sensor_height_pixels: 1080
    height: 16
```

The top-level key, such as `DATASET_KEY`, is the dataset identifier used by gRPC and startup arguments.

Fields:

| field name           | Description                                                                      | Default if omitted                           |
|-----------------------|------------------------------------------------------------------------------------|-----------------------------------------------|
| path                  | Path to the dataset file or image folder.                                        | -- (required)                                  |
| creator               | Dataset creator or organization.                                                 | `Unknown`                                       |
| name                  | Human-readable dataset name.                                                     | The `DATASET_KEY` itself                        |
| type                  | Dataset type, either geotiff or basic.                                           | `basic`                                         |
| fov                   | Camera field of view.                                                            | Automatically calculated from other settings    |
| focal_length          | Camera focal length.                                                             | 16                                              |
| sensor_width_metric   | Sensor width in millimeters.                                                     | 35                                              |
| sensor_height_metric  | Sensor height in millimeters.                                                    | 35                                              |
| sensor_width_pixels   | Sensor width in pixels.                                                          | 4000                                            |
| sensor_height_pixels  | Sensor height in pixels.                                                         | 4000                                            |
| height                | Default camera height in meters.                                                 | 1                                               |

The camera/sensor defaults don't correspond to any real camera. For a `basic` dataset with no real-world ground sampling distance, they just define an arbitrary but internally-consistent zoom level. If the acquisition camera and lens specifications are unknown, leave them at their defaults or estimate reasonable values.

## Supported Dataset Types

### Image-Folder Datasets

Image-folder datasets are loaded by:

```text
core/loaders/dataset_loaders/dataset_loader_image.py
core/loaders/image_loaders/image_loader_image.py
```

The loader searches the dataset folder and immediate subfolders for image files. It arranges the images in a square grid and stores the result as a NumPy memory map:

```text
dataset.bin
```

A minimap is also generated:

```text
minimap.png
```

The loader arranges images into a grid sized up to the next perfect square, rather than down. Any leftover cells (for example, 103 images padded up to a 11x11 grid of 121 cells) are filled with a black tile instead of dropping real images to force an exact square.

### TIFF/GeoTIFF Datasets

TIFF datasets are loaded by:

```text
core/loaders/dataset_loaders/dataset_loader_tiff.py
core/loaders/image_loaders/image_loader_tiff.py
```

TIFF data is opened through `rasterio`. The DatasetProvider crops image windows directly from the raster file instead of loading the full dataset into memory.

For GeoTIFF datasets, the DatasetProvider can convert pixel coordinates into longitude and latitude display strings.

The minimap is built in colour from the first three bands (an alpha band is ignored) and stored next to the GeoTIFF as `<name>_minimap.png`, so several GeoTIFFs can share a folder. A minimap from an older version named plain `minimap.png` is still used when the GeoTIFF is alone in its folder.

The ground scale of a GeoTIFF comes from its georeference, not from the camera fields in its config entry: orthomosaics are usually resampled while stitching, so their pixels don't match what the capture camera saw. The camera fields still set the starting lens, sensor and height of the simulated camera.

## Configuration file comments

`config/config.yaml` ships with commented-out entries for the datasets that have to be downloaded first. When datasets are added, edited, renamed or removed in the app, the file is rewritten with `ruamel.yaml` in round-trip mode, so those comments are kept.

## Adding a New Dataset

To add a dataset:

1. Place the dataset on disk.
2. Add a new entry to `config/config.yaml`.
3. Set the correct dataset `type`.
4. Check that the dataset path is correct.
5. Start the server with the new dataset key.

Example:

```yaml
datasets:
  My-New-Dataset:
    creator: My Organization
    name: My New Dataset
    path: /path/to/my/dataset.tif
    type: geotiff
    fov: 60
    focal_length: 21
    sensor_width_metric: 24
    sensor_height_metric: 24
    sensor_width_pixels: 1920
    sensor_height_pixels: 1080
    height: 16
```

Run:

```bash
python server.py --template My-New-Dataset
```

Only `path` is actually required; every other field above is optional and falls back to a default (see [Configuration](#configuration)). `type` still needs to be set explicitly for anything other than a plain image-folder dataset, since it defaults to `basic`.

For image-folder datasets, images should be in the dataset folder or in immediate child folders.

## Blur Effects

Blur effects live in:

```text
datasetprovider/blurs/
```

Available effects (configured in `config/config.yaml`'s `blurs:` section):

```text
motion blur
Gaussian blur
camera shake
```

Each is a `BaseBlur` subclass controlled by a single `amount` (its
strength/intensity -- kernel size, pixel offset, whatever that means for the
effect). `amount <= 0` disables the effect. `GetBlurOptions`/`SetBlurParameter`
expose them at runtime the same way Analyzer exposes model parameters
(`GetParameterOptions`/`SetParameter`): the GUI's blur sliders are built
dynamically from whatever `GetBlurOptions` reports, not a hardcoded list.

**Adding a new blur effect** only takes two steps, with no gRPC/proto, server,
or GUI changes needed:

1. Add a `BaseBlur` subclass to `datasetprovider/blurs/` implementing `apply`
   (and `required_padding`, if the effect needs extra source-crop margin the
   way `ShakeBlur`'s translation does). `apply` gets the camera image as a
   `uint8` NumPy array (height x width x 3) plus the drone's `velocity_x`,
   `velocity_y` and `velocity_z` as keyword arguments, and returns the
   processed image at the same size. It is only called while `amount > 0`.

   For example, overexposure (a camera that lets in too much light):

   ```python
   # datasetprovider/blurs/overexposure.py
   import numpy as np

   from datasetprovider.blurs.base import BaseBlur


   class OverexposureBlur(BaseBlur):
       """Brightens the image; `amount` is the extra brightness in percent."""

       def apply(self, image: np.ndarray, **kwargs) -> np.ndarray:
           if self.amount <= 0:
               return image
           brighter = image.astype(np.float32) * (1 + self.amount / 100)
           return np.clip(brighter, 0, 255).astype(np.uint8)
   ```

2. Add an entry for it under `blurs:` in `config/config.yaml`. The key is the
   name shown next to its slider (`overexposure` becomes "Overexposure"); `minimum`, `maximum` and `step` set the
   slider's range and `value` is its starting amount:

   ```yaml
   blurs:
     overexposure:
       handler: datasetprovider.blurs.overexposure.OverexposureBlur
       minimum: 0
       maximum: 200
       step: 5
       value: 0
   ```

Restart the simulator and the new slider appears with the other effects. The
example above is run by `tests/unit/test_blur_guide.py`, so it stays correct.

Blurs are applied in the order they're listed in `config.yaml`.

## Image Saving

The DatasetProvider keeps the latest raw and processed images in memory.

When saving is requested, the latest image pair is copied and queued for asynchronous saving. This prevents disk IO from blocking image serving.

By default, images are saved under:

```text
images/<folder_name>/
```

Output files are named with timestamps:

```text
YYYY-MM-DD_HH-MM-SS_microseconds.png
YYYY-MM-DD_HH-MM-SS_microseconds_processed.png
```

The save queue is bounded. If the queue is full, save requests can be dropped to avoid blocking the simulator.

## Image Encoding

Since every simulator component normally runs on the same machine, frames are primarily transported through zero-copy shared memory (`elements/shared_frame.py`): the DatasetProvider writes the raw pixel array into a named shared-memory segment and sends only a small handle (segment name and shape) over gRPC, instead of encoding and copying the full image through the message itself.

JPEG encoding is used as a fallback, for example when producer and consumer are not on the same machine, or shared memory isn't available.

The JPEG quality used for that fallback is controlled by:

```python
jpeg_quality
```

The default value is usually:

```text
90
```

For high-resolution datasets, lower JPEG quality can reduce bandwidth and latency.

## Runtime Flow

A typical DatasetProvider runtime flow is:

1. `server.py` parses command-line arguments.
2. The DatasetProvider controller is initialized.
3. The selected dataset is loaded.
4. A minimap is generated or loaded.
5. The gRPC server starts.
6. Device requests image bytes (for the Controller).
7. DatasetProvider crops the requested viewport.
8. Blur effects are applied.
9. The image is resized and written to shared memory (falling back to JPEG encoding if shared memory isn't available).
10. A handle to the image (or the encoded bytes, for the fallback path) is returned over gRPC.

## Troubleshooting

### Image-folder dataset grid contains black tiles

The loader rounds the image count up to the next perfect square to build a square grid, so a dataset whose image count isn't already a perfect square will have some empty cells. These are filled with black tiles rather than dropped, so every source image is still shown; the grid is just larger than the raw image count would suggest.

For example:

```text
103 images -> 11x11 grid (121 cells, 18 filled with black tiles)
```

### TIFF minimap generation uses too much memory

Lower the minimap save scale:

```bash
python server.py --minimap-save-scale 0.05
```

The TIFF loader may also clamp minimap dimensions to avoid extremely large output images.

### Dataset does not load

Check:

* The dataset key exists in `config/config.yaml`.
* The configured path exists.
* The dataset `type` is correct.
* Required dependencies, such as `rasterio`, are installed.

### GeoTIFF coordinates look wrong

Check that the source TIFF contains valid geospatial metadata and that pixel coordinates are passed in the expected order.
