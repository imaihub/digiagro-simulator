# Image Analysis Script

`image_analysis.py` runs Analyzer inference on an existing folder of images.

It recursively scans an input folder, sends each image to the Analyzer gRPC server, and saves the resulting output image in a new folder while preserving the original folder structure.

## Purpose

Use this script when you already have saved images and want to analyze them in batch without running the full Drone Simulator GUI.

It supports:

- Recursive image folder processing
- Analyzer model selection
- Runtime Analyzer parameters
- Segmentation output saving
- Object detection box drawing
- Preserving the input folder structure in the output folder

## Requirements

This script is standalone: it does not require the Analyzer to already be running.

By default, it looks for an Analyzer already listening on:

```text
127.0.0.1:6668
```

If one is found, it's reused as-is. Otherwise, the script starts its own local Analyzer process (using the model passed via `--model`), waits for it to finish loading, and stops it again once the script finishes -- so a plain `python image_analysis.py ...` just works without any separate setup. Its output is logged to `logs/image_analysis_analyzer.log`, which is useful if it fails to start (for example a missing `weights_file` path for the selected model).

This auto-start behavior only applies to the default local address. If `--analyzer-address` points elsewhere, or `--no-auto-start-analyzer` is passed, the script instead requires an Analyzer already running and reachable there (the previous behavior) -- start one manually from the Analyzer component directory:

```bash
python server.py
```

## Basic usage

```bash
python image_analysis.py \
  --input-folder datasetprovider/images/input_images \
  --output-folder datasetprovider/images/input_images_analysis
```

The output folder mirrors the input folder structure.

Example:

```text
input_images/
|-- plot_1/image_001.png
`-- plot_2/day_1/image_002.png
```

becomes:

```text
input_images_analysis/
|-- plot_1/image_001.png
`-- plot_2/day_1/image_002.png
```

## Select a model

```bash
python image_analysis.py \
  --input-folder datasetprovider/images/input_images \
  --output-folder datasetprovider/images/input_images_analysis \
  --model ALVQ-Plants-CUDA
```

## Set Analyzer parameters

Parameters can be passed as `key=value` pairs.

```bash
python image_analysis.py \
  --input-folder datasetprovider/images/input_images \
  --output-folder datasetprovider/images/input_images_analysis \
  --param threshold=0.5 \
  --param min_area=100
```

## Object detection

For object detection models, detections are drawn onto the original image. No detection model is configured at the moment; see [Adding Models](analyzer/docs/ADDING_MODELS.md) to add one (its `Green-Areas-CPU` example is a detection model). With that example added:

```bash
python image_analysis.py \
  --input-folder datasetprovider/images/input_images \
  --output-folder datasetprovider/images/input_images_analysis \
  --model Green-Areas-CPU \
  --box-threshold 0.25 \
  --draw-confidence
```

## Resizing before inference

`--resize-width`/`--resize-height` resize each image before sending it to the Analyzer, for example to match a model's expected input size, or to speed up inference on large images. They must be passed together.

Results are scaled back to the *original* image's size before saving: detection boxes are mapped back to original-image coordinates, and segmentation masks are resized back up, so the output always matches the input image's resolution regardless of the resize size used for inference.

```bash
python image_analysis.py \
  --input-folder datasetprovider/images/input_images \
  --output-folder datasetprovider/images/input_images_analysis \
  --model ALVQ-Plants-CUDA \
  --resize-width 640 \
  --resize-height 640
```

## Useful arguments

| Argument                     | Description                                                                            |
|-------------------------------|-----------------------------------------------------------------------------------------|
| `--input-folder`             | Folder containing images to analyze                                                    |
| `--output-folder`            | Folder where analyzed images are saved                                                 |
| `--analyzer-address`         | Analyzer gRPC address                                                                   |
| `--no-auto-start-analyzer`   | Don't auto-start a local Analyzer; require one already running at `--analyzer-address`  |
| `--analyzer-startup-timeout` | Seconds to wait for an auto-started Analyzer to finish loading its model                |
| `--model`                    | Analyzer model to activate before processing                                            |
| `--param key=value`          | Runtime Analyzer parameter. Can be used multiple times                                  |
| `--box-threshold`            | Detection threshold for supported detection models                                      |
| `--resize-width`             | Width to resize images to before inference. Must be passed with `--resize-height`       |
| `--resize-height`            | Height to resize images to before inference. Must be passed with `--resize-width`        |
| `--extensions`               | Image extensions to process (default: `.jpg .png .avif`)                                |
| `--save-original-on-empty`   | Save original image if Analyzer returns no result                                       |
| `--draw-confidence`          | Draw confidence values for object detections                                            |
| `--filter-segmentation`      | Filter out the models output from the original image as the result.                     |
| `--invert-segmentation`      | Invert the models output mask.                                                          |

## Notes

Supported image extensions are:

```text
.jpg, .jpeg, .png, .bmp, .tif, .tiff, .webp, .jxl, .avif
```

Only the ones passed with `--extensions` are processed. Results are saved in the same format as the input image.

The script saves segmentation outputs directly when using segmentation models. For object detection models, it draws predicted boxes on the original image.

Large output folders should not be committed to the repository.