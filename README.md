# DigiAgro Drone Simulator

**Test your drone's camera and image-recognition model on your PC, before anything takes off.**

The Drone Simulator lets you fly a virtual drone over real aerial photos of farm fields. You choose the camera, lens, altitude and flying speed, add the blur and shaking a real camera would suffer, and watch a computer-vision model (for example one that separates plants from soil, or flags discoloured plants) work on the live camera image. You can record a whole flight and score the model on the recording afterwards.

That way you find out whether a model, camera or flight plan will work *before* building hardware or booking a flight.

The Drone Simulator was developed within the DigiAgro research project.

## See it in action

These videos are recorded from the real application. Click a preview to watch the full video with captions.

### Rehearse a complete mission

Pick a field and a model, enter the specs of the camera you plan to use, set altitude and speed, and add the blur that comes with them. Click waypoints on the map, record the flight, and let the model analyse every photo, with and without blur, so you can see what the blur costs. Here a model looks for discoloured plants on a beetroot field in September.

<a href="videos/mission.mp4"><img src="videos/mission.webp" alt="Mission rehearsal: plan a flight over a beetroot field, record it and analyze the recording" width="720"></a>

### How fast can the drone fly before the model stops seeing?

A model separates lettuce from soil live. Speed up, add motion blur, an out-of-focus lens and a shaky camera, and watch whether the edges between plant and soil still hold.

<a href="videos/speed_vs_blur.mp4"><img src="videos/speed_vs_blur.webp" alt="Stress-testing a segmentation model with speed, motion blur, defocus and shake" width="720"></a>

### Which camera, lens and altitude do you need?

Over young beetroot rows, the model masks out the soil between the plants at 8 m, but from 30 m those strips shrink to a few pixels. A longer lens brings them back; a wider lens covers more ground but loses them. Try setups like this without buying any of them.

<a href="videos/camera_setup.mp4"><img src="videos/camera_setup.webp" alt="Comparing altitudes and lenses against a segmentation model on a beetroot field" width="720"></a>

### One field, two flights

The same beetroot field in July and in September. A model that flags discoloured plants finds almost nothing on the healthy July crop and lights up the yellowing patches in September. The same flight is also available as the original photos, to compare with the merged map.

<a href="videos/two_flights.mp4"><img src="videos/two_flights.webp" alt="Testing a model on two flights of the same field, and the map versus the original photos" width="720"></a>

## What you can do with it

* **Fly** over large aerial photos of real fields with the keyboard or a game controller, or let the drone follow a route you click on the map.
* **Set up the camera** you plan to use: lens, sensor size, altitude and speed. The picture updates instantly.
* **Make the picture worse on purpose**: add motion blur, an out-of-focus look or camera shake to see how robust a model is.
* **Run image-recognition models live** on the camera picture and change their settings while flying.
* **Record a flight**: every photo is saved twice, sharp and with the simulated blur.
* **Analyse photos afterwards**, from a recorded flight or any folder of your own, and compare the results side by side.
* **Add your own fields** from a folder of photos or a single GeoTIFF map, straight from the app.

## Getting started

### 1. Install

The simulator runs on **Linux** and **Windows**. Open a terminal in this folder and run the setup script for your system. It installs everything that's needed:

```bash
./setup_linux.sh          # Linux
```

```powershell
.\setup_windows.ps1       # Windows (PowerShell)
```

Some of the fastest models need an NVIDIA graphics card with a recent driver (version 580 or newer, for CUDA 13). The setup script prepares them when one is available; without one, those models are simply hidden and everything else still works.

### 2. Field data

The simulator works straight after cloning: a small sample field of Croptimal potato photos is included. More fields can be downloaded; see [Datasets](#datasets) below. You can also add your own fields from inside the app, in the **Datasets** screen.

The trained models are included as well. The fastest ones need an NVIDIA graphics card (see step 1).

### 3. Start

```bash
./start_simulator.sh                                              # Linux
```

```powershell
powershell -ExecutionPolicy Bypass -File start_simulator.ps1      # Windows
```

This starts all parts of the simulator and then opens the window. Closing the window stops all parts again; `./stop_simulator.sh` or `stop_simulator.ps1` does the same from a terminal. If something fails to start, the script tells you which part and where its log is.

### 4. Your first flight

1. In the control panel on the right, choose a **Template**: a ready-made combination of a field and a model. You can also pick a **Dataset** (field) and **Model** yourself.
2. Fly with **W A S D**, climb with **G** and descend with **T**.
3. Press **I** to switch the model on and see what it finds.
4. Drag the sliders on the right to change the camera, the speed, the model's settings or the blur effects.

## Flying the drone

| Key | Action |
| --- | --- |
| W / S | Fly forward / back (up / down on the map) |
| A / D | Fly left / right |
| G / T | Climb / descend |
| I | Switch the model on or off |
| M | Toggle minimap mode |
| 1 | Add a waypoint (in minimap mode) |
| 2 | Clear the waypoints |

To plan a route, **click the map** in the bottom right to add waypoints (right-click removes the last one); **Start Simulation** then flies them. A USB game controller works too; it is used automatically when one is connected.

## The screens

The buttons in the green bar on the left switch between screens:

| Button | Screen |
| --- | --- |
| Camera | Fly, watch the camera and the model, record flights |
| Gamepad | Fine-tune how the drone moves (for advanced users, see below) |
| Keyboard | Overview of all keys |
| Database | Add, edit, rename or remove fields, and browse their photos |
| Magnifier | Analyse a folder of photos with a model |

## Recording and analysing a flight

1. Click waypoints on the map and set **Images per second** in the camera settings.
2. Type a name under **Simulation Name** and press **Start Simulation**. The drone flies the route and saves every photo twice: as the camera sees it, and with the simulated blur (`_processed`). The photos are stored in `datasetprovider/images/<name>_<date>`.
3. Open the **Analysis** screen, choose that folder and a model, and press **Run**. The results appear next to the original photos.

The same analysis can be run without opening the app; see [Image Analysis Script](IMAGE_ANALYSIS.md).

## Datasets

| Dataset | Included? | What it is |
| --- | --- | --- |
| **Croptimal-Potato-Sample** | Yes | 9 close-up photos of potato plants from Croptimal, reduced in size. Works out of the box. |
| Croptimal-Potato | Download | The same 9 photos at full resolution. |
| Track32-Lettuce | Download | 376 video frames of a lettuce field, filmed by Track32. |
| Beetroot-Map-17-July-2024 / -24-September-2024 | Download | Two flights over the same beetroot field by ABDrone, as a georeferenced map (GeoTIFF). |
| Beetroot-Photos-17-July-2024 / -24-September-2024 | Download | The same two flights as the original drone photos (JPG). |

**Download** the datasets from <https://nhlstenden.data.surf.nl/s/K38kdMMtRT7bP8i> (password: `mJhq~G)3Muw.5Ba`). Put the folders in `datasetprovider/Datasets/`, keeping their names, so that it looks like this:

```text
datasetprovider/Datasets/
├── ABdrone-Beets/
│   ├── RGB_17_juli_2025/
│   ├── RGB_24_september_2025/
│   ├── result_17_juli_2025.tif
│   └── result_24_september_2025.tif
├── Croptimal-PotatoPlants/
└── Track32-Lettuce/
```

Then open `datasetprovider/config/config.yaml`, and remove the `# ` in front of the entries you downloaded (the file explains how). The first time you fly over a dataset, the simulator builds a cache next to it. For the large photo sets this takes a while and needs disk space (about 23 GB for the 17 July photos).

**Map or photos?** The beetroot flights come in two forms:

* The **map** (`.tif`) is a georeferenced orthomosaic: all photos of the flight merged seamlessly into one picture of the whole field, with real-world scale and GPS positions. Use this for realistic flights. Distances, altitudes and speeds are in metres.
* The **photos** (`.JPG`) are the original drone photos at full resolution. They are **not** merged: the simulator places them side by side in a grid in file order, so neighbouring photos don't line up and the result is not a map of the field. Use these when you need the full photo detail.

### Croptimal potato data

The potato photos come from [Croptimal](https://croptimal.nl), a Dutch company that uses cameras and AI to detect diseases in potato crops. They are close-ups of about 1.3 m of crop each. The camera values in the config are an estimate that gives this scale, not the real camera. For more data or information, contact Croptimal through their website.

### Track32 lettuce data

The lettuce frames come from a video of a lettuce field by [Track32](https://www.track32.nl), a Dutch computer-vision company for agriculture. Each 1920 x 1080 frame covers about 2.7 m of field. The camera values in the config are an estimate that gives this scale. For more data or information, contact Track32 through their website.

### ABDrone beetroot data

The beetroot data was collected by [ABDrone](https://abdrone.nl), an agricultural drone operator, with a DJI Zenmuse P1 camera (35 mm lens) at 16 m. For more data or information about this dataset, contact Leks Bolderdijk at ABDrone: [leks@abdrone.nl](mailto:leks@abdrone.nl).

## When something doesn't work

* **A model is missing from the list**: the models ending in `-CUDA` need a working NVIDIA graphics card and driver. The simulator tests the graphics card at startup and hides these models when it doesn't respond, instead of freezing; the CPU model still works.
* **A field doesn't show up in the list**: most datasets have to be downloaded first and enabled in `datasetprovider/config/config.yaml`; see [Datasets](#datasets).
* **A field doesn't load**: check that its path in `datasetprovider/config/config.yaml` points to the photos on this computer, or edit it in the **Datasets** screen.
* **The simulator doesn't start**: the start script prints which part failed. The full output of every part is in `logs/startup/`.

---

## For developers

### Architecture

The simulator consists of five programs that talk to each other over gRPC:

```text
                              Analyzer
                                  ^
                                  |
DatasetProvider -> Device -> Controller -> Client
```

| Component | Role |
| --- | --- |
| [DatasetProvider](datasetprovider/README.md) | Loads datasets, builds minimaps, crops the camera view and applies the blur effects. The only component that touches dataset files. |
| [Device](device/README.md) | The simulated drone: camera geometry (sensor, lens, altitude) and position checks. Designed to be replaceable by real drone hardware. |
| [Analyzer](analyzer/README.md) | Runs the computer-vision models (segmentation or detection). See also [Adding Models](analyzer/docs/ADDING_MODELS.md). |
| [Controller](controller/README.md) | Movement (PID control, waypoints), inference requests, image saving. |
| [Client](client/README.md) | The graphical user interface. |

Each component is process-isolated with a narrow, typed API, the same shape a ROS2 node would have. There is no ROS2 dependency, but a component could be reimplemented as a ROS2 node without changing how the others talk to it. `device/core/sensors/` carries this further: its `Sensor` implementations (`FakeGPS`/`FakeCamera`) produce the message types in [`elements/interfaces/sensor_messages.py`](elements/interfaces/sensor_messages.py), shaped after `sensor_msgs/msg/NavSatFix` and `sensor_msgs/msg/Image`, so a real hardware sensor backed by ROS2 could be dropped in at that boundary alone.

### Environment

The project uses [`uv`](https://docs.astral.sh/uv/). With `uv` installed, `uv sync` from the repository root installs all dependencies; the setup scripts do this for you and also build the `digiagro` CUDA extension from `third_party/rug` (needs the CUDA Toolkit, see `third_party/rug/README.md`). PyTorch is installed from the CUDA 13.2 package index (`pyproject.toml`), which needs NVIDIA driver 580 or newer for GPU use. At startup the Analyzer tests the GPU in a separate process; models that need the extension are hidden from the model list when that test fails. After upgrading packages, rebuild the extension with `third_party/rug/build.sh` (or `build.ps1`).

### Manual startup

Start the components in this order, each from its own directory and in its own terminal, with `uv run python server.py` (or `main.py` for the client). Started this way, closing the window only stops the client:

1. `datasetprovider` (optional `--template <dataset>` to choose the startup dataset)
2. `device`
3. `analyzer` (optional `--model <model>`)
4. `controller` (optional `--min-res` / `--max-res` to limit zooming)
5. `client`

Client options:

```text
--no-inference              start without inference support
--input-type keyboard       keyboard or joystick (default: joystick, falls back to keyboard)
--trigger-threshold <value> joystick dead zone
--screen-width/--screen-height <pixels>
                            size the camera image is requested at; see client/README.md
--minimap-width <pixels>
--theme light/dark          neutral colors around the DigiAgro greens (default: light)
--demo                      show a button for every demo in client/config/config.yaml
```

### Configuration

| File | Contents |
| --- | --- |
| `datasetprovider/config/config.yaml` | Datasets (path, type, capture camera) and blur effects |
| `analyzer/config/config.yaml` | Models, their weights and runtime parameters |
| `client/config/config.yaml` | Templates (dataset + model pairs) and demos |
| `controller/config/config.yaml` | Movement: waypoint margin, maximum height and PID values |

How the drone moves (PID control per axis, flight modes, the Speed slider and tuning in the GUI) is documented in the [Controller README](controller/README.md#pid-control).

### Batch image analysis

`image_analysis.py` runs a model over every image in a folder (recursively) and mirrors the folder structure in the output. It starts its own Analyzer if none is running:

```bash
uv run python image_analysis.py \
  --input-folder datasetprovider/images/input_images \
  --output-folder datasetprovider/images/input_images_analysis \
  --model ALVQ-Plants-CUDA
```

See [Image Analysis Script](IMAGE_ANALYSIS.md) for all options.

### Tests

The test suite is described in [tests/README.md](tests/README.md).

### Data and model files

Only the small Croptimal sample dataset (`datasetprovider/sample_datasets/`) and the ALVQ model weights are committed. The other datasets are downloaded separately (see [Datasets](#datasets)). Generated files are not committed: the gRPC files are generated from `proto/*.proto` by `create_grpc_files.py` (the setup and start scripts run it), the `digiagro` CUDA extension is built by the setup script, and recorded images and experiment outputs stay local. Set `DRONE_SIMULATOR_DISABLE_CUDA=1` to hide the CUDA models without running the GPU self-test.

## Project context

The Drone Simulator was developed within the DigiAgro research project and is intended for research and demonstration. Some components are simulator-specific; others are designed to be replaceable by real hardware or external services.

## Acknowledgements

DigiAgro wordt financieel mogelijk gemaakt door een subsidie vanuit het Just Transition Fund. Ministerie van Economische
Zaken, Samenwerkingsverband Noord-Nederland (SNN) en European Union.
<p>
    <img src="resources/DigiAgro_logo.webp" width="auto" height="100" />
</p>

<img src="resources/acknowledgements.png" width="auto" height="100" />
