# Client Component

The Client component provides the graphical user interface and input-control layer for the Drone Simulator. It displays the live drone camera feed, minimap, telemetry, PID information, logs, and configurable simulation parameters.

The Client does not perform simulation, dataset loading, or model inference itself. It communicates with the Controller through gRPC (and, for the Datasets screen only, directly with the DatasetProvider) and acts as the operator interface for the simulator.

It currently supports:

* PyQt6-based graphical user interface.
* Live drone camera view.
* Minimap display with waypoint selection.
* Keyboard and joystick input.
* Runtime model and dataset selection.
* Camera, blur, trigger-rate, and PID parameter controls.
* Dynamic parameter panels.
* Live PID plotting.
* GUI log display.

## Repository Structure

```text
client/
├── config/
│   ├── config.yaml
│   └── config_parser.py
├── core/
│   ├── command_dispatcher.py
│   ├── command_iteration.py
│   ├── controller.py
│   ├── device_value.py
│   ├── devices/
│   ├── input_devices_controller.py
│   ├── movement/
│   └── commands/
├── gui/
│   ├── maingui.py
│   ├── utils.py
│   └── widgets/
├── proto/
└── main.py
```

The Client is organized around four main areas:

```text
config/       Client configuration and templates.
core/         Input parsing, command dispatching, and backend communication.
gui/          PyQt6 widgets and main application window.
proto/        Generated gRPC/protobuf interfaces.
```

## Responsibilities

The Client is responsible for:

* Starting and managing the GUI.
* Displaying camera images, minimap data, telemetry, PID information, and logs.
* Reading keyboard or joystick input.
* Converting input into movement, waypoint, zoom, minimap, and inference commands.
* Sending commands and requests to the Controller.
* Building runtime parameter controls from configuration and backend options.

The Client should only handle user interaction and visualization. Simulation state, dataset access, and inference are handled by other components.

## Running the Client

Start the Client from the `client` directory:

```bash
python main.py
```

Use keyboard input:

```bash
python main.py --input-type keyboard
```

Use joystick input:

```bash
python main.py --input-type joystick
```

Disable inference support:

```bash
python main.py --no-inference
```

Set the size the camera image is requested at, for example for a 4K screen:

```bash
python main.py --screen-width 3840 --screen-height 2160
```

The simulated camera always produces its frame at the camera's own sensor resolution (the sensor pixel sliders), with blur effects applied before that. This size only decides how large that frame is sent to the GUI, fitted inside it without stretching, so effects look the same at any size. Two things do follow it: live inference runs on this display-sized image (saved photos and the Analysis tab use the full sensor resolution), and the minimap's height is derived from this aspect ratio.

Set the minimap width:

```bash
python main.py --minimap-width 700
```

Show demo controls:

```bash
python main.py --demo
```

Choose a theme for the GUI:

```bash
python main.py --theme dark/light
```

## Configuration

The Client uses configuration files for templates and UI controls.

### Templates

Templates are configured through:

```text
client/config/config.yaml
```

Example:

```yaml
templates:
  Template Name:
    dataset: dataset_name
    model: model_name
    invert_segmentation: false
    filter_segmentation: true
```

A template links a dataset and model together. Optional segmentation flags control how segmentation output is displayed.

### Control Parameters

The dynamic control panel can be configured with parameter definitions such as:

```yaml
parameters:
  camera:
    FOV:
      min: 0
      max: 180
      step: 1
      default: 60

  general:
    height:
      min: 0.1
      max: 30
      step: 0.01
      default: 3

    speed:
      min: 50
      max: 2000
      step: 50
      default: 500
```

Parameters with numeric `min`, `max`, `step`, and `default` values are shown as sliders.

Parameters with `min: 0`, `max: 1`, and `step: 1` can be shown as checkboxes.

Each top-level key under `parameters` (`camera`, `general`, `PID`, ...) becomes its own labeled group box in the control panel -- for example `general` renders as "General Parameters". `height` (the drone's current altitude) and `speed` (a simple X/Y movement speed multiplier, an easier alternative to tuning individual PID gains for people who don't need the per-axis Kp/Ki/Kd terminology -- see [Adjusting Drone Movement](../README.md#adjusting-drone-movement)) live there rather than under `camera`, since altitude and movement speed aren't camera/lens properties.

Two group boxes -- `model` (Analyzer's runtime-adjustable parameters) and
`blurs` (DatasetProvider's blur effects) -- are deliberately absent from this
static file. Both are built at runtime instead, from whatever the backend
currently reports (`GetParameterOptions`/`GetBlurOptions`), the same way as
each other: `Controller.refresh_runtime_parameters()` fetches the options and
`ControlPanel.refresh_parameters(params, section_name=..., remove_missing=True)`
rebuilds that section's sliders to match. A model change or a new blur effect
shows up as sliders with no `control_parameters.yaml` edit needed.

## Keyboard Controls

| Key | Action                       |
|-----|------------------------------|
| W   | Move up on the Y axis        |
| S   | Move down on the Y axis      |
| A   | Move left on the X axis      |
| D   | Move right on the X axis     |
| T   | Zoom in / increase height    |
| G   | Zoom out / decrease height   |
| M   | Toggle minimap mode          |
| I   | Toggle inference             |
| 1   | Add waypoint in minimap mode |
| 2   | Clear waypoints              |

## Joystick Input

Joystick support is handled through the input device system in:

```text
client/core/devices/
client/core/input_devices_controller.py
```

Joystick axes are converted into movement commands. Buttons and switches are converted into minimap, inference, and waypoint commands.

A trigger threshold/deadzone is used to ignore small joystick values.

During development, the following controller was used:

```text
GreatPlanes - RealFlight R/C Flight Simulator
```

## GUI Overview

The main GUI is built in:

```text
client/gui/
```

Important parts include:

```text
maingui.py                         Main application window.
widgets/drone/drone_view.py        Live camera feed.
widgets/controls/minimap.py        Minimap and waypoint interaction.
widgets/controls/control_panel.py  Dynamic controls and dropdowns.
widgets/panels/info_panel.py       Dataset and drone telemetry.
widgets/panels/pid_info_panel.py   PID values and graphs.
widgets/panels/log_panel.py        GUI log output.
```

The GUI receives data through Qt signals so background update loops do not directly modify widgets.

## Backend Communication

The Client communicates with the Controller through a gRPC wrapper, `ControllerClient` in `core/clients/controller_client.py`. The Datasets screen (adding, editing and removing datasets) uses `DatasetProviderClient` in `core/clients/dataset_provider_client.py`, which talks to the DatasetProvider directly.

This wrapper is responsible for constructing protobuf requests and calling the generated gRPC stub. The rest of the Client should use this wrapper instead of creating protobuf requests directly.

## Runtime Flow

A typical Client runtime flow is:

1. `main.py` parses command-line arguments.
2. A `QApplication` is created.
3. The main GUI widget is initialized.
4. The Client creates its gRPC wrapper for the Controller.
5. Input devices are registered.
6. GUI widgets are created and connected with Qt signals.
7. Background loops request frames, telemetry, minimap data, and PID values.
8. User input is converted into command objects.
9. Commands are dispatched to the Controller.

## Troubleshooting

### The joystick is not detected

Check that the joystick is connected and visible to the input backend.

To force keyboard mode, start the Client with:

```bash
python main.py --input-type keyboard
```

### Inference cannot be enabled

Inference must be enabled when starting the Client. Start with inference enabled, then toggle it during runtime from the GUI or input device.

### The GUI starts but no image appears

Check that the other components are running, especially:

1. DatasetProvider
2. Device
3. Analyzer
4. Controller

The Client depends on the Controller, which depends on the other backend services.

### Runtime parameters are missing

Check that the active Analyzer model exposes runtime parameters in its `dynamic_options` configuration.

Also check that the Controller can retrieve these options from Analyzer and forward them to the Client.
