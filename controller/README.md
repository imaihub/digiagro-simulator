# Controller Component

The Controller component coordinates the Drone Simulator. It is the central orchestration layer between the Client, Device, DatasetProvider, and Analyzer components.

The Controller receives movement and configuration commands from the Client, updates simulated drone setpoints through PID control, requests camera images from Device, optionally sends those images to Analyzer for inference, and returns processed images and telemetry back to the Client.

It currently supports:

* Relative drone movement commands.
* Waypoint-based drone movement.
* Height / zoom control.
* PID-based X/Y/Z movement.
* PID runtime tuning.
* PID telemetry and configuration retrieval.
* Device image retrieval.
* Analyzer inference forwarding.
* Dataset switching.
* Minimap retrieval.
* Camera parameter updates.
* Blur parameter updates.
* Trigger-rate controlled image saving.
* Streaming saved image paths during simulation capture.

## Repository Structure

```text
controller/
├── config/
│   ├── config_parser.py
│   ├── config.yaml
│   └── max_params.py
├── core/
│   ├── commands/
│   │   ├── analyzer_client.py
│   │   └── device_client.py
│   ├── controller.py
│   ├── simulation/
│   │   ├── movements/
│   │   │   ├── mover.py
│   │   │   └── pid.py
│   │   └── sim_controls.py
│   └── visualize/
│       ├── combine_boxes.py
│       └── utils.py
├── proto/
├── __init__.py
└── server.py
```

The component is organized around four main areas:

```text
config/       Runtime configuration and limits.
core/         Controller logic, gRPC clients, PID movement, and visualization.
proto/        Generated gRPC/protobuf interfaces.
server.py     Controller gRPC server entry point.
```

## Responsibilities

The Controller is responsible for:

* Receiving commands from the Client.
* Managing movement setpoints and waypoint queues.
* Running PID-based movement control.
* Communicating with Device for drone state, camera images, minimaps, datasets, camera settings, and blur settings.
* Communicating with Analyzer for model selection, runtime parameters, and inference.
* Returning camera images, inference overlays, telemetry, PID values, and task information to the Client.
* Coordinating image saving during simulation capture.

The Controller should not load datasets directly and should not run model inference directly. Those responsibilities belong to DatasetProvider and Analyzer.

## Running the Controller Server

Start the Controller from the `controller` directory:

```bash
python server.py
```

Optional runtime bounds can be provided:

```bash
python server.py --max-res 8000 --min-res 1920
```

Arguments:

```text
--max-res   Maximum allowed simulated resolution/view bound. -1 means use dataset bounds.
--min-res   Minimum allowed simulated resolution/view bound. -1 means use screen resolution.
```

The server listens on the Controller port defined in:

```python
elements.ports.PortConfig.PORT_CONTROLLER
```

The gRPC server uses large message limits because image payloads can be large. Frames are normally passed between same-machine components as small zero-copy shared-memory handles (`elements/shared_frame.py`) rather than full payloads, with JPEG encoding as a fallback when shared memory isn't available.

## Component Dependencies

Controller depends on:

* Device
* Analyzer

Device depends on DatasetProvider, so DatasetProvider and Device should be running before the Controller is used by the Client.

Recommended startup order:

1. DatasetProvider
2. Device
3. Analyzer
4. Controller
5. Client

## Configuration

Controller configuration is loaded from:

```text
controller/config/config.yaml
```

through:

```text
controller/config/config_parser.py
```

The configuration includes:

* Screen width and height
* Target waypoint margin
* Relative setpoint multiplier
* PID settings for free mode
* PID settings for waypoint mode
* PID settings for height / Z control

Runtime bounds are stored in:

```text
controller/config/max_params.py
```

The `Params` dataclass contains values such as:

```python
max_res: int = -1
min_res: int = -1
max_velocity: int = 2000
```

## Movement System

Movement logic lives in:

```text
controller/core/simulation/
```

The main movement class is:

```text
controller/core/simulation/sim_controls.py
```

The movement loop runs in a background thread and repeatedly:

1. Consumes relative setpoints.
2. Computes PID velocities.
3. Scales XY velocity if needed.
4. Computes proposed X/Y/Z positions.
5. Asks Device whether the proposed position is valid.
6. Sends velocity and position updates to Device.
7. Updates local PID state.

## PID Control

PID logic is implemented in:

```text
controller/core/simulation/movements/pid.py
```

The `DronePIDController` is a one-dimensional controller. The simulator uses three instances:

```text
X axis
Y axis
Z / height axis
```

Each PID controller exposes:

* P term
* I term
* D term
* Velocity output
* Current setpoint
* Current position

These values can be retrieved by the Client for live PID visualization.

## Flight Modes

The Controller supports two main flight modes.

### Free Mode

Free mode uses relative setpoints from manual controls.

A relative command is converted from direction and amplitude into X/Y movement deltas. These deltas are scaled by:

```python
relative_setpoint_multiplier
```

and consumed by the PID loop.

### Waypoint Mode

Waypoint mode uses absolute target positions.

Waypoints are queued and processed one at a time. The Controller waits until the drone is within the configured target margin before moving to the next waypoint.

## Waypoints

Waypoints are stored in a queue.

Each waypoint contains:

```text
x
y
z
```

The Controller can:

* Queue a waypoint
* Clear all waypoints
* Execute waypoints sequentially
* Report the current target
* Report queued waypoints
* Report whether waypoint movement is finished

This allows the Client to display the active target and pending route.

## Movement Configuration

Permanent movement defaults are configured in:

```text
controller/config/config.yaml
```

The most important general movement settings are:

```yaml
target_margin: 200
relative_setpoint_multiplier: 200
max_height: 50
```

`target_margin` defines how close the drone must get to a waypoint before it is considered reached.
`relative_setpoint_multiplier` controls the size of manual movement setpoint changes.
`max_height` limits the maximum simulated drone height.

PID values are configured separately for manual flight, waypoint flight, and height control:

```yaml
PID_controller:
  freemode:
    x:
      Kp: 8
      Ki: 8
      Kd: 0
      max_integral_error: 500
      drag: 10
      min_velocity: 0
      max_velocity: 500
    y:
      Kp: 8
      Ki: 8
      Kd: 0
      max_integral_error: 500
      drag: 10
      min_velocity: 0
      max_velocity: 500

  waypoint:
    x:
      Kp: 4
      Ki: 0
      Kd: 0
      max_integral_error: 500
      drag: 0.03
      min_velocity: 0
      max_velocity: 500
    y:
      Kp: 4
      Ki: 0
      Kd: 0
      max_integral_error: 500
      drag: 0.03
      min_velocity: 0
      max_velocity: 500

  z:
    Kp: 10
    Ki: 50
    Kd: 0
    max_integral_error: 50
    drag: 1
    min_velocity: 0
    max_velocity: 50
```

`freemode` is used for manual keyboard or joystick movement.

`waypoint` is used when the drone follows selected waypoints.

`z` is used for height / zoom movement.

The main values to tune are:

| Value                | Effect                                               |
|----------------------|------------------------------------------------------|
| `Kp`                 | Makes the drone move more strongly toward the target |
| `Ki`                 | Accumulates movement over time while error remains   |
| `Kd`                 | Derivative damping, currently often set to `0`       |
| `drag`               | Reduces accumulated integral movement                |
| `min_velocity`       | Minimum velocity threshold                           |
| `max_velocity`       | Maximum movement speed                               |
| `max_integral_error` | Limits integral buildup                              |

### Tuning in the GUI

Movement can be tuned while the simulator runs, without restarting anything:

* **Speed slider.** For a simpler way to change how fast the drone traverses the dataset, use the "Speed" slider in the "General Parameters" section of the control panel. It directly scales the X/Y `max_velocity` of the `freemode` controllers above, so it works as a single overall speed multiplier for manual and waypoint movement alike, on top of whatever PID values are configured. For georeferenced datasets it also shows the speed in m/s.
* **PID tab.** Open it with the gamepad button in the left sidebar. It shows live P, I and D graphs per axis and adds the per-axis PID sliders to the control panel. "Overwrite freemode PID" and "Overwrite waypoints PID" save the current values into the matching section of `controller/config/config.yaml`, so they become the new defaults for that flight mode.

The values that usually matter most for how movement feels are `Kp`, `Ki`, `drag`, `max_velocity` and `relative_setpoint_multiplier`. Higher `Kp` makes the drone move more strongly toward its target, a higher `max_velocity` allows faster movement, a higher `drag` reduces accumulated integral movement more strongly, and `relative_setpoint_multiplier` controls how large manual movement steps are.

## Inference Flow

The Controller can optionally forward camera images to Analyzer.

A typical image and inference flow is:

1. Client requests a view from Controller.
2. Controller requests the current camera image from Device.
3. Device returns encoded image bytes.
4. If inference is enabled, Controller sends the image to Analyzer.
5. Analyzer returns object detections or a segmentation result.
6. Controller visualizes the result.
7. Controller returns the final image to the Client.

Object detection results are drawn as bounding boxes.

Segmentation results can be returned directly or overlaid on the original image, depending on runtime options.

## Segmentation Visualization

Segmentation visualization is handled inside:

```text
controller/core/controller.py
```

Supported display options include:

```text
is_mask
invert_segmentation
filter_segmentation
```

`invert_segmentation` flips foreground and background interpretation.

`filter_segmentation` uses the mask as a hard filter instead of a translucent overlay.

## Image Saving

During simulation capture, the Controller periodically asks Device and DatasetProvider to save images.

The trigger rate determines how often images are saved.

The Controller stores or streams the saved raw and processed image paths so the Client can display capture progress.

## Runtime Flow

A typical Controller startup flow is:

1. Parse command-line arguments.
2. Initialize Controller.
3. Create Device client.
4. Create Analyzer client.
5. Initialize simulation controls.
6. Start PID movement thread.
7. Start waypoint execution thread.
8. Start gRPC server.
9. Wait for Client commands.

A typical movement flow is:

1. Client sends keyboard or joystick movement.
2. Controller receives a relative setpoint command.
3. Controller converts direction and amplitude to X/Y setpoints.
4. PID loop computes velocity.
5. Controller validates the proposed position through Device.
6. Controller sends velocity and position to Device.
7. Device updates simulated drone state.


## Troubleshooting

### The Client connects but the drone does not move

Check that:

* The Controller server is running.
* Device is running and reachable.
* The PID movement thread has started.
* Proposed positions are not rejected by Device position validation.
* Max velocity and PID values are not set too low.

### Inference does not appear

Check that:

* Analyzer is running.
* The selected Analyzer model loads successfully.
* Inference is enabled in the Client.
* Controller can reach Analyzer through its gRPC client.

### Dataset or minimap options are missing

Controller receives dataset and minimap information through Device. Check that:

* DatasetProvider is running.
* Device is connected to DatasetProvider.
* Device can retrieve dataset metadata and minimap data.

### Image saving does not produce files

Image saving is delegated through Device to DatasetProvider. Check that:

* DatasetProvider is running.
* The save folder is writable.
* The save queue is not full.
