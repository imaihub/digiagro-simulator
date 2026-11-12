# Device Component

The Device component provides the simulated hardware layer for the Drone Simulator. It represents the drone, stores vehicle state, exposes simulated sensors, and serves the current drone view and telemetry through gRPC.

The Device component does not load datasets directly. Instead, it communicates with DatasetProvider to retrieve cropped images, minimaps, dataset metadata, coordinate conversions, and blur settings.

In the current simulator setup, Device acts as the bridge between the Controller and the simulated world.

It currently supports:

* Simulated drone vehicle.
* Shared vehicle state for position and velocity.
* Simulated camera backed by DatasetProvider image crops.
* Simulated GPS backed by DatasetProvider coordinate conversion.
* Camera geometry calculations for ground coverage and GSD.
* Position validation based on camera footprint and dataset bounds.
* Runtime camera parameter changes.
* Runtime blur parameter changes.
* Dataset switching through DatasetProvider.
* Minimap retrieval.
* Drone state retrieval over gRPC.
* Saving raw and processed image pairs through DatasetProvider.

## Repository Structure

```text
device/
├── clients/
│   ├── client_base.py
│   └── dataset_provider_client.py
├── commands/
├── core/
│   ├── camera_parameters.py
│   ├── dataset_config.py
│   ├── drone_camera_model.py
│   ├── drone_state.py
│   ├── sensors/
│   │   ├── base.py
│   │   ├── camera.py
│   │   ├── gps.py
│   │   └── world_info.py
│   └── vehicles.py
├── proto/
├── controller.py
└── server.py
```

The component is organized around four main areas:

```text
clients/      gRPC clients used to talk to other components.
core/         Vehicle state, camera model, sensors, and vehicle implementations.
proto/        Generated gRPC/protobuf interfaces.
server.py     Device gRPC server entry point.
```

## Responsibilities

The Device component is responsible for:

* Storing and exposing simulated drone state.
* Managing simulated sensors.
* Requesting image data and metadata from DatasetProvider.
* Computing camera footprint and ground coverage.
* Validating whether requested drone positions stay inside dataset bounds.
* Exposing drone view, drone state, camera parameters, blur parameters, dataset metadata, and minimap data over gRPC.

The drone state contains:

```text
x position
y position
z position
x velocity
y velocity
z velocity
```

## Running the Device Server

Start the Device service from the `device` directory:

```bash
python server.py
```

The server initializes the Device controller, creates a simulated drone, starts simulated sensor threads, and starts the gRPC server.

The server listens on the Device port defined in:

```python
elements.ports.PortConfig.PORT_DEVICE
```

The gRPC server should use large message limits. Image frames are normally passed as small zero-copy shared-memory handles (`elements/shared_frame.py`) rather than full image payloads, but the large limits are still needed for the JPEG-encoded fallback path used when shared memory isn't available.

## Component Dependencies

Device depends on DatasetProvider at runtime.

The simulated drone creates a DatasetProvider client:

```python
DatasetProviderClient()
```

This client connects to the DatasetProvider port:

```python
elements.ports.PortConfig.PORT_DATASET_PROVIDER
```

DatasetProvider should be started before Device.

## Runtime Flow

A typical Device runtime flow is:

1. `server.py` starts.
2. The Device controller is initialized.
3. A `SimulatedDrone` is created.
4. The DatasetProvider client connects to DatasetProvider.
5. Simulated camera and GPS sensor threads are started.
6. The Device gRPC server starts.
7. The Controller sends position and velocity updates.
8. The Controller requests the current drone view.
9. Device calculates the camera footprint.
10. Device requests the cropped image from DatasetProvider.
11. Device returns the encoded image bytes.

## Simulated Sensors

Sensors live in:

```text
device/core/sensors/
```

All sensors inherit from:

```text
device/core/sensors/base.py
```

Each sensor implements:

```python
run()
```

and exposes the latest value through:

```python
fetch()
```

### Simulated Camera

The simulated camera is implemented in:

```text
device/core/sensors/camera.py
```

It periodically requests image bytes from DatasetProvider.

The camera uses request parameters such as:

```text
current drone position
crop coordinates
viewport dimensions
velocity values
resize dimensions
```

The camera runs in a background thread. A view request may therefore return the most recently fetched image instead of a freshly fetched synchronous image.

### Simulated GPS

The simulated GPS is implemented in:

```text
device/core/sensors/gps.py
```

It periodically asks DatasetProvider to convert the current drone X/Y position to display coordinates.

For GeoTIFF datasets, this can return longitude and latitude. For basic image datasets, this may return pixel coordinates.

### World Info

`WorldInfo` is a small wrapper around DatasetProvider metadata requests.

It provides access to:

* Dataset changes
* Minimap data
* Dataset metadata
* Dataset options
* Dataset bounds

## Camera Geometry

Camera geometry is implemented in:

```text
device/core/drone_camera_model.py
```

The `DroneCameraModel` computes the relationship between camera settings, altitude, image resolution, and ground coverage.

Units used by this model:

```text
sensor size       millimeters
focal length      millimeters
altitude          meters
resolution        pixels
GSD               millimeters per pixel
coverage          meters
```

Important calculations include:

* Ground sampling distance
* Ground coverage width and height
* Projected coverage for modified camera settings
* Conversion from ground area to dataset pixels
* Altitude estimation from desired ground coverage

## Camera Parameters

Camera parameters are represented by:

```text
device/core/camera_parameters.py
```

Common fields include:

```text
fov
focal_length
sensor_width_metric
sensor_height_metric
sensor_width_pixels
sensor_height_pixels
height
```

These parameters are used to determine camera footprint and validate whether a requested drone view can be cropped from the dataset.

FOV and focal length are linked. Changing one can require recalculating the other.

## Position Validation

Position validation prevents the drone from requesting views outside the available dataset.

The Device server uses two camera models:

* The active Device camera model, based on current runtime camera settings and drone height.
* The dataset camera model, based on dataset metadata.

The Device model computes the ground footprint of the current view. The dataset model converts that ground footprint into dataset pixel dimensions.

A position is valid when the resulting crop rectangle stays inside the dataset bounds.

## Image Retrieval

Image retrieval follows this path:

1. The Controller calls Device for the current view.
2. Device reads the current drone position and camera parameters.
3. Device computes the ground footprint.
4. Device converts the footprint to dataset pixel dimensions.
5. Device updates simulated camera request parameters.
6. The simulated camera retrieves image bytes from DatasetProvider.
7. Device returns encoded image bytes.

Because the simulated camera runs asynchronously, the returned image may be one sensor cycle behind the newest request.

## Generated Data and Assets

The Device component itself does not usually generate large files. Image saving is delegated to DatasetProvider.

Device may depend on generated protobuf files under:

```text
device/proto/
```

Generated protobuf files should either be committed consistently or regenerated as part of the project setup.
