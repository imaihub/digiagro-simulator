# digiagro (RUG)

CUDA accelerated segmentation of plants in (drone) images, exposed to Python as the `digiagro` module.

## Author

This code and the models it implements were developed for the DigiAgro project by Paul Teeninga of the University of Groningen (Rijksuniversiteit Groningen, RUG), who is the author of the original model repository.

## About this copy

This is a build-only copy of the RUG model repository: just the CUDA sources, the Python bindings and the build scripts. The training code, notebooks and training data are not included.

The ALVQ model definition used by the simulator lives in `analyzer/models/architectures/alvq/alvq.py`, next to the trained weights and the compiled module.

## Requirements

- **NVIDIA GPU and driver**: a CUDA capable NVIDIA GPU with an up-to-date driver. The build targets the GPU in the build machine. https://www.nvidia.com/drivers
- **CUDA Toolkit** (12 or 13): the nvcc compiler plus the CUDA runtime, NPP, thrust and cub libraries used by the code. https://developer.nvidia.com/cuda-downloads
- **CMake** (3.24 or newer): generates the build. On Windows the copy bundled with Visual Studio works. https://cmake.org/download/
- **The simulator's `.venv`**: the module is built against the simulator's Python and numpy, so run the simulator's setup script first.

Linux only:

- **A C++ compiler**: GCC (`build-essential` on Debian/Ubuntu) or Clang, in a version your CUDA release supports.

Windows only:

- **Visual Studio or Build Tools for Visual Studio** with the **Desktop development with C++** workload: provides the MSVC compiler that nvcc requires, as well as CMake and Ninja. Install it **before** the CUDA Toolkit so CUDA can register itself with Visual Studio. https://visualstudio.microsoft.com/downloads/

## Build instructions

The simulator's `setup_linux.sh` / `setup_windows.ps1` run these automatically. To rebuild by hand:

Linux:

```
./build.sh
```

Windows (PowerShell):

```
.\build.ps1
```

Both accept `--clean`/`-Clean` and `--debug`/`-Debug`.

The module is installed to `analyzer/models/architectures/alvq` in the simulator. On Linux that is `digiagro.so`; on Windows it is `digiagro.pyd`, with the NPP DLLs it needs copied next to it.
