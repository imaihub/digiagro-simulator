#!/usr/bin/env bash
# Builds digiagro.so against the simulator's Python environment and installs it
# to analyzer/models/architectures/alvq.
#
# Usage: ./build.sh [--clean] [--debug]
# Requires: the simulator's .venv (run setup_linux.sh first), CUDA Toolkit,
# a C++ compiler and CMake >= 3.24. See README.md.
set -euo pipefail

cd "$(dirname "$0")"

ROOT_DIR="$(cd ../.. && pwd)"
BUILD_DIR=build
BUILD_TYPE=Release
INSTALL_DIR="$ROOT_DIR/analyzer/models/architectures/alvq"

for arg in "$@"; do
  case "$arg" in
    --clean) rm -rf "$BUILD_DIR" ;;
    --debug) BUILD_TYPE=Debug ;;
    *) echo "Unknown argument: $arg" >&2; exit 1 ;;
  esac
done

# The module is tied to the Python (and numpy) version it is built against, so
# build it against the simulator's own environment
PYTHON="$ROOT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "$PYTHON not found. Run setup_linux.sh first." >&2
  exit 1
fi

# Use the nvcc that is first on PATH (the one `nvcc --version` shows). CMake
# searches on its own otherwise and can pick an older distro nvcc, e.g.
# /usr/bin/nvcc from Ubuntu's nvidia-cuda-toolkit, which fails with a newer
# CUDA install. Fall back to the default CUDA install location.
if [[ -z "${CUDACXX:-}" ]]; then
  if command -v nvcc >/dev/null; then
    export CUDACXX="$(command -v nvcc)"
  elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export CUDACXX=/usr/local/cuda/bin/nvcc
  fi
fi

"$PYTHON" -c "import numpy" || { echo "numpy is not installed for $PYTHON" >&2; exit 1; }

cmake -S . -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
  -DPython3_EXECUTABLE="$PYTHON"
cmake --build "$BUILD_DIR" --config "$BUILD_TYPE" --parallel
cmake --install "$BUILD_DIR" --config "$BUILD_TYPE" --prefix "$INSTALL_DIR"

echo "Installed to $INSTALL_DIR"
