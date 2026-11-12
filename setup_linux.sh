#!/bin/bash
#
# One-time setup for Linux: installs the uv Python package/project manager
# (if it isn't already installed) and creates the project's virtual
# environment (.venv) with every dependency from pyproject.toml/uv.lock.
#
# After this finishes, use ./start_simulator.sh to run the simulator.

set -eu

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if command -v uv >/dev/null 2>&1; then
    echo "uv is already installed: $(uv --version)"
else
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh

    # The installer places uv in ~/.local/bin, which may not be on PATH yet
    # in this shell session.
    export PATH="$HOME/.local/bin:$PATH"

    if ! command -v uv >/dev/null 2>&1; then
        echo "FATAL: uv was installed but is not on PATH."
        echo "Open a new terminal (or 'source ~/.bashrc' / ~/.zshrc, etc.) and re-run this script."
        exit 1
    fi
fi

echo "Creating the virtual environment and installing dependencies (this can take a while, especially for torch)..."
uv sync

# The gRPC files the components use to talk to each other are generated from
# proto/*.proto, not kept in git.
echo "Generating the gRPC files..."
uv run python create_grpc_files.py

# The CUDA ALVQ models need the digiagro extension. Without it (e.g. no CUDA
# Toolkit) the simulator still runs, it just hides those models.
echo "Building the digiagro CUDA extension..."
if ! bash ./third_party/rug/build.sh; then
    echo "WARNING: building digiagro failed; the CUDA ALVQ models will be unavailable."
    echo "See third_party/rug/README.md for the requirements."
fi

echo
echo "Setup complete. The virtual environment is at $ROOT_DIR/.venv"
echo "Start the simulator with: ./start_simulator.sh"
