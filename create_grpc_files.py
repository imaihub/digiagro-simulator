"""
Generate the gRPC/protobuf Python files from the .proto files in proto/.

The generated files (`*_pb2.py`, `*_pb2_grpc.py`, `*_pb2.pyi`) are not kept in
git. The setup scripts run this once, and the start scripts run it with
`--if-needed`, which only regenerates when a generated file is missing or
older than its .proto file (for example after pulling a change to a .proto).

Run it with the project's own Python, which has `grpcio-tools` installed:

    uv run python create_grpc_files.py
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Each service's .proto file, generated into proto/<service>/proto/.
SERVICES = ["device", "datasetprovider", "controller", "analyzer"]

# Every component gets a copy of all generated files in its own proto/ folder,
# so each one imports its own copy (`from proto import device_pb2`).
COMPONENTS = ["device", "controller", "analyzer", "datasetprovider", "client"]

SUFFIXES = ["_pb2.py", "_pb2_grpc.py", "_pb2.pyi"]


def generated_files() -> list[Path]:
    """Every file this script writes, in the shared and per-component folders."""
    files = []
    for service in SERVICES:
        for suffix in SUFFIXES:
            files.append(ROOT / "proto" / service / "proto" / f"{service}{suffix}")
            files.extend(ROOT / component / "proto" / f"{service}{suffix}" for component in COMPONENTS)
    return files


def is_up_to_date() -> bool:
    """True when every generated file exists and is newer than every .proto file."""
    newest_proto = max((ROOT / "proto" / f"{service}.proto").stat().st_mtime for service in SERVICES)
    return all(path.exists() and path.stat().st_mtime >= newest_proto for path in generated_files())


def generate() -> None:
    """Run protoc for each .proto file into proto/<service>/proto/."""
    for service in SERVICES:
        out_dir = ROOT / "proto" / service
        (out_dir / "proto").mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "grpc_tools.protoc", "-I=.",
            f"--python_out={out_dir}", f"--grpc_python_out={out_dir}", f"--pyi_out={out_dir}",
            f"proto/{service}.proto",
        ]
        print(f"> protoc proto/{service}.proto")
        subprocess.check_call(cmd, cwd=ROOT)


def distribute() -> None:
    """Copy every generated file into each component's own proto/ folder."""
    for component in COMPONENTS:
        target_dir = ROOT / component / "proto"
        target_dir.mkdir(parents=True, exist_ok=True)
        for service in SERVICES:
            for suffix in SUFFIXES:
                shutil.copy2(ROOT / "proto" / service / "proto" / f"{service}{suffix}", target_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--if-needed", action="store_true",
                        help="only regenerate when a generated file is missing or older than its .proto file")
    args = parser.parse_args()

    if args.if_needed and is_up_to_date():
        return

    try:
        import grpc_tools  # noqa: F401
    except ImportError:
        sys.exit(f"grpcio-tools is not installed for {sys.executable}. Run it with: uv run python {Path(__file__).name}")

    generate()
    distribute()
    print("gRPC files generated.")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
