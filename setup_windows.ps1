<#
.SYNOPSIS
    One-time setup for Windows: installs the uv Python package/project
    manager (if it isn't already installed) and creates the project's
    virtual environment (.venv) with every dependency from
    pyproject.toml/uv.lock.

    After this finishes, use start_simulator.ps1 to run the simulator.

.NOTES
    If Windows refuses to run this script ("running scripts is disabled on
    this system"), either run it as:
        powershell -ExecutionPolicy Bypass -File setup_windows.ps1
    or allow local scripts once with:
        Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
#>

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

$uvCommand = Get-Command uv -ErrorAction SilentlyContinue

if ($uvCommand) {
    Write-Host "uv is already installed: $(uv --version)"
} else {
    Write-Host "Installing uv..."
    powershell -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"

    # The installer updates PATH for future shells, but not this one.
    $uvInstallDir = Join-Path $env:USERPROFILE ".local\bin"
    $env:PATH = "$uvInstallDir;$env:PATH"

    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-Host "FATAL: uv was installed but is not on PATH in this session." -ForegroundColor Red
        Write-Host "Open a new PowerShell window and re-run this script."
        exit 1
    }
}

Write-Host "Creating the virtual environment and installing dependencies (this can take a while, especially for torch)..."
uv sync
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# The gRPC files the components use to talk to each other are generated from
# proto\*.proto, not kept in git.
Write-Host "Generating the gRPC files..."
uv run python create_grpc_files.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "FATAL: generating the gRPC files failed." -ForegroundColor Red
    exit 1
}

# The CUDA ALVQ models need the digiagro extension. Without it (e.g. no CUDA
# Toolkit) the simulator still runs, it just hides those models.
Write-Host "Building the digiagro CUDA extension..."
try {
    & (Join-Path $RootDir "third_party\rug\build.ps1")
} catch {
    Write-Host "WARNING: building digiagro failed; the CUDA ALVQ models will be unavailable: $_" -ForegroundColor Yellow
    Write-Host "See third_party\rug\README.md for the requirements."
}
Set-Location $RootDir

Write-Host ""
Write-Host "Setup complete. The virtual environment is at $RootDir\.venv"
Write-Host "Start the simulator with: .\start_simulator.ps1"
