# Builds digiagro.pyd against the simulator's Python environment and installs it (plus the
# required NPP DLLs) to analyzer\models\architectures\alvq.
#
# Usage: .\build.ps1 [-Clean] [-Debug]
# Requires: the simulator's .venv (run setup_windows.ps1 first), CUDA Toolkit, Visual Studio (or
# Build Tools) with the "Desktop development with C++" workload, and CMake >= 3.24 (the one
# bundled with Visual Studio works). See README.md.
param(
    [switch]$Clean,
    [switch]$Debug
)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

# Runs a native command and throws if it fails. Tools like cmake may write progress to stderr,
# which Windows PowerShell turns into (fatal) error records when output is redirected, so rely
# on the exit code instead.
function Invoke-Native([string]$Name, [scriptblock]$Command) {
    $ErrorActionPreference = 'Continue'
    & $Command 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { throw "$Name failed (exit code $LASTEXITCODE)" }
}

$RootDir = Resolve-Path (Join-Path $PSScriptRoot '..\..')
$BuildDir = 'build'
$BuildType = if ($Debug) { 'Debug' } else { 'Release' }
$InstallDir = Join-Path $RootDir 'analyzer\models\architectures\alvq'

if ($Clean -and (Test-Path $BuildDir)) {
    Remove-Item -Recurse -Force $BuildDir
}

# The module is tied to the Python (and numpy) version it is built against, so build it
# against the simulator's own environment
$Python = Join-Path $RootDir '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
    throw "$Python not found. Run setup_windows.ps1 first."
}

# Enter a Visual Studio developer environment if cl.exe is not already available.
# This also puts the VS bundled cmake and ninja on PATH.
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    # VsDevCmd calls vswhere by name, so make sure it is on PATH
    $env:PATH = "$(Split-Path $vswhere);$env:PATH"
    if (-not (Test-Path $vswhere)) {
        throw 'Visual Studio not found. Install Visual Studio or Build Tools with the C++ workload.'
    }
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) {
        throw 'No Visual Studio installation with the C++ toolset (MSVC x64) found.'
    }
    Import-Module (Join-Path $vsPath 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
}

# Let CMake find nvcc through CUDA_PATH if it is not on PATH. Also read the machine-level
# variable, since shells started before the CUDA install don't have it yet.
$cudaPath = if ($env:CUDA_PATH) { $env:CUDA_PATH } else { [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine') }
if (-not (Get-Command nvcc.exe -ErrorAction SilentlyContinue) -and -not $env:CUDACXX) {
    if (-not $cudaPath) { throw 'CUDA Toolkit not found: nvcc.exe is not on PATH and CUDA_PATH is not set.' }
    $env:CUDA_PATH = $cudaPath
    $env:CUDACXX = Join-Path $cudaPath 'bin\nvcc.exe'
}

Invoke-Native 'numpy check' { & $Python -c 'import numpy' }

$cmakeArgs = @('-S', '.', '-B', $BuildDir, "-DCMAKE_BUILD_TYPE=$BuildType", "-DPython3_EXECUTABLE=$Python")
if ((Get-Command ninja.exe -ErrorAction SilentlyContinue) -and -not (Test-Path "$BuildDir\CMakeCache.txt")) {
    $cmakeArgs += @('-G', 'Ninja')
}

Invoke-Native 'CMake configure' { cmake @cmakeArgs }
Invoke-Native 'Build' { cmake --build $BuildDir --config $BuildType --parallel }
Invoke-Native 'Install' { cmake --install $BuildDir --config $BuildType --prefix $InstallDir }

Write-Host "Installed to $InstallDir"
