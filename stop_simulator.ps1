<#
.SYNOPSIS
    Windows counterpart to stop_simulator.sh.

    Stops every process started by start_simulator.ps1, using the PID file it
    wrote (.services.pid). Child processes of each PID are stopped first,
    mirroring stop_simulator.sh's `pkill -P` + `kill -9` on Linux.

.NOTES
    If Windows refuses to run this script, see the .NOTES in start_simulator.ps1.
#>

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PidFile = Join-Path $RootDir ".services.pid"

if (-not (Test-Path $PidFile)) {
    Write-Host "No .services.pid file found."
    exit 1
}

Write-Host "Stopping background processes..."

Get-Content $PidFile | ForEach-Object {
    $targetId = $_.Trim()
    if ([string]::IsNullOrWhiteSpace($targetId)) {
        return
    }

    $targetId = [int]$targetId

    if (-not (Get-Process -Id $targetId -ErrorAction SilentlyContinue)) {
        return
    }

    # Kill child processes spawned by this PID first (e.g. child threads/
    # helper processes in main.py), same intent as `pkill -P` on Linux.
    Get-CimInstance Win32_Process -Filter "ParentProcessId = $targetId" -ErrorAction SilentlyContinue |
        ForEach-Object {
            try {
                Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
                Write-Host "Killed child PID $($_.ProcessId)"
            } catch {}
        }

    try {
        Stop-Process -Id $targetId -Force -ErrorAction SilentlyContinue
        Write-Host "Killed PID $targetId"
    } catch {}
}

Remove-Item -Force -ErrorAction SilentlyContinue $PidFile
Write-Host "All processes stopped."
