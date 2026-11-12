<#
.SYNOPSIS
    Windows counterpart to start_simulator.sh.

    Starts every simulator process (DatasetProvider, Device, Analyzer,
    Controller, then the client GUI), waits for each backend to actually be
    listening on its port before starting the next one, and fails loudly
    (with that process's own output) instead of silently continuing if
    something crashes during startup -- for example an invalid dataset/model
    path in a config.yaml.

    Every process's raw stdout/stderr is streamed live to this console and
    captured under logs\startup\ in addition to each component's own logs\
    directory (which only contains messages that went through the app's
    logger, not uncaught startup exceptions).

.NOTES
    If Windows refuses to run this script ("running scripts is disabled on
    this system"), either run it as:
        powershell -ExecutionPolicy Bypass -File start_simulator.ps1
    or allow local scripts once with:
        Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
#>

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

$PidFile = Join-Path $RootDir ".services.pid"
$StartupLogDir = Join-Path $RootDir "logs\startup"
New-Item -ItemType Directory -Force -Path $StartupLogDir | Out-Null
Remove-Item -Force -ErrorAction SilentlyContinue $PidFile

$PythonExe = Join-Path $RootDir ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    Write-Host "FATAL: $PythonExe does not exist." -ForegroundColor Red
    Write-Host "Create the virtualenv first (e.g. 'uv sync')."
    exit 1
}

# Kill any leftover simulator processes from a previous run that .services.pid
# doesn't know about -- for example ones started manually rather than through
# this script, or left behind after a crash. Windows doesn't expose a
# process's current working directory the way Linux's /proc does, so this is
# targeted instead by requiring BOTH: the process's executable is exactly
# this repo's own venv python.exe, AND its command line runs
# server.py/main.py -- unrelated python processes elsewhere on the machine
# (even a different repo's venv) are left alone.
$ResolvedPythonExe = (Resolve-Path $PythonExe).Path
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue |
    Where-Object {
        $_.ExecutablePath -and
        ((Resolve-Path $_.ExecutablePath -ErrorAction SilentlyContinue).Path -eq $ResolvedPythonExe) -and
        ($_.CommandLine -match 'server\.py' -or $_.CommandLine -match 'main\.py')
    } |
    ForEach-Object {
        Write-Host "Killing stale process from a previous run (pid $($_.ProcessId)): $($_.CommandLine)"
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }

# The gRPC files are generated from proto\*.proto (not kept in git). Generate
# them when they are missing or older than a .proto file, e.g. after a pull.
& $PythonExe (Join-Path $RootDir "create_grpc_files.py") --if-needed
if ($LASTEXITCODE -ne 0) {
    Write-Host "FATAL: generating the gRPC files failed (see above)." -ForegroundColor Red
    exit 1
}

# Ports, kept in sync with elements/ports.py.
$Ports = @{
    datasetprovider = 6669
    device           = 6666
    controller       = 6667
    analyzer         = 6668
}

$StartedProcesses = New-Object 'System.Collections.Generic.List[System.Diagnostics.Process]'

function Stop-StartedProcesses {
    foreach ($p in $StartedProcesses) {
        try {
            if (-not $p.HasExited) {
                Write-Host "Stopping already-started process: $($p.Id)"
                Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
            }
        } catch {}
    }
}

# Wait for a TCP port on localhost to accept connections, bailing out early if
# the process itself already died.
function Wait-ForPort {
    param(
        [int]$Port,
        [System.Diagnostics.Process]$Process,
        [int]$TimeoutSeconds = 60
    )

    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)

    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) {
            return $false
        }

        $client = New-Object System.Net.Sockets.TcpClient
        try {
            $async = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
            if ($async.AsyncWaitHandle.WaitOne(500) -and $client.Connected) {
                return $true
            }
        } catch {
        } finally {
            $client.Close()
        }
    }

    return $false
}

# Start one process (a backend server, or the client), stream its output live
# (prefixed) to the console and to a startup log file, and wait until it's
# either accepting connections on $Port (backends) or just still alive after a
# couple of seconds (client, which has no port to poll) before returning.
function Start-SimulatorProcess {
    param(
        [string]$Name,
        [string]$WorkDir,
        [string]$ScriptName,
        [System.Nullable[int]]$Port
    )

    Write-Host "Starting $Name..."

    $logFile = Join-Path $StartupLogDir "$Name.log"
    Remove-Item -Force -ErrorAction SilentlyContinue $logFile

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $PythonExe
    $psi.Arguments = $ScriptName
    $psi.WorkingDirectory = $WorkDir
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    # Make sure python's output reaches us immediately instead of sitting in a
    # buffer because it's no longer attached to a real console.
    $psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1"
    $psi.EnvironmentVariables["PYTHONPATH"] = $RootDir

    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $psi

    $messageData = [PSCustomObject]@{ Name = $Name; LogFile = $logFile }
    $printAndLog = {
        if ($null -ne $EventArgs.Data) {
            $line = "[$($Event.MessageData.Name)] $($EventArgs.Data)"
            Write-Host $line
            Add-Content -Path $Event.MessageData.LogFile -Value $line
        }
    }

    Register-ObjectEvent -InputObject $process -EventName OutputDataReceived -MessageData $messageData -Action $printAndLog | Out-Null
    Register-ObjectEvent -InputObject $process -EventName ErrorDataReceived -MessageData $messageData -Action $printAndLog | Out-Null

    $process.Start() | Out-Null
    $process.BeginOutputReadLine()
    $process.BeginErrorReadLine()

    $StartedProcesses.Add($process)
    Add-Content -Path $PidFile -Value $process.Id

    if ($Port) {
        $ok = Wait-ForPort -Port $Port -Process $process -TimeoutSeconds 60
    } else {
        Start-Sleep -Seconds 2
        $ok = -not $process.HasExited
    }

    if ($ok) {
        if ($Port) {
            Write-Host "$Name is up (pid $($process.Id), port $Port)."
        } else {
            Write-Host "$Name is up (pid $($process.Id))."
        }
        return
    }

    Write-Host ""
    Write-Host "===================================================================" -ForegroundColor Red
    if ($Port) {
        Write-Host " FAILED to start $Name -- it exited or never opened port $Port." -ForegroundColor Red
    } else {
        Write-Host " FAILED to start $Name -- it exited immediately." -ForegroundColor Red
    }
    Write-Host " Full output is in: $logFile"
    $componentLogs = Join-Path $WorkDir "logs"
    if (Test-Path $componentLogs) {
        Write-Host " That component's own logger output (if it got that far) is in:"
        Write-Host "   $componentLogs\"
    }
    Write-Host "===================================================================" -ForegroundColor Red
    Write-Host " Last lines of its output:"
    Get-Content -Path $logFile -Tail 30 -ErrorAction SilentlyContinue
    Write-Host "===================================================================" -ForegroundColor Red

    Stop-StartedProcesses
    exit 1
}

# Dependency order matters here: Device connects to DatasetProvider at
# startup, and Controller connects to both Device and Analyzer at startup
# (elements/client_base.py retries for up to 50s, but there's no point
# starting a component before what it depends on even has a chance to be up).
Start-SimulatorProcess -Name "datasetprovider" -WorkDir (Join-Path $RootDir "datasetprovider") -ScriptName "server.py" -Port $Ports.datasetprovider
Start-SimulatorProcess -Name "device" -WorkDir (Join-Path $RootDir "device") -ScriptName "server.py" -Port $Ports.device
Start-SimulatorProcess -Name "analyzer" -WorkDir (Join-Path $RootDir "analyzer") -ScriptName "server.py" -Port $Ports.analyzer
Start-SimulatorProcess -Name "controller" -WorkDir (Join-Path $RootDir "controller") -ScriptName "server.py" -Port $Ports.controller

Write-Host "All backend services are up. Starting client..."

Start-SimulatorProcess -Name "client" -WorkDir (Join-Path $RootDir "client") -ScriptName "main.py" -Port $null
$ClientProcess = $StartedProcesses[$StartedProcesses.Count - 1]

Write-Host "All services started. PIDs saved to $PidFile"
Write-Host "Live output is being written to $StartupLogDir\*.log"
Write-Host "Closing the simulator window stops all services."
Write-Host "Press Ctrl+C to stop watching (services keep running; use stop_simulator.ps1 to stop them)."

# Every child's stdout/stderr above is streamed back to us through pipes owned
# by *this* process (via Register-ObjectEvent). If this process exits now --
# which it does immediately once the script ends when launched non-interactively,
# e.g. via the `powershell -File start_simulator.ps1` form this script's own
# .NOTES recommends -- those pipes are torn down out from under any process
# still writing to them. The client in particular is still mid-startup
# (importing PyQt6/pygame/torch) at this point, and its next write to a
# severed pipe kills it silently with no output at all. So instead of
# returning immediately (like start_simulator.sh does, where each redirected
# child is backed by its own persistent `tee` subprocess instead of pipes
# owned by the launcher), stay alive here to keep those pipes open for the
# simulator's lifetime.
$ReportedExits = New-Object 'System.Collections.Generic.HashSet[int]'
while ($true) {
    Start-Sleep -Seconds 2

    # Closing the GUI (or the GUI crashing) stops the backends too, the same
    # way stop_simulator.ps1 does, so no simulator processes are left running.
    if ($ClientProcess.HasExited) {
        Write-Host "The simulator window was closed, stopping all services..."
        & (Join-Path $RootDir "stop_simulator.ps1")
        exit 0
    }

    # A backend that dies is reported once; watching continues so closing the
    # window still stops everything else.
    foreach ($p in $StartedProcesses) {
        if ($p.HasExited -and -not $ReportedExits.Contains($p.Id)) {
            $ReportedExits.Add($p.Id) | Out-Null
            Write-Host ""
            Write-Host "===================================================================" -ForegroundColor Red
            Write-Host " A service exited unexpectedly (pid $($p.Id))." -ForegroundColor Red
            Write-Host " Check its log under $StartupLogDir\ for details."
            Write-Host "===================================================================" -ForegroundColor Red
        }
    }
}
