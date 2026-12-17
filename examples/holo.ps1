# Windows launcher for WSL2 Holo inference, its visual gateway and shared CPU ASR.
[CmdletBinding()]
param(
    [ValidateSet("Status", "Start", "Stop", "Virtual")][string]$Action = "Status",
    [string]$Python = ".openskydive\b-venv\Scripts\python.exe"
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$state = Join-Path $root ".openskydive\continuous"
$engine = @("--distribution", "Ubuntu", "--exec", "bash", "examples/serve_holo_vllm.sh")
$gateway = Join-Path $PSScriptRoot "continuous.ps1"

function Test-HoloReady {
    try {
        $models = Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/models" -TimeoutSec 3 -MaximumRedirection 0
        return "holo-3.1-4b" -in $models.data.id
    } catch {
        return $false
    }
}

function Start-HoloEngine {
    $status = & wsl.exe @engine --status
    if ($LASTEXITCODE -ne 0) { throw "Cannot check Holo in WSL Ubuntu." }
    if ($status -notmatch "^Holo vLLM running") {
        $listeners = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
        if (($listeners | Where-Object Port -EQ 8000) -or (Test-HoloReady)) {
            throw "Port 8000 is already in use outside this launcher."
        }
        if ($listeners | Where-Object Port -EQ 17880) {
            throw "Stop the other local GPU worker on 17880 before starting Holo."
        }
        New-Item -ItemType Directory -Force -Path $state | Out-Null
        $process = Start-Process -FilePath wsl.exe -ArgumentList $engine -WorkingDirectory $root `
            -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $state "engine.out.log") `
            -RedirectStandardError (Join-Path $state "engine.err.log")
    }
    $deadline = (Get-Date).AddMinutes(6)
    do {
        if ($process -and $process.HasExited) { throw "vLLM exited. Check $state\engine.err.log" }
        if (Test-HoloReady) { return }
        Start-Sleep -Seconds 1
    } while ((Get-Date) -lt $deadline)
    throw "Holo is not ready. Check $state\engine.err.log"
}

function Start-HoloVirtual {
    $client = Join-Path $root ".openskydive\test-client-holo"
    $file = Join-Path $client "config.json"
    if (!(Test-Path -LiteralPath $file)) {
        New-Item -ItemType Directory -Force -Path $client | Out-Null
        $settings = @{
            gateway_url = "ws://127.0.0.1:17884/gateway/v1/ws"
            gateway_profile = "continuous"
            realtime = $true
            policy = "guide"
            voice_input = "stream"
            stt_base_url = "http://127.0.0.1:17881"
            voice_auto_send = $false
            vision_only = $true
            local_fast_commands = $false
            memory_enabled = $false
            monitor = "off"
            fps = 4
        }
        [System.IO.File]::WriteAllText($file, ($settings | ConvertTo-Json), [System.Text.UTF8Encoding]::new($false))
    }
    $env:OPENSKYDIVE_HOME = $client
    $env:OPENSKYDIVE_PYTHON = (Resolve-Path -LiteralPath $Python).Path
    $env:OPENSKYDIVE_DAEMON_HOST = "127.0.0.1"
    $env:OPENSKYDIVE_DAEMON_PORT = "17885"
    $env:OPENSKYDIVE_AUTO_SPAWN = "1"
    $env:OPENSKYDIVE_GATEWAY_TOKEN = $null
    $env:OPENSKYDIVE_GATEWAY_URL = $null
    $env:OPENSKYDIVE_PROVIDER = $null
    $env:VITE_DEV_SERVER_URL = $null
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    $env:PYTHONUTF8 = "1"
    & npm.cmd --prefix desktop run start:virtual
    if ($LASTEXITCODE -ne 0) { throw "Virtual desktop failed to start." }
}

$restore = @{}
Push-Location -LiteralPath $root
try {
    foreach ($key in @("OPENSKYDIVE_HOME", "OPENSKYDIVE_PYTHON", "OPENSKYDIVE_DAEMON_HOST",
        "OPENSKYDIVE_DAEMON_PORT", "OPENSKYDIVE_AUTO_SPAWN", "OPENSKYDIVE_GATEWAY_TOKEN",
        "OPENSKYDIVE_GATEWAY_URL", "OPENSKYDIVE_PROVIDER", "VITE_DEV_SERVER_URL",
        "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "PYTHONUTF8", "OMP_NUM_THREADS", "MKL_NUM_THREADS")) {
        $restore[$key] = [Environment]::GetEnvironmentVariable($key)
    }
    if ($Action -eq "Virtual") {
        Start-HoloVirtual
    } elseif ($Action -eq "Stop") {
        & $gateway -Action Stop -Service Vllm -Python $Python
        & wsl.exe @engine --stop
        if ($LASTEXITCODE -ne 0) { throw "Could not stop the managed WSL engine." }
        Write-Output "Shared ASR is unchanged. Stop it separately when unused."
    } else {
        if ($Action -eq "Start") {
            $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "6"
            Start-HoloEngine
        }
        & wsl.exe @engine --status
        if ($LASTEXITCODE -ne 0) { throw "Could not check the managed WSL engine." }
        Write-Output "Holo model ready on 8000 = $(Test-HoloReady)"
        & $gateway -Action $Action -Service Vllm -Python $Python
        & $gateway -Action $Action -Service Asr -Python $Python
    }
} finally {
    foreach ($key in $restore.Keys) { [Environment]::SetEnvironmentVariable($key, $restore[$key]) }
    Pop-Location
}
