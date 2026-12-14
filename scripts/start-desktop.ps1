param(
    [Parameter(Mandatory)]
    [string]$VtuberHostPath,

    [uri]$AppUrl = 'http://localhost:12393'
)

$ErrorActionPreference = 'Stop'
$hostRoot = (Resolve-Path -LiteralPath $VtuberHostPath).Path
$python = Join-Path $hostRoot '.venv\Scripts\python.exe'
$server = Join-Path $hostRoot 'run_server.py'
$desktop = Join-Path $hostRoot 'desktop-app'
$electron = Join-Path $desktop 'node_modules\electron\dist\electron.exe'

foreach ($requiredFile in @($python, $server, $electron, (Join-Path $desktop 'package.json'))) {
    if (!(Test-Path -LiteralPath $requiredFile -PathType Leaf)) {
        throw "Missing $requiredFile. Set up the Open-LLM-VTuber host and its desktop client first."
    }
}

function Test-HostReady {
    try {
        $response = Invoke-WebRequest -Uri $AppUrl -TimeoutSec 2 -UseBasicParsing
        return $response.StatusCode -eq 200
    } catch {
        return $false
    }
}

if (!(Test-HostReady)) {
    $logBase = Join-Path ([IO.Path]::GetTempPath()) "open-agent-vtuber-$PID"
    $serverProcess = Start-Process -FilePath $python -ArgumentList 'run_server.py' -WorkingDirectory $hostRoot `
        -WindowStyle Hidden -RedirectStandardOutput "$logBase.out.log" -RedirectStandardError "$logBase.err.log" -PassThru
    $deadline = [DateTime]::UtcNow.AddMinutes(2)
    while (!(Test-HostReady)) {
        if ($serverProcess.HasExited -or [DateTime]::UtcNow -gt $deadline) {
            throw "The VTuber host did not become ready. See $logBase.out.log and $logBase.err.log."
        }
        Start-Sleep -Seconds 1
    }
    Write-Output "Started the VTuber host at $AppUrl (PID $($serverProcess.Id))."
}

Start-Process -FilePath $electron -ArgumentList '.' -WorkingDirectory $desktop
