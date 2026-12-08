param(
    [int]$ApiPort = 8000,
    [int]$UiPort = 5173,
    [switch]$Dev
)
$ErrorActionPreference = 'Stop'
if ($ApiPort -lt 1024 -or $ApiPort -gt 65535) { throw 'ApiPort must be between 1024 and 65535.' }
if ($UiPort -lt 1024 -or $UiPort -gt 65535) { throw 'UiPort must be between 1024 and 65535.' }
Set-Location -LiteralPath $PSScriptRoot

function Test-Native([string]$Exe, [string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'
    try {
        & $Exe @Arguments 2>&1 | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

$checkApi = "import numpy, pandas, scipy, sklearn, xgboost, joblib, fastapi, uvicorn, python_multipart"
$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$pythonExe = $null

if ((Test-Path -LiteralPath $venvPython) -and (Test-Native $venvPython @('-c', $checkApi))) {
    $pythonExe = $venvPython
} elseif (Test-Native 'python' @('-c', $checkApi)) {
    $pythonExe = 'python'
} else {
    & (Join-Path $PSScriptRoot 'run_demo.ps1') -SetupOnly
    $pythonExe = if (Test-Path -LiteralPath $venvPython) { $venvPython } else { 'python' }
    & $pythonExe -m pip install -r (Join-Path $PSScriptRoot 'web\api\requirements.txt')
}

if ($Dev) {
    Write-Host "Che do Dev: khoi dong FastAPI (--reload) tai http://127.0.0.1:$ApiPort va Vite tai http://127.0.0.1:$UiPort ..."
    $apiProc = Start-Process -FilePath $pythonExe -ArgumentList @('-m', 'uvicorn', 'web.api.main:app', '--host', '127.0.0.1', '--port', "$ApiPort", '--reload') -PassThru
    try {
        Push-Location (Join-Path $PSScriptRoot 'web\ui')
        & npm.cmd run dev -- --port $UiPort
    } finally {
        Pop-Location
        if ($apiProc -and -not $apiProc.HasExited) { Stop-Process -Id $apiProc.Id -Force }
    }
} else {
    Write-Host "Dang khoi dong Web App FedMML ESI 1-5 (FastAPI + React) tai http://127.0.0.1:$ApiPort ..."
    & $pythonExe -m uvicorn web.api.main:app --host 127.0.0.1 --port $ApiPort
}
