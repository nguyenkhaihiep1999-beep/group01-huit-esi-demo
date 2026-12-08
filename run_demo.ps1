param([int]$Port = 8501, [switch]$SetupOnly)
$ErrorActionPreference = 'Stop'
if ($Port -lt 1024 -or $Port -gt 65535) { throw 'Port must be between 1024 and 65535.' }
Set-Location -LiteralPath $PSScriptRoot

function Test-Native([string]$Exe, [string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'
    try {
        & $Exe @Arguments 2>&1 | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

$checkImports = "import numpy, pandas, scipy, sklearn, xgboost, joblib, streamlit; print('OK')"
$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$pythonExe = $null

if ((Test-Path -LiteralPath $venvPython) -and (Test-Native $venvPython @('-c', $checkImports))) {
    $pythonExe = $venvPython
} elseif (Test-Native 'python' @('-c', $checkImports)) {
    $pythonExe = 'python'
} else {
    $probe = 'import sys; sys.exit(0 if (3,9) <= sys.version_info[:2] <= (3,13) and sys.maxsize > 2**32 else 1)'
    $base = $null
    foreach ($cand in @('python', 'python3')) {
        if (Test-Native $cand @('-c', $probe)) { $base = $cand; break }
    }
    if (-not $base) {
        throw 'Can Python 3.9 - 3.13 (64-bit) trong PATH.'
    }
    if (-not (Test-Path -LiteralPath $venvPython)) {
        Write-Host 'Dang tao moi truong ao (.venv)...'
        & $base -m venv (Join-Path $PSScriptRoot '.venv')
    }
    Write-Host 'Dang cai thu vien can thiet...'
    & $venvPython -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
    $pythonExe = $venvPython
}

if ($SetupOnly) { return }
Write-Host "Mo giao dien Streamlit tai http://127.0.0.1:$Port (dung bang Ctrl+C)"
& $pythonExe -m streamlit run (Join-Path $PSScriptRoot 'demo\app.py') --server.address 127.0.0.1 --server.port $Port --server.headless true --browser.gatherUsageStats false
