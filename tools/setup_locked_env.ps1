param(
    [string]$PythonExe = "python",
    [switch]$SkipVerify
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root

$venvPython = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    Write-Host "Creating locked virtual environment (.venv) with $PythonExe ..."
    & $PythonExe -m venv (Join-Path $Root ".venv")
}

Write-Host "Installing synchronized locked dependencies from requirements-lock.txt ..."
& $venvPython -m pip install -r (Join-Path $Root "requirements-lock.txt")

if (-not $SkipVerify) {
    $logPath = Join-Path $Root "outputs\locked_env_verification_log.txt"
    Write-Host "Running verify_project.py and pytest, logging to $logPath ..."
    $out1 = & $venvPython -X utf8 tools/download_and_verify_data.py 2>&1
    $out2 = & $venvPython -X utf8 tools/verify_project.py 2>&1
    $out3 = & $venvPython -m pytest tests web/api/tests -v 2>&1
    @("=== download_and_verify_data ===", $out1, "", "=== verify_project ===", $out2, "", "=== pytest ===", $out3) |
        Out-File -FilePath $logPath -Encoding utf8
    Write-Host "Verification complete. Log saved to $logPath"
}
