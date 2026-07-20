<#
.SYNOPSIS
    Runs the standalone fraud_demo API locally.
.DESCRIPTION
    Creates (or reuses) a local virtual environment, installs the demo
    dependencies, and starts the self-contained FastAPI demo app on
    http://127.0.0.1:8000.

    This script never contacts any private deployment. It only runs the
    fully synthetic, self-contained demo defined under src/fraud_demo/
    (DemoFraudEngine) -- see docs/security-boundary.md.
#>

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

& ".venv\Scripts\Activate.ps1"

pip install -q -r requirements-demo.txt

$env:PYTHONPATH = Join-Path $RepoRoot "src"

Write-Host ""
Write-Host "Starting the standalone fraud_demo API on http://127.0.0.1:8000"
Write-Host "Demo mode only -- no private system is involved. Press Ctrl+C to stop."
Write-Host ""

uvicorn fraud_demo.api:app --app-dir src --host 127.0.0.1 --port 8000
