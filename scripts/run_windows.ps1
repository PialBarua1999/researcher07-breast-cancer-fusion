# Exact Windows 11 PowerShell entry point: run from the project root.
# This script intentionally does not bypass the strict version check.
$ErrorActionPreference = 'Stop'
$py = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
if (-not (Test-Path $py)) {
    throw 'No local virtual environment. Create it with: py -3.15 -m venv .venv'
}
& $py -m researcher07 verify
if ($LASTEXITCODE -ne 0) { throw 'Strict environment check failed' }
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Automated tests failed' }
& $py -m researcher07 run-all --config 'configs/quick.yaml' --out 'outputs/quick'
if ($LASTEXITCODE -ne 0) { throw 'Research pipeline failed' }
Write-Host 'Synthetic engineering validation completed; not clinical validation.'
