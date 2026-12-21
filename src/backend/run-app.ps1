$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$python = Join-Path $projectRoot "src\.venv\Scripts\python.exe"
$backendRoot = Join-Path $projectRoot "src\backend"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment not found at $python. Create the project venv and install its dependencies first."
}

& $python -m uvicorn app.main:app --app-dir $backendRoot --host 127.0.0.1 --port 8000
