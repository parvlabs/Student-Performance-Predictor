# One-command launcher for FastAPI backend + Next.js Corbel frontend
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..."
$apiProc = Start-Process -FilePath "$root\venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $root -PassThru -NoNewWindow

Write-Host "Starting Next.js frontend on http://localhost:3000 ..."
$uiProc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "start", "--", "-p", "3000" `
    -WorkingDirectory "$root\frontend" -PassThru -NoNewWindow

Start-Sleep -Seconds 3
Start-Process "http://localhost:3000"
Write-Host "Both servers are running. Press Ctrl+C or close this window to stop."

try {
    Wait-Process -Id $apiProc.Id, $uiProc.Id
} finally {
    if ($apiProc -and !$apiProc.HasExited) { Stop-Process -Id $apiProc.Id -Force }
    if ($uiProc -and !$uiProc.HasExited) { Stop-Process -Id $uiProc.Id -Force }
}
