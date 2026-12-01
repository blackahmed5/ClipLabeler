$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $repoRoot '.venv_clip_labeler\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    [Console]::Error.WriteLine("Clip Labeler cannot start: dedicated environment was not found at '$python'. Create it with the manual commands in README.md.")
    exit 2
}

& $python -c "import PySide6"
if ($LASTEXITCODE -ne 0) {
    [Console]::Error.WriteLine("Clip Labeler cannot start: PySide6 is missing or cannot be imported from '$python'.")
    exit 3
}

$pushedLocation = $false
try {
    Push-Location -LiteralPath $repoRoot
    $pushedLocation = $true
    & $python -m clip_labeler.run_app @args
    $applicationExitCode = $LASTEXITCODE
    if ($applicationExitCode -ne 0) {
        [Console]::Error.WriteLine("Clip Labeler exited with code $applicationExitCode.")
    }
    exit $applicationExitCode
}
catch {
    [Console]::Error.WriteLine("Clip Labeler startup failed: $($_.Exception.Message)")
    exit 1
}
finally {
    if ($pushedLocation) {
        Pop-Location
    }
}
