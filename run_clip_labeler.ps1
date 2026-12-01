$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$launcher = Join-Path $repoRoot 'run_app.ps1'

if (-not (Test-Path -LiteralPath $launcher -PathType Leaf)) {
    [Console]::Error.WriteLine("Clip Labeler compatibility launcher cannot find '$launcher'.")
    exit 2
}

& $launcher @args
exit $LASTEXITCODE
