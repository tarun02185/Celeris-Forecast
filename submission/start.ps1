$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
try {
    $uvCommand = Get-Command uv -ErrorAction SilentlyContinue
    if (-not $uvCommand) {
        $uvInstall = Join-Path $env:USERPROFILE '.local\bin\uv.exe'
        if (-not (Test-Path -LiteralPath $uvInstall)) {
            Write-Host 'Installing uv to download Python 3.12 and the locked dependencies...'
            $installer = Invoke-RestMethod -Uri 'https://astral.sh/uv/install.ps1'
            Invoke-Expression $installer
        }
        $uvExecutable = $uvInstall
    } else { $uvExecutable = $uvCommand.Source }
    & $uvExecutable sync --frozen --no-dev --python 3.12
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check your internet connection and retry.' }
    & $uvExecutable run --frozen --no-dev python -m celeris.submission verify
    if ($LASTEXITCODE -ne 0) { throw 'Submission verification failed. Extract the ZIP again into a new folder.' }
    Write-Host 'Opening http://127.0.0.1:8000/overview. Press Ctrl+C here to stop.'
    & $uvExecutable run --frozen --no-dev python -m celeris.submission serve --open-browser
    if ($LASTEXITCODE -ne 0) { throw 'The server could not start. Check whether port 8000 is already in use.' }
} catch {
    Write-Host $_ -ForegroundColor Red
    exit 1
}
