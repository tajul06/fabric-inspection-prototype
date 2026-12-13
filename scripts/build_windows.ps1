$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
Push-Location $RootDir

try {
    $PyInstaller = if (Test-Path ".venv\Scripts\pyinstaller.exe") {
        ".venv\Scripts\pyinstaller.exe"
    } else {
        "pyinstaller"
    }

    & $PyInstaller FabricQC.spec --noconfirm --clean
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $DistDir = Join-Path $RootDir "dist\FabricQC"

    foreach ($RelPath in @("models\onnx", "models\banks", "models\support", "samples")) {
        $Src = Join-Path $RootDir $RelPath
        if (Test-Path $Src) {
            $Dst = Join-Path $DistDir $RelPath
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Dst) | Out-Null
            Copy-Item -Path $Src -Destination $Dst -Recurse -Force
        }
    }

    New-Item -ItemType Directory -Force -Path (Join-Path $DistDir "processed") | Out-Null

    $ArchivePath = Join-Path $RootDir "dist\FabricQC-win64.zip"
    if (Test-Path $ArchivePath) { Remove-Item $ArchivePath -Force }
    Compress-Archive -Path $DistDir -DestinationPath $ArchivePath -Force

    Write-Host "Windows bundle created: $ArchivePath"
} finally {
    Pop-Location
}
