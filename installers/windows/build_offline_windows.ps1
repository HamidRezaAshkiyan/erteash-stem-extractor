#Requires -Version 7.0
<#
.SYNOPSIS
    Builds the 100% Offline Windows Installer (without AI models) for Erteash Stem Extractor.
.DESCRIPTION
    Stages a relocatable Python 3.12 runtime (via uv's python-build-standalone), installs CPU PyTorch,
    audio-separator, pywebview, and erteash-stem-extractor, bundles portable ffmpeg/ffprobe and
    audio-separator's download_checks.json (zero model weights), smoke-tests the staged runtime
    offline, and compiles dist\Erteash-Stem-Extractor-Windows-Offline-Setup.exe via Inno Setup.
#>

[CmdletBinding()]
param(
    [switch]$SkipInnoSetup
)

$ErrorActionPreference = "Stop"

$RootDir    = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$DistDir    = Join-Path $RootDir "dist"
$StagingDir = if ($env:GITHUB_WORKSPACE) { "C:\erteash_stg" } else { Join-Path $DistDir "w_stg" }
$RuntimeDir = Join-Path $StagingDir "runtime"
$BinDir     = Join-Path $StagingDir "bin"
$AppDir     = Join-Path $StagingDir "app"
$OfflineMod = Join-Path $StagingDir "offline\models"
$UvPyDir    = Join-Path $env:TEMP "erteash-uv-python"

Write-Host "==> Cleaning previous Windows offline staging directory..."
if (Test-Path $StagingDir) { Remove-Item -Recurse -Force $StagingDir }
if (Test-Path $UvPyDir)    { Remove-Item -Recurse -Force $UvPyDir }
New-Item -ItemType Directory -Force -Path $BinDir, $AppDir, $OfflineMod | Out-Null

# 1. Ensure uv is available
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd) {
    Write-Host "==> Installing uv..."
    $env:UV_INSTALL_DIR = Join-Path $env:TEMP "erteash-uv-bin"
    New-Item -ItemType Directory -Force -Path $env:UV_INSTALL_DIR | Out-Null
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $env:PATH = "$($env:UV_INSTALL_DIR);$env:PATH"
    $uvCmd = Get-Command uv -ErrorAction Stop
}
$uvExe = $uvCmd.Source

# 2. Install relocatable standalone Python 3.12
Write-Host "==> Downloading relocatable standalone Python 3.12..."
& $uvExe python install 3.12 --install-dir $UvPyDir
if ($LASTEXITCODE -ne 0) { throw "uv python install 3.12 failed with exit code $LASTEXITCODE" }

$pyExeFound = Get-ChildItem -Path $UvPyDir -Recurse -Filter "python.exe" | Select-Object -First 1
if (-not $pyExeFound) { throw "Could not locate python.exe inside $UvPyDir" }
$pyRoot = $pyExeFound.Directory.FullName

Write-Host "==> Copying relocatable Python runtime from $pyRoot to $RuntimeDir..."
Copy-Item -Path $pyRoot -Destination $RuntimeDir -Recurse -Force
Get-ChildItem -Path $RuntimeDir -Recurse -Filter "EXTERNALLY-MANAGED" -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
$RuntimePython = Join-Path $RuntimeDir "python.exe"

# 3. Copy lightweight application source
Write-Host "==> Copying application source..."
Copy-Item -Path (Join-Path $RootDir "pyproject.toml"), (Join-Path $RootDir "README.md") -Destination $AppDir -Force
Copy-Item -Path (Join-Path $RootDir "src") -Destination (Join-Path $AppDir "src") -Recurse -Force

# 4. Install CPU PyTorch + package + desktop dependencies into the relocatable runtime
Write-Host "==> Installing CPU PyTorch & torchaudio..."
& $uvExe pip install --system --break-system-packages --python $RuntimePython --no-cache `
    "torch>=2.2.0" "torchaudio>=2.2.0" `
    --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw "PyTorch CPU installation failed with exit code $LASTEXITCODE" }

Write-Host "==> Installing erteash-stem-extractor[desktop]..."
& $uvExe pip install --system --break-system-packages --python $RuntimePython --no-cache "$($RootDir)[desktop]"
if ($LASTEXITCODE -ne 0) { throw "erteash-stem-extractor installation failed with exit code $LASTEXITCODE" }

# 5. Bundle portable FFmpeg & FFprobe
Write-Host "==> Downloading portable FFmpeg & FFprobe..."
$ffZip = Join-Path $env:TEMP "erteash-ffmpeg-offline.zip"
$ffExt = Join-Path $env:TEMP "erteash-ffmpeg-offline-extract"
Invoke-WebRequest -Uri "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile $ffZip
if (Test-Path $ffExt) { Remove-Item -Recurse -Force $ffExt }
Expand-Archive -Path $ffZip -DestinationPath $ffExt -Force
Get-ChildItem -Path $ffExt -Recurse -Include "ffmpeg.exe", "ffprobe.exe" | Copy-Item -Destination $BinDir -Force
Remove-Item -Force $ffZip
Remove-Item -Recurse -Force $ffExt

if (-not (Test-Path (Join-Path $BinDir "ffmpeg.exe")) -or -not (Test-Path (Join-Path $BinDir "ffprobe.exe"))) {
    throw "ffmpeg.exe or ffprobe.exe missing after extraction!"
}

# 6. Pre-seed audio-separator's download_checks.json (~28 KB, ZERO model weights) for 100% offline model loading
Write-Host "==> Seeding audio-separator model registry JSON (zero model weights)..."
$origPathForSeed = $env:PATH
try {
    $env:PATH = "$BinDir;$env:PATH"
    & $RuntimePython -c "import logging; from audio_separator.separator import Separator; Separator(log_level=logging.WARNING, model_file_dir=r'$OfflineMod', output_dir=r'$OfflineMod').list_supported_model_files()"
    if ($LASTEXITCODE -ne 0) { throw "Failed to seed download_checks.json" }
} finally {
    $env:PATH = $origPathForSeed
}

# 7. Prune non-essential caches/tests inside runtime to keep installer compact
Write-Host "==> Pruning __pycache__ and test directories inside staged runtime..."
Get-ChildItem -Path $RuntimeDir -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem -Path $AppDir -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
$pruneDirs = @(
    (Join-Path $RuntimeDir "Lib\test"),
    (Join-Path $RuntimeDir "Lib\site-packages\torch\test"),
    (Join-Path $RuntimeDir "Lib\site-packages\torch\include")
)
foreach ($d in $pruneDirs) {
    if (Test-Path $d) { Remove-Item -Recurse -Force $d -ErrorAction SilentlyContinue }
}
# Prune deeply nested third-party license trees inside *.dist-info to avoid Windows 260-char MAX_PATH limits in Inno Setup
Get-ChildItem -Path (Join-Path $RuntimeDir "Lib\site-packages") -Directory -Filter "*.dist-info" -ErrorAction SilentlyContinue | ForEach-Object {
    $tp = Join-Path $_.FullName "licenses\third_party"
    if (Test-Path $tp) { Remove-Item -Recurse -Force $tp -ErrorAction SilentlyContinue }
}

# 8. Smoke-test the staged runtime in strict offline mode
Write-Host "==> Smoke-testing staged offline runtime (ERTEASH_OFFLINE=1)..."
$origPath    = $env:PATH
$origOffline = $env:ERTEASH_OFFLINE
$origModDir  = $env:ERTEASH_MODEL_DIR
try {
    $env:PATH = "$BinDir;$env:PATH"
    $env:ERTEASH_OFFLINE = "1"
    $env:ERTEASH_MODEL_DIR = $OfflineMod
    & $RuntimePython -m erteash_stems doctor
    if ($LASTEXITCODE -ne 0) { throw "Offline smoke test (doctor) failed with exit code $LASTEXITCODE" }
    & $RuntimePython -m erteash_stems models
    if ($LASTEXITCODE -ne 0) { throw "Offline smoke test (models) failed with exit code $LASTEXITCODE" }
} finally {
    $env:PATH = $origPath
    $env:ERTEASH_OFFLINE = $origOffline
    $env:ERTEASH_MODEL_DIR = $origModDir
}

if ($SkipInnoSetup) {
    Write-Host "==> Staging complete (SkipInnoSetup set): $StagingDir"
    exit 0
}

# 9. Compile Inno Setup Offline Installer
$iscc = "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
if (-not (Test-Path $iscc)) {
    Write-Host "==> Installing Inno Setup 6 via Chocolatey..."
    choco install innosetup -y --no-progress
}

Write-Host "==> Compiling Erteash-Stem-Extractor-Windows-Offline-Setup.exe..."
& $iscc "/DStagingDir=$StagingDir" (Join-Path $PSScriptRoot "Erteash-Stem-Extractor-Offline.iss")
if ($LASTEXITCODE -ne 0) { throw "ISCC failed with exit code $LASTEXITCODE" }

$OutExe = Join-Path $DistDir "Erteash-Stem-Extractor-Windows-Offline-Setup.exe"
$SizeBytes = (Get-Item $OutExe).Length
$SizeMB = [math]::Round($SizeBytes / 1MB, 1)
Write-Host "==> Done! Built $OutExe ($SizeMB MB)"

if ($SizeBytes -ge 2GB) {
    throw "Offline installer ($SizeMB MB) exceeds GitHub Releases 2 GiB per-asset limit!"
}
