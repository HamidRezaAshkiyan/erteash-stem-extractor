# Erteash Stem Extractor — Zero-Terminal Windows Bootstrapper & Launcher
# Supports BOTH:
#   1. Offline Installer (bundled portable runtime\python.exe + bin\ffmpeg.exe — zero network, instant launch)
#   2. Online Installer (auto-provisions uv, Python 3.12, FFmpeg, and CUDA/CPU PyTorch on first launch)
# Compatible with built-in Windows PowerShell 5.1 and PowerShell 7+.
$ErrorActionPreference = "Stop"

$ScriptDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$AppSource   = Join-Path $ScriptDir "app"
if (-not (Test-Path (Join-Path $AppSource "pyproject.toml"))) {
    $AppSource = Split-Path -Parent (Split-Path -Parent $ScriptDir)
}

$AppData       = Join-Path $env:LOCALAPPDATA "ErteashStemExtractor"
$BinDir        = Join-Path $AppData "bin"
$ModelsDir     = Join-Path $AppData "models"
$VenvDir       = Join-Path $AppData ".venv"
$LogFile       = Join-Path $AppData "launcher.log"
$OfflineDir    = Join-Path $ScriptDir "offline"
$BundledBin    = Join-Path $ScriptDir "bin"
$BundledPython = Join-Path $ScriptDir "runtime\python.exe"
$IsOfflinePkg  = Test-Path $BundledPython
$Port          = 8765
$Url           = "http://127.0.0.1:$Port"

New-Item -ItemType Directory -Force -Path $AppData, $BinDir, $ModelsDir | Out-Null

$pathParts = @()
if (Test-Path $BundledBin) { $pathParts += $BundledBin }
$pathParts += $BinDir
$pathParts += $env:PATH
$env:PATH = ($pathParts -join ";")
$env:ERTEASH_MODEL_DIR = $ModelsDir
$env:PYTHONUTF8 = "1"
if ($IsOfflinePkg -and [string]::IsNullOrWhiteSpace($env:ERTEASH_OFFLINE)) {
    $env:ERTEASH_OFFLINE = "1"
}

# Copy bundled offline ffmpeg / model registry / AI models if shipped with an Offline Installer
if (Test-Path (Join-Path $OfflineDir "bin")) {
    Get-ChildItem -Path (Join-Path $OfflineDir "bin") -File | ForEach-Object {
        $dst = Join-Path $BinDir $_.Name
        if (-not (Test-Path $dst)) { Copy-Item $_.FullName -Destination $dst -Force }
    }
}
if (Test-Path (Join-Path $OfflineDir "models")) {
    Get-ChildItem -Path (Join-Path $OfflineDir "models") -File | ForEach-Object {
        $dst = Join-Path $ModelsDir $_.Name
        if (-not (Test-Path $dst)) { Copy-Item $_.FullName -Destination $dst -Force }
    }
}

function Test-ServerAlive {
    try {
        $null = Invoke-RestMethod -Uri "$Url/api/info" -TimeoutSec 2
        return $true
    } catch {
        return $false
    }
}

# Prevent duplicate overlapping launches via named Mutex
$createdNew = $false
$mutex = New-Object System.Threading.Mutex($true, "Global\ErteashStemExtractorSetup", [ref]$createdNew)
if (-not $createdNew) {
    if (Test-ServerAlive) { Start-Process $Url }
    exit 0
}

# 1. If already running, open the Studio Web UI immediately
if (Test-ServerAlive) {
    Start-Process $Url
    exit 0
}

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

function Show-StatusWindow {
    param([string]$Title, [string]$InitialText)
    $form = New-Object System.Windows.Forms.Form
    $form.Text = $Title
    $form.Size = New-Object System.Drawing.Size(460, 150)
    $form.StartPosition = "CenterScreen"
    $form.FormBorderStyle = "FixedDialog"
    $form.MaximizeBox = $false
    $form.TopMost = $true
    $form.BackColor = [System.Drawing.Color]::FromArgb(18, 20, 34)
    $form.ForeColor = [System.Drawing.Color]::White

    $label = New-Object System.Windows.Forms.Label
    $label.Text = $InitialText
    $label.AutoSize = $false
    $label.Size = New-Object System.Drawing.Size(420, 50)
    $label.Location = New-Object System.Drawing.Point(20, 20)
    $label.Font = New-Object System.Drawing.Font("Segoe UI", 10)
    $form.Controls.Add($label)

    $bar = New-Object System.Windows.Forms.ProgressBar
    $bar.Style = "Marquee"
    $bar.MarqueeAnimationSpeed = 30
    $bar.Size = New-Object System.Drawing.Size(405, 20)
    $bar.Location = New-Object System.Drawing.Point(20, 80)
    $form.Controls.Add($bar)

    $form.Show()
    [System.Windows.Forms.Application]::DoEvents()
    return @{ Form = $form; Label = $label }
}

$ErteashExe = Join-Path $VenvDir "Scripts\erteash-stems.exe"

# 2. First-time automatic setup (ONLY for online installer when no bundled runtime is present)
if (-not $IsOfflinePkg -and -not (Test-Path $ErteashExe)) {
    $ui = Show-StatusWindow -Title "Erteash Stem Extractor — First-Time Setup" `
                            -InitialText "Setting up Erteash Stem Extractor (~2-5 minutes on first run)..."
    try {
        Start-Transcript -Path $LogFile -Append | Out-Null

        # Install standalone uv
        $uvExe = Join-Path $BinDir "uv.exe"
        if (-not (Test-Path $uvExe)) {
            $ui.Label.Text = "Downloading portable Python manager (uv)..."
            [System.Windows.Forms.Application]::DoEvents()
            $env:UV_INSTALL_DIR = $BinDir
            Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
        }

        # Install portable ffmpeg if not already available
        if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
            $ui.Label.Text = "Downloading portable FFmpeg..."
            [System.Windows.Forms.Application]::DoEvents()
            $ffZip = Join-Path $env:TEMP "erteash-ffmpeg.zip"
            $ffExtract = Join-Path $env:TEMP "erteash-ffmpeg-extract"
            Invoke-WebRequest -Uri "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile $ffZip
            if (Test-Path $ffExtract) { Remove-Item -Recurse -Force $ffExtract }
            Expand-Archive -Path $ffZip -DestinationPath $ffExtract -Force
            Get-ChildItem -Path $ffExtract -Recurse -Include "ffmpeg.exe","ffprobe.exe" | Copy-Item -Destination $BinDir -Force
            Remove-Item -Force $ffZip
            Remove-Item -Recurse -Force $ffExtract
        }

        # Create Python 3.12 venv via uv
        $ui.Label.Text = "Provisioning Python 3.12 environment..."
        [System.Windows.Forms.Application]::DoEvents()
        & $uvExe venv --python 3.12 $VenvDir

        $venvPython = Join-Path $VenvDir "Scripts\python.exe"

        # Auto-detect NVIDIA GPU for CUDA acceleration
        $hasNvidia = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
        if ($hasNvidia) {
            $ui.Label.Text = "NVIDIA GPU detected! Installing CUDA PyTorch & AI engine..."
            [System.Windows.Forms.Application]::DoEvents()
            & $uvExe pip install --python $venvPython --no-cache torch torchaudio --index-url https://download.pytorch.org/whl/cu124
        } else {
            $ui.Label.Text = "Installing PyTorch & BS-RoFormer AI engine..."
            [System.Windows.Forms.Application]::DoEvents()
        }

        try {
            & $uvExe pip install --python $venvPython --no-cache "$AppSource[desktop]"
        } catch {
            & $uvExe pip install --python $venvPython --no-cache $AppSource
        }

        if ($hasNvidia) {
            $ui.Label.Text = "Enabling NVIDIA GPU acceleration for ONNX models..."
            [System.Windows.Forms.Application]::DoEvents()
            try {
                & $uvExe pip uninstall --python $venvPython onnxruntime 2>$null
                & $uvExe pip install --python $venvPython --no-cache "onnxruntime-gpu>=1.18.0"
            } catch {}
        }

        Stop-Transcript | Out-Null
    } catch {
        try { Stop-Transcript | Out-Null } catch {}
        $ui.Form.Close()
        [System.Windows.Forms.MessageBox]::Show(
            "Setup failed: $($_.Exception.Message)`n`nLog saved at:`n$LogFile",
            "Erteash Stem Extractor — Setup Error",
            [System.Windows.Forms.MessageBoxButtons]::OK,
            [System.Windows.Forms.MessageBoxIcon]::Error
        ) | Out-Null
        exit 1
    }
    $ui.Form.Close()
}

# 3. Launch in Native Desktop Window if pywebview is available, else browser
Set-Location $AppData
$LaunchPython = if ($IsOfflinePkg) { $BundledPython } else { Join-Path $VenvDir "Scripts\python.exe" }
$hasWebview = $false
try {
    & $LaunchPython -c "import webview" 2>$null
    if ($LASTEXITCODE -eq 0) { $hasWebview = $true }
} catch {}

if ($IsOfflinePkg) {
    if ($hasWebview) {
        Start-Process -FilePath $BundledPython `
                      -ArgumentList "-m", "erteash_stems", "ui", "--host", "127.0.0.1", "--port", "$Port", "--native" `
                      -WorkingDirectory $AppData `
                      -WindowStyle Hidden
        exit 0
    }
    Start-Process -FilePath $BundledPython `
                  -ArgumentList "-m", "erteash_stems", "ui", "--host", "127.0.0.1", "--port", "$Port", "--no-open" `
                  -WorkingDirectory $AppData `
                  -WindowStyle Hidden
} else {
    if ($hasWebview) {
        Start-Process -FilePath $ErteashExe `
                      -ArgumentList "ui", "--host", "127.0.0.1", "--port", "$Port", "--native" `
                      -WorkingDirectory $AppData `
                      -WindowStyle Hidden
        exit 0
    }
    Start-Process -FilePath $ErteashExe `
                  -ArgumentList "ui", "--host", "127.0.0.1", "--port", "$Port", "--no-open" `
                  -WorkingDirectory $AppData `
                  -WindowStyle Hidden
}

# 4. Wait for server readiness and open browser
for ($i = 0; $i -lt 60; $i++) {
    if (Test-ServerAlive) {
        Start-Process $Url
        exit 0
    }
    Start-Sleep -Milliseconds 500
}

[System.Windows.Forms.MessageBox]::Show(
    "Erteash Stem Extractor could not start. Check log at:`n$LogFile",
    "Erteash Stem Extractor",
    [System.Windows.Forms.MessageBoxButtons]::OK,
    [System.Windows.Forms.MessageBoxIcon]::Error
) | Out-Null
exit 1
