#Requires -Version 7.0
<#
.SYNOPSIS
    Erteash Stem Extractor — Windows PowerShell 7 Setup Script (CUDA / DirectML / CPU).
.DESCRIPTION
    Creates an isolated Python 3.12 virtual environment, installs Erteash Stem Extractor,
    and automatically enables NVIDIA CUDA (PyTorch cu124 + onnxruntime-gpu) when an NVIDIA
    GPU is detected, or DirectML for AMD/Intel GPUs when -DirectML is specified.
.PARAMETER Gpu
    Force NVIDIA CUDA installation (PyTorch cu124 + onnxruntime-gpu).
.PARAMETER DirectML
    Install Windows DirectML GPU acceleration (for AMD / Intel GPUs).
.PARAMETER Cpu
    Force CPU-only installation (skip GPU auto-detection).
#>
[CmdletBinding()]
param(
    [switch]$Gpu,
    [switch]$DirectML,
    [switch]$Cpu
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

Write-Host "==> Erteash Stem Extractor Setup (Windows PowerShell 7)" -ForegroundColor Cyan

# 1. Check ffmpeg / ffprobe
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -or -not (Get-Command ffprobe -ErrorAction SilentlyContinue)) {
    Write-Error "ffmpeg and ffprobe are required on PATH. Install with: winget install Gyan.FFmpeg"
    exit 1
}

# 2. Locate Python 3.12 / 3.11 / 3.10
$PythonCmd = $null
foreach ($candidate in @("py -3.12", "py -3.11", "py -3.10", "python3.12", "python3.11", "python")) {
    try {
        $parts = $candidate -split " "
        $exe = $parts[0]
        $args = if ($parts.Length -gt 1) { $parts[1..($parts.Length - 1)] } else { @() }
        if (Get-Command $exe -ErrorAction SilentlyContinue) {
            $ver = & $exe @args -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
            if ($ver -in @("3.10", "3.11", "3.12")) {
                $PythonCmd = @{ Exe = $exe; Args = $args; Version = $ver }
                break
            }
        }
    } catch {}
}

if (-not $PythonCmd) {
    Write-Error "Python 3.10-3.12 is required (PyTorch/audio-separator wheels do not support 3.13+). Install with: winget install Python.Python.3.12"
    exit 1
}

Write-Host "==> Using Python $($PythonCmd.Version)" -ForegroundColor Green

# 3. Create isolated virtual environment
$VenvDir = Join-Path $RootDir ".venv"
if (-not (Test-Path $VenvDir)) {
    & $PythonCmd.Exe @($PythonCmd.Args) -m venv $VenvDir
}

$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"
$ErteashExe = Join-Path $VenvDir "Scripts\erteash-stems.exe"

& $VenvPython -m pip install --upgrade --no-cache-dir pip setuptools wheel

# 4. Install package + dev dependencies
& $VenvPip install --no-cache-dir -e ".[dev]"

# 5. GPU acceleration setup
$HasNvidia = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if (-not $Cpu) {
    if ($DirectML) {
        Write-Host "==> Installing DirectML GPU acceleration (AMD / Intel GPU)..." -ForegroundColor Yellow
        & $VenvPip uninstall -y onnxruntime 2>$null | Out-Null
        & $VenvPip install --no-cache-dir "torch-directml>=0.2.0" "onnxruntime-directml>=1.18.0"
    } elseif ($Gpu -or $HasNvidia) {
        Write-Host "==> NVIDIA GPU detected! Installing CUDA PyTorch (cu124) & onnxruntime-gpu..." -ForegroundColor Green
        & $VenvPip install --no-cache-dir --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu124
        & $VenvPip uninstall -y onnxruntime 2>$null | Out-Null
        & $VenvPip install --no-cache-dir "onnxruntime-gpu>=1.18.0"
    } else {
        Write-Host "==> No NVIDIA GPU detected. Running in CPU mode (pass -DirectML for AMD/Intel GPU)." -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "==> Verifying installation..." -ForegroundColor Cyan
& $ErteashExe doctor

Write-Host ""
Write-Host "Setup complete! Activate the environment with:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "Then run:"
Write-Host "  erteash-stems extract .\songs -o .\output"
Write-Host "  erteash-stems ui"
