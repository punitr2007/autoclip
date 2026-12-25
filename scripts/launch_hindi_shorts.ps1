<#
.SYNOPSIS
Launch AutoClip in D:-drive safe mode for Hindi / Pravachan batch processing on Windows.
.DESCRIPTION
Keeps HuggingFace model weights, pip/uv caches, TEMP/TMP, and AutoClip data off C: drive
and configures NVIDIA cuBLAS/cuDNN DLL discovery automatically before invoking autoclip.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("prepare-audio", "transcribe", "cut", "upscale", "render", "ingest")]
    [string]$Action,

    [string]$Source,
    [string]$WorkDir,
    [string]$Plan,
    [string]$Srt,
    [string]$WordsJson,
    [string]$UpscaledDir,
    [string]$RealEsrganExe,
    [string]$CacheRoot = (Join-Path (Split-Path -Parent $PSScriptRoot) ".cache"),
    [string]$WhisperModel = "large-v3-turbo",
    [string]$Device = "cuda",
    [switch]$NoClean,
    [switch]$LegacyFilenames
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

New-Item -ItemType Directory -Path "$CacheRoot\huggingface", "$CacheRoot\torch", "$CacheRoot\tmp", "$CacheRoot\data" -Force | Out-Null
$env:HF_HOME = "$CacheRoot\huggingface"
$env:TORCH_HOME = "$CacheRoot\torch"
$env:TEMP = "$CacheRoot\tmp"
$env:TMP = "$CacheRoot\tmp"
$env:AUTOCLIP_DATA_DIR = "$CacheRoot\data"
$env:AUTOCLIP_WHISPER_DEVICE = $Device

$PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PyExe)) {
    $PyExe = "python"
}

if ($Action -eq "ingest") {
    if (-not $Source) { throw "-Source is required for ingest" }
    & $PyExe -m backend.cli ingest $Source --language hi --whisper-model $WhisperModel --no-vad --glossary hindi_discourse
    exit $LASTEXITCODE
}

$cliArgs = @("-m", "backend.cli", "pravachan", $Action)
if ($Source) { $cliArgs += @("--source-dir", $Source) }
if ($WorkDir) { $cliArgs += @("--work-dir", $WorkDir) }
if ($Plan) { $cliArgs += @("--plan", $Plan) }
if ($Srt) { $cliArgs += @("--srt", $Srt) }
if ($WordsJson) { $cliArgs += @("--words-json", $WordsJson) }
if ($UpscaledDir) { $cliArgs += @("--upscaled-dir", $UpscaledDir) }
if ($RealEsrganExe) { $cliArgs += @("--realesrgan-exe", $RealEsrganExe) }
if ($WhisperModel) { $cliArgs += @("--whisper-model", $WhisperModel) }
if ($Device) { $cliArgs += @("--device", $Device) }
if ($NoClean) { $cliArgs += "--no-clean" }
if ($LegacyFilenames) { $cliArgs += "--legacy-filenames" }

& $PyExe @cliArgs
exit $LASTEXITCODE
