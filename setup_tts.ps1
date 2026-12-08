# One-time setup of the separate TTS environment (.venv-tts) for `qasr synth`.
# parler-tts pins transformers 4.46.1, the main .venv pins 4.46.3, so they live apart.
#   powershell -ExecutionPolicy Bypass -File .\setup_tts.ps1
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = $null
foreach ($v in @("3.11", "3.12", "3.10")) {
    try { $exe = & py "-$v" -c "import sys; print(sys.executable)" 2>$null; if ($LASTEXITCODE -eq 0 -and $exe) { $py = $exe.Trim(); break } } catch {}
}
if (-not $py) { $py = (Get-Command python).Source }
if (-not (Test-Path ".\.venv-tts\Scripts\python.exe")) { & $py -m venv .venv-tts }
$vpy = (Resolve-Path ".\.venv-tts\Scripts\python.exe").Path
& $vpy -m pip install --upgrade pip wheel setuptools
& $vpy -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
& $vpy -m pip install "git+https://github.com/huggingface/parler-tts.git"
if ($LASTEXITCODE -ne 0) { Write-Host "parler-tts install failed (git must be installed: https://git-scm.com)" -ForegroundColor Red; exit 1 }
& $vpy -m pip install soundfile scipy pyyaml tqdm sentencepiece sacremoses numpy huggingface_hub
Write-Host "`nAccept the model terms once (logged in): https://huggingface.co/ai4bharat/indic-parler-tts" -ForegroundColor Yellow
Write-Host "Then run:  .\.venv-tts\Scripts\python -m qasr synth --config configs/synth_matched.yaml" -ForegroundColor Green
