#!/usr/bin/env bash
# Separate TTS environment for `qasr synth` (parler-tts pins transformers 4.46.1).   bash setup_tts.sh
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3.11}; command -v "$PY" >/dev/null || PY=python3
[ -x .venv-tts/bin/python ] || "$PY" -m venv .venv-tts
V=.venv-tts/bin/python
$V -m pip install --upgrade pip wheel setuptools
$V -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
$V -m pip install "git+https://github.com/huggingface/parler-tts.git"
$V -m pip install soundfile scipy pyyaml tqdm sentencepiece sacremoses numpy huggingface_hub
echo "Accept the model terms once: https://huggingface.co/ai4bharat/indic-parler-tts"
echo "Then: .venv-tts/bin/python -m qasr synth --config configs/synth_matched.yaml"
