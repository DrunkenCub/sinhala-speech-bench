#!/usr/bin/env bash
# Prepare a CUDA 12.4 machine (image pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel) for fine-tuning.
set -euxo pipefail
W=${W:-/workspace}
cd "$W"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git curl unzip libsndfile1 ffmpeg build-essential >/dev/null
pip install -q "k2==1.24.4.dev20261124+cuda12.4.torch2.6.0" -f https://k2-fsa.github.io/k2/cuda.html
pip install -q torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -q safetensors sentencepiece soundfile "lhotse<2" tensorboard numba kaldialign pypinyin dill num2words pyarrow huggingface_hub
pip install -q -U brotli # the copy in the image is too old for the downloader
[ -d icefall ] || git clone -q --depth 1 https://github.com/k2-fsa/icefall.git
python - <<'E'
from huggingface_hub import snapshot_download
print(snapshot_download("TelegramMessenger/TinyASR", local_dir="tinyasr-hf",
      allow_patterns=["train/**", "checkpoints/float32/gu-bn-pa-si-or-as/**", "checkpoints/manifest.json"]))
E
command -v cargo || { curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null; }
python -c "import torch, k2, torchaudio; print(torch.__version__, k2.__dev_version__, torch.cuda.get_device_name(0))"
