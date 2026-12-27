#!/usr/bin/env bash
# Create a Python 3.10 virtualenv and install all dependencies (CPU-only).
# Run from repo root: bash scripts/setup_env.sh
set -e
cd "$(dirname "$0")/.."

iconv -f UTF-16LE -t UTF-8 anonymization/modules/tts/IMSToucan/requirements.txt \
  | sed 's/\r$//' \
  | sed '1s/^\xEF\xBB\xBF//' \
  | grep -v -E '^(torch|torchaudio|sounddevice|wandb)' \
  > /tmp/toucan-req-filtered.txt

python3 -m venv .venv
source .venv/bin/activate

pip install -U pip setuptools wheel -i https://mirrors.ustc.edu.cn/pypi/simple
pip install \
  "https://mirrors.sjtug.sjtu.edu.cn/pytorch-wheels/cpu/torch-2.0.0%2Bcpu-cp310-cp310-linux_x86_64.whl" \
  "https://mirrors.sjtug.sjtu.edu.cn/pytorch-wheels/cpu/torchaudio-2.0.0%2Bcpu-cp310-cp310-linux_x86_64.whl" \
  -i https://mirrors.ustc.edu.cn/pypi/simple
pip install -r /tmp/toucan-req-filtered.txt -i https://mirrors.ustc.edu.cn/pypi/simple
pip install pandas pyyaml openpyxl seaborn transformers==4.40.2 accelerate==0.30.1 noisereduce \
  -i https://mirrors.ustc.edu.cn/pypi/simple
pip install "torch_complex==0.4.4" "setuptools==69.5.1" \
  -i https://mirrors.ustc.edu.cn/pypi/simple
# Pinned for Gradio 3.19.1 / evaluation compatibility
pip install \
  "gradio==3.19.1" "fastapi==0.95.2" "starlette==0.27.0" "pydantic==1.10.15" \
  "uvicorn==0.21.1" "httpx==0.24.1" "Jinja2==3.0.3" "MarkupSafe==2.1.5" \
  "speechbrain==0.5.16" "librosa==0.9.2" "numpy==1.23.5" "soundfile==0.11.0" \
  -i https://mirrors.ustc.edu.cn/pypi/simple

python - <<'PY'
import torch, numpy, scipy, sklearn, librosa, transformers
print('torch', torch.__version__)
print('numpy', numpy.__version__)
print('transformers', transformers.__version__)
print('cuda available', torch.cuda.is_available())
PY
echo "Environment ready. Activate with: source .venv/bin/activate"
