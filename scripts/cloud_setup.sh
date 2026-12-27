#!/usr/bin/env bash
set -u

if [ "$(id -u)" -ne 0 ]; then
  SUDO="sudo"
else
  SUDO=""
fi

echo "=== 1. system packages ==="
$SUDO apt-get update -y
$SUDO apt-get install -y ffmpeg sox espeak-ng libespeak-ng1 libsndfile1 unzip curl python3-venv

REPO="$HOME/speaker-anonymization"
if [ ! -d "$REPO" ]; then
  echo "ERROR: $REPO not found. Extract sa_code.tar.gz first."
  exit 1
fi
cd "$REPO"

echo "=== 2. python venv ==="
python3 -m venv .venv
. .venv/bin/activate
pip install -U pip setuptools wheel -i https://mirrors.ustc.edu.cn/pypi/simple

echo "=== 3. torch cpu ==="
pip install \
  "https://mirrors.sjtug.sjtu.edu.cn/pytorch-wheels/cpu/torch-2.0.0%2Bcpu-cp310-cp310-linux_x86_64.whl" \
  "https://mirrors.sjtug.sjtu.edu.cn/pytorch-wheels/cpu/torchaudio-2.0.0%2Bcpu-cp310-cp310-linux_x86_64.whl" \
  -i https://mirrors.ustc.edu.cn/pypi/simple

echo "=== 4. python requirements ==="
cat > cloud_requirements.txt <<'REQ'
torch_complex==0.4.4
tqdm~=4.64.1
scipy~=1.9.3
librosa~=0.9.2
scikit-learn~=1.1.3
praat-parselmouth~=0.4.2
numpy~=1.23.4
soundfile~=0.11.0
urllib3~=1.26.12
pypinyin~=0.47.1
pyloudnorm~=0.1.0
numba~=0.56.4
cvxopt~=1.3.0
matplotlib~=3.6.2
phonemizer~=3.2.1
gradio~=3.19.1
speechbrain~=0.5.13
dragonmapper~=0.2.6
auraloss~=0.2.2
alias_free_torch~=0.0.6
pandas
pyyaml
openpyxl
seaborn
transformers==4.40.2
accelerate==0.30.1
noisereduce
jinja2==3.0.3
markupsafe==2.1.5
fastapi==0.95.2
starlette==0.27.0
pydantic==1.10.15
uvicorn==0.21.1
httpx==0.24.1
setuptools==69.5.1
REQ
pip install -r cloud_requirements.txt -i https://mirrors.ustc.edu.cn/pypi/simple
pip install "setuptools==69.5.1" -i https://mirrors.ustc.edu.cn/pypi/simple

echo "=== 5. Toucan models ==="
mkdir -p models
for f in embedding_function.pt embedding_gan.pt aligner.pt ToucanTTS_Meta.pt Avocodo.pt; do
  if [ -s "models/$f" ]; then
    echo "skip existing $f"
    continue
  fi
  ok=0
  for base in https://ghfast.top https://gh-proxy.com https://ghproxy.net; do
    echo "download $f via $base"
    if curl -L --retry 3 --retry-delay 3 -m 900 -o "models/$f" \
      "$base/https://github.com/DigitalPhonetics/IMS-Toucan/releases/download/v2.5/$f"; then
      if [ -s "models/$f" ]; then ok=1; break; fi
    fi
  done
  if [ "$ok" -ne 1 ]; then
    echo "WARNING: failed to download $f"
  fi
done
ls -lh models

echo "=== 6. Whisper large-v3 ==="
export HF_ENDPOINT=https://hf-mirror.com
python - <<'PY'
from huggingface_hub import snapshot_download
patterns = ["config.json","generation_config.json","model.safetensors","preprocessor_config.json",
            "tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.json",
            "merges.txt","normalizer.json","added_tokens.json"]
path = snapshot_download(repo_id="openai/whisper-large-v3",
                         cache_dir="models/whisper-large-v3",
                         allow_patterns=patterns, max_workers=1)
print("whisper at", path)
PY
du -sh models/whisper-large-v3

echo "=== 7. Silero VAD local cache ==="
mkdir -p "$HOME/.cache/torch/hub"
if [ ! -d "$HOME/.cache/torch/hub/snakers4_silero-vad_master" ]; then
  curl -L --retry 3 -m 300 -o /tmp/silero-vad-v4.0.zip \
    "https://ghfast.top/https://github.com/snakers4/silero-vad/archive/refs/tags/v4.0.zip" || true
  if [ -s /tmp/silero-vad-v4.0.zip ]; then
    rm -rf /tmp/silero_extract
    unzip -q /tmp/silero-vad-v4.0.zip -d /tmp/silero_extract || true
    if [ -d /tmp/silero_extract/silero-vad-4.0 ]; then
      mkdir -p "$HOME/.cache/torch/hub/snakers4_silero-vad_master"
      cp -r /tmp/silero_extract/silero-vad-4.0/. "$HOME/.cache/torch/hub/snakers4_silero-vad_master/"
    fi
  fi
fi

echo "=== 8. launch ==="
nohup .venv/bin/python app.py > app.log 2>&1 &
echo $! > app.pid
sleep 6
tail -30 app.log
echo "=== HTTP check ==="
curl -sI -m 10 http://127.0.0.1:7860 | head -3 || true
echo "=== DONE ==="
