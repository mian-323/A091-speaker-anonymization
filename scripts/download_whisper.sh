#!/usr/bin/env bash
set -u
cd /root/speaker-anonymization
mkdir -p models/whisper-large-v3
base="https://modelscope.cn/models/AI-ModelScope/whisper-large-v3/resolve/master"
for f in config.json generation_config.json model.safetensors preprocessor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.json merges.txt normalizer.json added_tokens.json; do
  if [ -s "models/whisper-large-v3/$f" ]; then
    echo "skip $f"
    continue
  fi
  echo "=== $f ==="
  if ! curl -fL --retry 5 --retry-delay 3 -m 3600 -o "models/whisper-large-v3/$f" "$base/$f"; then
    echo "WARN: failed $f"
    rm -f "models/whisper-large-v3/$f"
  fi
  ls -lh "models/whisper-large-v3/$f" 2>/dev/null || true
done
du -sh models/whisper-large-v3
echo "=== WHISPER DONE ==="
