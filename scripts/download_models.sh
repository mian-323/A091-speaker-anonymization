#!/usr/bin/env bash
set -u
export HOME=/home/dyx
cd /home/dyx/projects/speaker-anonymization
mkdir -p models

base="https://ghfast.top/https://github.com/DigitalPhonetics/IMS-Toucan/releases/download/v2.5"
for f in embedding_function.pt embedding_gan.pt aligner.pt ToucanTTS_Meta.pt Avocodo.pt; do
  echo "=== $f ==="
  curl -L --retry 5 --retry-delay 3 -o "models/$f" "$base/$f"
  ls -lh "models/$f"
done

echo "=== ASV pre_eval_models.zip ==="
curl -L --retry 5 --retry-delay 3 -o models/pre_eval_models.zip \
  "https://ghfast.top/https://github.com/DigitalPhonetics/VoicePAT/releases/download/v1/pre_eval_models.zip"
ls -lh models/pre_eval_models.zip
echo "=== DONE ==="
