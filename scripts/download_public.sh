#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
mkdir -p data/raw
cd data/raw

echo "=== LibriSpeech test-clean ==="
curl -L --retry 4 --retry-delay 3 -o librispeech_test_clean.parquet \
  "https://hf-mirror.com/datasets/openslr/librispeech_asr/resolve/main/all/test.clean/0000.parquet"
ls -lh librispeech_test_clean.parquet

echo "=== VoxPopuli German test ==="
curl -L --retry 4 --retry-delay 3 -o voxpopuli_de_test.parquet \
  "https://hf-mirror.com/datasets/facebook/voxpopuli/resolve/main/de/test-00000-of-00001.parquet"
ls -lh voxpopuli_de_test.parquet

echo "=== DONE ==="
