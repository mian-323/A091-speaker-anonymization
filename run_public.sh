#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python run_anonymization.py --config anon/anon_public.yaml --lang en --gpu_ids 0
