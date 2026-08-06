#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p artifacts
python toy_dflash.py generate
python toy_dflash.py cache
python toy_dflash.py train
python toy_dflash.py eval --prompts eval_prompts.jsonl --num-prompts 8
