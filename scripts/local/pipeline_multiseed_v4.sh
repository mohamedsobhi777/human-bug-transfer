#!/usr/bin/env bash
# Sequential GPU pipeline for the v4 multiseed study. Every step resumes or skips
# completed work, so rerunning after an interruption is safe.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=../counterexample-search-rl/outputs/local-gpu-env-v1/bin/python
ROUND=../counterexample-search-rl/outputs/episodes-sft-repaired-feedback-v1/round-000
OUT=outputs/source-multiseed-v4/inference
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

infer() {  # name adapter-dir-or-empty
  if [ -f "$OUT/$1/complete.json" ]; then echo "SKIP_INFERENCE $1"; return; fi
  echo "INFERENCE_START $1 $(date -Is)"
  $PY scripts/local/infer_k_samples_v4.py --round $ROUND ${2:+--adapter "$2"} --samples 8 \
      --output "$OUT/$1" > "$OUT/$1.log" 2>&1
  echo "INFERENCE_DONE $1 $(date -Is)"
}
mkdir -p $OUT
V2=outputs/source-semantic-equal-examples-v2
CAPS=outputs/source-token-caps-semantic-v2
infer human-s20261010 $V2/human-downloaded/result/adapter
infer mutation-s20261010 $V2/mutation-downloaded/result/adapter
infer base ""
for cap in human-target mutation-target human-full mutation-full; do
  infer $cap $CAPS/$cap-downloaded/result/adapter
done
for seed in 20261011 20261012 20261013 20261014; do
  for source in human mutation; do
    python3 scripts/local/run_multiseed_training_v4.py $source-s$seed
    infer $source-s$seed outputs/source-multiseed-v4/training/$source-s$seed/result/adapter
  done
done
echo "PIPELINE_COMPLETE $(date -Is)"
