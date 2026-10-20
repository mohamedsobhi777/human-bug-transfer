#!/usr/bin/env bash
# Sequential GPU test inference for configs/test-evaluation-v4.json (primary models first).
# Completed models are skipped, so rerunning after an interruption is safe.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=../counterexample-search-rl/outputs/local-gpu-env-v1/bin/python
ROUND=outputs/test-k-sample-v4/round-000
OUT=outputs/test-k-sample-v4/inference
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
SEEDS=outputs/source-multiseed-v4/training
CAPS=outputs/source-token-caps-semantic-v2
infer base ""
infer human-s20261010 $V2/human-downloaded/result/adapter
infer mutation-s20261010 $V2/mutation-downloaded/result/adapter
for seed in 20261011 20261012 20261013 20261014; do
  for source in human mutation; do
    infer $source-s$seed $SEEDS/$source-s$seed/result/adapter
  done
done
echo "PRIMARY_COMPLETE $(date -Is)"
for cap in human-target mutation-target human-full mutation-full; do
  infer $cap $CAPS/$cap-downloaded/result/adapter
done
echo "PIPELINE_COMPLETE $(date -Is)"
