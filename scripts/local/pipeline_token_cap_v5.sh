#!/usr/bin/env bash
# Sequential GPU pipeline for configs/token-cap-multiseed-v5.json: train each new-seed cap model,
# then k=8 inference on validation and test. Completed steps are skipped, so reruns are safe.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=../counterexample-search-rl/outputs/local-gpu-env-v1/bin/python
VAL_ROUND=../counterexample-search-rl/outputs/episodes-sft-repaired-feedback-v1/round-000
TEST_ROUND=outputs/test-k-sample-v4/round-000
VAL_OUT=outputs/source-multiseed-v4/inference
TEST_OUT=outputs/test-k-sample-v4/inference
TRAIN=outputs/token-cap-multiseed-v5/training
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

infer() {  # round out-dir name adapter
  if [ -f "$2/$3/complete.json" ]; then echo "SKIP_INFERENCE $2/$3"; return; fi
  echo "INFERENCE_START $2/$3 $(date -Is)"
  $PY scripts/local/infer_k_samples_v4.py --round $1 --adapter "$4" --samples 8 --output "$2/$3" > "$2/$3.log" 2>&1
  echo "INFERENCE_DONE $2/$3 $(date -Is)"
}
for cap in target full; do
  for seed in 20261011 20261012 20261013 20261014; do
    for source in human mutation; do
      name=$source-$cap-s$seed
      TRAINING_ROOT=$TRAIN python3 scripts/local/run_multiseed_training_v4.py $name
      infer $VAL_ROUND $VAL_OUT $name $TRAIN/$name/result/adapter
      infer $TEST_ROUND $TEST_OUT $name $TRAIN/$name/result/adapter
    done
  done
  echo "CAP_COMPLETE $cap $(date -Is)"
done
echo "PIPELINE_COMPLETE $(date -Is)"
