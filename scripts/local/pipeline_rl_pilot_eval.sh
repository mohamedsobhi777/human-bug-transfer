#!/usr/bin/env bash
# Validation k=8 evaluation of the RLOO learning-rate pilot (counterexample-search-rl/configs/online-rloo-lr-pilot-v1.json):
# SFT initialization and the four round-7 endpoints, with the unchanged v4 inference, cached judge and audit.
set -euo pipefail
cd "$(dirname "$0")/../.."
PILOT=../counterexample-search-rl/outputs/online-rloo-lr-pilot-v1
until grep -q PILOT_TRAINING_COMPLETE $PILOT/run.log; do
  sed -n '/PILOT_RESTART/h; /PILOT_RESTART/!H; ${x;p}' $PILOT/run.log | grep -q Traceback && { echo "PILOT_FAILED"; exit 1; }
  sleep 60
done
PY=../counterexample-search-rl/outputs/local-gpu-env-v1/bin/python
ROUND=../counterexample-search-rl/outputs/episodes-sft-repaired-feedback-v1/round-000
OUT=outputs/source-multiseed-v4/inference
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
evaluate() {  # name adapter
  if [ ! -f "$OUT/$1/complete.json" ]; then
    echo "INFERENCE_START $1 $(date -Is)"
    $PY scripts/local/infer_k_samples_v4.py --round $ROUND --adapter "$2" --samples 8 --output "$OUT/$1" > "$OUT/$1.log" 2>&1
  fi
  env -u PYTHONPATH uv run --project ../counterexample-search-rl python scripts/judge_k_samples_cached_v4.py "$1" --workers 8
  env -u PYTHONPATH uv run --project ../counterexample-search-rl python scripts/audit_k_sample_findings_v4.py | tail -1
  echo "EVALUATED $1 $(date -Is)"
}
evaluate rlpilot-init ../counterexample-search-rl/outputs/sft-human-semantic-v2/result/adapter
for lr in 1e-05 5e-05; do
  tag=${lr/-0/}
  evaluate rlpilot-rloo-lr$tag $PILOT/lr-$lr/round-007/rloo/adapter
  evaluate rlpilot-nll-lr$tag $PILOT/lr-$lr/round-007/success_nll/adapter
done
echo "PILOT_EVAL_COMPLETE $(date -Is)"
