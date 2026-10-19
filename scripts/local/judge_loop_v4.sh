#!/usr/bin/env bash
# Judge (cached) and audit each completed v4 inference until the GPU pipeline finishes.
cd "$(dirname "$0")/../.."
while true; do
  for d in outputs/source-multiseed-v4/inference/*/; do
    name=$(basename "$d")
    [ -f "$d/complete.json" ] || continue
    [ -f ../counterexample-search-rl/outputs/episodes-multiseed-v4/$name/sample-7/round-001/summary.json ] && continue
    echo "JUDGE $name $(date -Is)"
    env -u PYTHONPATH uv run --project ../counterexample-search-rl python scripts/judge_k_samples_cached_v4.py "$name" --workers 8 || exit 1
    env -u PYTHONPATH uv run --project ../counterexample-search-rl python scripts/audit_k_sample_findings_v4.py | tail -1
  done
  grep -q PIPELINE_COMPLETE outputs/source-multiseed-v4/pipeline.log && [ "$1" != "--forever" ] && \
    [ -z "$(for d in outputs/source-multiseed-v4/inference/*/; do n=$(basename $d); [ -f ../counterexample-search-rl/outputs/episodes-multiseed-v4/$n/sample-7/round-001/summary.json ] || echo $n; done)" ] && break
  sleep 120
done
echo "JUDGE_LOOP_DONE $(date -Is)"
