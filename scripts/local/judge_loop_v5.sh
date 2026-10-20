#!/usr/bin/env bash
# CPU side of configs/token-cap-multiseed-v5.json: judge and audit each completed v5 inference
# (validation and test) until the GPU pipeline finishes and nothing is pending.
cd "$(dirname "$0")/../.."
LOG=outputs/token-cap-multiseed-v5/pipeline.log
RUN="env -u PYTHONPATH uv run --project ../counterexample-search-rl python"
pending() {
  for d in outputs/source-multiseed-v4/inference/*-s2026101[1-4]/ outputs/test-k-sample-v4/inference/*-s2026101[1-4]/; do
    n=$(basename $d); case $d in *test-k*) e=episodes-test-v4;; *) e=episodes-multiseed-v4;; esac
    [ -f ../counterexample-search-rl/outputs/$e/$n/sample-7/round-001/summary.json ] || echo $n
  done
}
while true; do
  done_gpu=$(grep -c PIPELINE_COMPLETE $LOG 2>/dev/null || true)
  for d in outputs/source-multiseed-v4/inference/*-target-s* outputs/source-multiseed-v4/inference/*-full-s*; do
    [ -d "$d" ] && [ -f "$d/complete.json" ] || continue
    name=$(basename "$d")
    [ -f ../counterexample-search-rl/outputs/episodes-multiseed-v4/$name/sample-7/round-001/summary.json ] && continue
    echo "JUDGE_VAL $name $(date -Is)"
    $RUN scripts/judge_k_samples_cached_v4.py "$name" --workers 8 | tail -1 || exit 1
    $RUN scripts/audit_k_sample_findings_v4.py | tail -1
  done
  $RUN scripts/judge_test_k_samples_v4.py 2>&1 | grep -E "JUDGED_TEST|AUDIT|Error|Traceback"
  [ "${done_gpu:-0}" -gt 0 ] && [ -z "$(pending)" ] && break
  sleep 300
done
echo "JUDGE_LOOP_V5_DONE $(date -Is)"
