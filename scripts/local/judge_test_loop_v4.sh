#!/usr/bin/env bash
# Judge and audit each completed test inference; exit once the GPU pipeline is complete and all are judged.
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=outputs/test-k-sample-v4/pipeline.log
while true; do
  finished=$(grep -c PIPELINE_COMPLETE $LOG || true)
  uv run --project ../counterexample-search-rl python scripts/judge_test_k_samples_v4.py 2>&1 | grep -E "JUDGED_TEST|AUDIT|Error|Traceback"
  [ "$finished" -gt 0 ] && break
  sleep 300
done
echo "TEST_JUDGE_LOOP_DONE $(date -Is)"
