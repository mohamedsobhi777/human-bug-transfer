# Experiment log

See `docs/status.md` and the measured reports for current construction, screening, and source matching results.

For each run record: timestamp, hypothesis, Git commit, data manifest and hashes, model revision, configuration, random seed, hardware, dependency versions, token/execution budgets, cost, metrics, artifact paths, failures, and interpretation. Separate exploratory validation runs from final test evaluation. Never substitute expected results for measurements.

## 2026-10-10: training-source inventory

Executed `scripts/audit_sources.py` on the pinned first CodeContests training-shard manifest. Of 342 problems, 272 have both correct and incorrect C++ pools before execution filtering. Found four exact source hashes carrying both labels within a problem, spread across three problems. These must be quarantined; this is a data-quality observation, not a model result. The report includes the input manifest SHA-256. Synthetic and model-generated pools remain unbuilt.

## 2026-10-10: first controlled source training started

Reaudited the frozen matched exports: 221 examples and 59 problems per condition, zero context exclusions. Human full/target volume is 332,708/27,245 tokens per pass; mutation is 365,083/58,366. The configs freeze the same base Qwen3-4B, seed 20261010, rank-16 LoRA, 1e-4 learning rate, accumulation four, and three epochs with final-checkpoint selection. These are equal-example conditions, not equal-token conditions. Exact selected source hashes, per-problem counts, repair/split metadata, and audit hashes pass preparation checks.

Advanced the shared harness pin from 9008fc3 to 01130ea for explicit context-coverage guards and actual training-token counters. The live Torch 2.11.0 test passes for padding, ignored labels, evaluation calls, and gradient-checkpoint recomputation; its report hash matches the exact trainer bundled for both conditions. The source-study A100 session is separate from the live RL/control validation session. Human training started with 221 included examples, zero excluded, max sequence length 5,931, and 168 planned steps. No training completion or transfer outcome is claimed yet.
