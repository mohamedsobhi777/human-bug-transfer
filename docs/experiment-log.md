# Experiment log

See `docs/status.md` and the measured reports for current construction, screening, and source matching results.

For each run record: timestamp, hypothesis, Git commit, data manifest and hashes, model revision, configuration, random seed, hardware, dependency versions, token/execution budgets, cost, metrics, artifact paths, failures, and interpretation. Separate exploratory validation runs from final test evaluation. Never substitute expected results for measurements.

## 2026-10-10: training-source inventory

Executed `scripts/audit_sources.py` on the pinned first CodeContests training-shard manifest. Of 342 problems, 272 have both correct and incorrect C++ pools before execution filtering. Found four exact source hashes carrying both labels within a problem, spread across three problems. These must be quarantined; this is a data-quality observation, not a model result. The report includes the input manifest SHA-256. Synthetic and model-generated pools remain unbuilt.
