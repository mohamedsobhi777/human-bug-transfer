# Reproducing the manuscript

This guide maps each result in `paper/main.tex` to the frozen protocol, the scripts and the report that hold it. Commands run from this repository unless noted. `counterexample-search-rl` must be checked out next to it, since it provides the sandbox, verified judge, pools and test construction. Fresh-clone reproduction has not yet been run end to end; the steps marked *as run* are the commands used for the reported numbers.

## Environment

- Docker, for the compile/run sandbox; build the image from `../counterexample-search-rl/docker/Dockerfile`.
- `uv` with each repository's `uv.lock`, for judging, auditing and analysis.
- The local GPU environment `../counterexample-search-rl/outputs/local-gpu-env-v1` (torch, transformers, peft; see `../counterexample-search-rl/docs/local-gpu-environment-v1.md`), for training and k-sample inference. The reported runs used a 16 GB RTX 4090 Laptop GPU; the original single seeds used a Colab A100.
- Weights & Biases (entity `mohamedsobhi777`) is optional. It is used only by `../counterexample-search-rl/scripts/log_report.py`.

## 1. Data and pools (shared harness)

Run these from `../counterexample-search-rl`:

1. `scripts/download_ccplus.py` downloads the pinned CodeContests+ release (`configs/ccplus.json`).
2. `scripts/prepare_ccplus_pool.py` crosswalks it to the original problems and fixes the train/validation/test split.
3. `scripts/build_verified_pool.py` builds witness-verified bug records for each split and source. Human sources apply to every split. Mutation sources (`scripts/propose_mutations.py` in this repository) and LLM-injected sources apply to training only.
4. The validator audit and semantic correction (`docs/semantic-data-correction-v1.md`, `configs/semantic-reward-v2.json`) are followed by promotion of the corrected exports (`scripts/promote_semantic_exports.py`).
5. Test construction follows `configs/test-construction-v1.json` and `reports/test-semantic-review-v2.json`.

Each stage writes a hash-bound report under `reports/`, and the later stages refuse inputs whose hashes changed. The protocols for these stages are documented in `docs/expanded-pool-protocol.md` and `docs/semantic-data-correction-v1.md`.

## 2. Training

| condition | protocol | bundles | runner |
|---|---|---|---|
| equal examples, seed 20261010 | `configs/source-*-equal-examples-semantic-v2.json` | `scripts/prepare_semantic_source_training.py` | `scripts/colab/run_semantic_source_pair_v2.py` (A100) |
| equal examples, seeds 20261011–14 | `configs/source-multiseed-v4.json` | `scripts/prepare_multiseed_training_v4.py` | `scripts/local/run_multiseed_training_v4.py` *(as run)* |
| token caps, seed 20261010 | `configs/source-{human,mutation}-{target,full}-cap-semantic-v2.json` | `scripts/prepare_semantic_token_budget_controls.py` | `scripts/colab/run_semantic_token_cap_suite_v2.py` (A100) |
| token caps, seeds 20261011–14 | `configs/token-cap-multiseed-v5.json` | `scripts/prepare_token_cap_multiseed_v5.py` | `TRAINING_ROOT=outputs/token-cap-multiseed-v5/training scripts/local/run_multiseed_training_v4.py` *(as run)* |

The local runner patches the frozen trainer with the chunked target-logit loss, and only that. Its equivalence check is `scripts/local/check_target_logit_equivalence.py`, recorded in `reports/target-logit-trainer-equivalence-v4.json`.

## 3. Evaluation (k = 8)

*As run:* the GPU pipelines `scripts/local/pipeline_multiseed_v4.sh` (validation), `scripts/local/pipeline_test_v4.sh` (test, `configs/test-evaluation-v4.json`) and `scripts/local/pipeline_token_cap_v5.sh` (v5, both splits). Each calls `scripts/local/infer_k_samples_v4.py`.

The CPU loops `scripts/local/judge_loop_v4.sh`, `scripts/local/judge_test_loop_v4.sh` and `scripts/local/judge_loop_v5.sh` call:
- the validation judge `scripts/judge_k_samples_cached_v4.py` and the audit `scripts/audit_k_sample_findings_v4.py` (bounded oracles plus 20 repeats);
- the test judge `scripts/judge_test_k_samples_v4.py` (third accepted reference plus 20 repeats).

## 4. Analysis, tables and figures

Run with `PYTHONPATH=scripts uv run --project ../counterexample-search-rl python <script>`:

| paper item | script | report |
|---|---|---|
| Table 4 (single-seed development) | `scripts/compare_semantic_source_validation.py`, `scripts/compare_semantic_token_cap_recovery_v3.py` | `reports/source-semantic-equal-examples-comparison-v2.json`, `reports/source-{target,full}-cap-semantic-comparison-v3.json` |
| Tables 5–6 equal-example rows; Sec. 5.2, 5.5 | `scripts/analyze_multiseed_v4.py [--split test]` | `reports/source-multiseed-v4{,-test}-analysis.json` |
| Token-cap rows; Sec. 5.3, 5.5; Fig. 1 | `scripts/analyze_token_cap_multiseed_v5.py` | `reports/token-cap-multiseed-v5-analysis.json` |
| Fig. 2, Sec. 5.4 | `scripts/analyze_program_difficulty_v4.py` | `reports/program-difficulty-v4.json` |
| Table 1 (bug-source yield funnel) | `scripts/report_source_yield_v1.py` | `reports/bug-source-yield-v1.json` |
| RL pilot (Discussion) | `scripts/analyze_rl_pilot_v1.py` | `../counterexample-search-rl/reports/rloo-lr-pilot-v1.json` |
| Fig. 1–2 sources | `python3 scripts/make_paper_figures_v4.py` | `paper/figures/*.tex` |

Compile the paper with `tectonic -X compile paper/main.tex`; Overleaf sync follows `docs/workflow.md`.

## 5. Demo

`scripts/demo.py`; see the README.
