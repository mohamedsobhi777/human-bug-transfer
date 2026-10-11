# Current source-transfer state — 2026-10-10

Latest recovery state (2026-10-11): full-token human-source inference responses were lost with the Colab VM before download; only 112 progress records / 4,852 generated tokens survive, with no judged outcomes and unknown measured generation time. All trained adapters and audited target-cap comparisons remain preserved. Full-token replay requires an explicit amendment; mutation full-token inference has not run.

The first matched equal-example training and validation comparison is complete and audited. A separate paper remains conditional on a stronger independent contribution. Final-test programs remain unexecuted.

Both conditions initialize independently from the same pinned Qwen3-4B base and seed, using 221 examples on the same 59 training problems, rank-16 LoRA, and 168 optimizer steps over three epochs. Final checkpoints were selected before validation. Downloaded hashes, complete GPU token audits, measured exposure, and finite adapter weights pass verification.

| Condition | Training input tokens | Training target tokens | Found / 112 | Generated tokens | Generation seconds |
|---|---:|---:|---:|---:|---:|
| Human | 998,124 | 81,735 | 10 | 2,641 | 263.5 |
| Mutation | 1,095,249 | 175,098 | 13 | 8,990 | 894.4 |

Evaluation uses the same 112 screened human candidates on 19 unseen validation problems. Every positive passes a bounded independent semantic check and 20 normal-exit wrong-answer repeats. Mutation minus human is +2.63 percentage points in equal-weight problem means, with a descriptive 95% whole-problem paired bootstrap interval [-5.26, 10.53]. This single-seed development result does not establish a general source advantage. Example counts match, but training tokens and realized inference costs do not. Three mutation outputs reach the action cap and remain fully charged.

The canonical report is `reports/source-transfer-first-attempt-audited-v1.json`. Its wrapper binds checkpoints, frozen training recipes/reports, initial evaluation manifests, program judgments, and exact positive-finding audit coverage. Actual negative checks reject the wrong source checkpoint and an incomplete 19-repeat audit. The earlier report without bound audit artifacts is preserved; its metrics and cost curves match exactly.

Human construction retains 440 of 441 records after stability screening; mutation construction retains 223 of 225. Matching after token eligibility yields the 221-example pair. All 666 original records and their references have zero exact matches against 37,614 held-out source hashes. Near duplicates, pretraining contamination, and complete benchmark semantic validity remain unresolved. The mutation family uses single binary-operator or small-integer edits from one parent per problem.

Next: explicit full-token/target-token controls, model-generated sources, repeated seeds, broader evaluation, and a justified release/demo. The full-human development SFT is a separate baseline, not a matched source condition. Shared active computation is documented in `../counterexample-search-rl/docs/status.md`.

- [Audited paired transfer comparison](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/aqiik561)
- [Human training](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/1b7tja7g)
- [Mutation training](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/jh0grsaz)
- [Human validation audit](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/tda5xcot)

## Token-budget training complete; evaluation underway

Four conditions are frozen in `reports/source-token-caps-preparation-v1.json` and `docs/token-budget-controls-v1.md`: human/mutation under 80,000 target-token or 1,000,000 full-sequence-token caps. Whole-example selection retains all 221 unique examples and 59 tasks in each condition; realized token counts and optimizer steps differ. These are common-cap, not exactly equal-token or equal-compute, controls.

The first human-target run was launched on the separate `icips-token-controls-v1` A100 (Torch 2.11.0+cu130), from the original pinned base. Its downloaded GPU audit exactly matches all 661 ordered occurrences, with zero exclusions, 991,085 full tokens and 77,408 target tokens. The live frozen-trainer hook check passes for padding, evaluation and backward recomputation. The human-target run has now completed and passed checkpoint verification (166 steps, 448.5086 training seconds, all 504 adapter tensors finite). Exact measured exposure matches this audit. Its adapter SHA-256 is `f8379a2fc66c0822189690c8480a7064a29f5ad47956aee86a440471cc69aa57`. Mutation-target has also completed and passed verification: 67 steps, 196.7918 training seconds, 266 occurrences, 442,456 full tokens, 78,267 target tokens, zero exclusions, and all 504 adapter tensors finite. Its adapter SHA-256 is `2481337e80fc6568c19d5b7a21d98d402c88deea67dd70c4118f2fd7c66862dc`. Human-full has completed and passed verification: 166 steps, 457.9928 training seconds, 664 occurrences, 999,821 full tokens and 81,759 target tokens. Adapter SHA-256: `a0c6bfd6476be54e84972893a718f28a0c8bcb2b85a62643d93ddcb330eb0f06`. Mutation-full has also completed and passed verification: 152 steps, 442.0835 training seconds, 606 occurrences, 999,625 full tokens and 155,037 target tokens. Adapter SHA-256: `18209157032639ca4e2f98e9a546531cd429275329cb998e458cb7020eb7ffc7`. No new transfer outcome is claimed. Frozen bundles and preparation evidence are archived in [W&B](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/a0n8e9xj).

The first-attempt evaluation protocol is frozen in `configs/source-token-cap-validation-v1.json`. The human-target checkpoint is bound to 112 unchanged requests in the companion repository's `outputs/episodes-source-human-target-cap-v1/round-000`; manifest SHA-256 `6202def0b29ccb186413821eea1e3fa9597a235adc00ba7d02762e9ec281fc14`. Training and validation results remain distinct. [Human target-cap training and checkpoint archive](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/2se8dyun).

The mutation-target validation bundle uses the identical 112 requests; its manifest SHA-256 is `46e342b984348274a05349e988a40f51126defeabdade7696f73bb14850597bb`. [Mutation target-cap training and checkpoint archive](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/rmlvdrg6). Both target-cap checkpoints await inference and judging.

[Human full-token training and checkpoint archive](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/zbfdohyp). Its frozen 112-request evaluation manifest is `6b197bc58fa6a3d8494962c4aa71b6235a4c4b4f181cd7aaa3e8abe24372c17d`. All four token-cap checkpoints are verified. Human-target inference has started; the remaining inference runs and all judging remain pending.

Canonical completed-training summary: `reports/source-token-caps-training-completed-v1.json`, binding every condition to its frozen configuration, verified report, checkpoint and measured exposure. [Mutation full-token training and checkpoint archive](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/xl1m40jg). Its prepared evaluation manifest is `c0cede74b3ee6852523faf65b4edaad7a93c9114c1a66a87c24b1c35c772bd23`. Human-target inference uses the unchanged pinned runner and exact common requests, with all policy inputs checked before execution. No token-cap transfer-performance result is available yet.

Human target-cap first-attempt validation is complete and independently audited: 16/112 findings, each with semantic/constraint checks and twenty repeated wrong answers. It uses 11,624 generated tokens and 1,134.3 generation seconds. Mutation target-cap inference is active; the paired contrast remains unavailable. [Audited report and artifacts](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/tu631bvh).

The first token-cap paired comparison is complete and audited: human 16/112 versus mutation 4/112 under the common target-token cap. Mutation-minus-human equal-problem difference is -10.96 points, descriptive 95% interval [-21.93, -2.63]. Actual training steps and full-token exposure differ; full-sequence-cap validation and repeated seeds remain pending. See `reports/source-target-cap-validation-audited-v1.json`.
