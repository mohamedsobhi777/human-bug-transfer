# Current source-transfer state — 2026-10-10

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
