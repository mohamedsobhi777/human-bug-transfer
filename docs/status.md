# Current source-transfer state — 2026-10-10

No controlled transfer-training comparison has been completed. The second paper remains conditional on an independent contribution.

Human construction contains 441 records on 75 tasks; repeat screening retains 440. Mutation construction contains 225 records on 60 tasks, from the initial 37 and expanded 188. Symmetric repeat screening retains 223 mutations on 59 tasks; two 1361_E candidates changed eligibility. No audit errors occurred. Variable output tokens still occur in some consistently failing programs, so this is not proof of determinism.

All 666 original human/mutation records and their reference hashes pass the exact-overlap screen against 37,614 held-out source hashes. Near duplicates and pretraining contamination are not excluded.

Stable, token-eligible matching yields **221 examples per source on 59 shared tasks**. See `reports/matched-sources-token-eligible-v1.json`. The shared exports are `outputs/sft-matched-human-v1` and `outputs/sft-matched-mutation-v1`. Human/mutation prompt tokens are 305,463/306,717, target tokens 27,245/58,366, and full-sequence tokens 332,708/365,083 per pass. This is an equal-example comparison, not equal-token training. Model-generated sources, budget-controlled training, and transfer evaluation remain outstanding.

The shared repaired baseline uses fixed statement repairs and the public-pass-aware prompt. Its full-human development training completed with 438 examples and 330 optimizer steps; the final adapter and logs have been downloaded and hash-verified. Its repaired-prompt first-attempt validation is now audited: SFT 19/112 versus base 5/112, with 3,519 versus 3,280 generated tokens and 11 versus two invalid inputs. All SFT positives passed bounded independent oracles and 20 repeat wrong-answer checks. This is a full-human development baseline, not a controlled source-transfer result. Previous matched-prompt development validation gives SFT 13/112 versus base 6/112 under equal decoding caps and unequal actual token cost. Final-test programs remain unexecuted.

The first equal-example training pair is now frozen in `configs/source-human-equal-examples-v1.json` and `configs/source-mutation-equal-examples-v1.json`. Both start independently from the same pinned Qwen3-4B base and seed, with the same rank-16 LoRA recipe and final three-epoch checkpoint selection. Exact cohort identities, per-problem counts, prompt repairs, split hashes, and tokenizer coverage pass bundle checks. Live Torch checks confirm the training exposure counter excludes padding/evaluation and does not double-count checkpoint backward recomputation. Human-source training is active on owned A100 session `icips-source-study-v1`: all 221 examples fit, zero excluded, 168 optimizer steps planned. Mutation training follows with its separately frozen bundle. No controlled transfer result exists yet.

Next: complete both equal-example conditions and evaluate them, add explicit token-budget controls and model-generated sources, then measure transfer with repeated seeds and problem-cluster uncertainty. Keep the broader benchmark, reproducibility release, and demo in scope. See the shared repository's `docs/status.md` for active computation and artifact handling.

Token-eligible matching and source-token evidence: https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/xhs85ncu
