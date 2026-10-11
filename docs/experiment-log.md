# Experiment log

See `docs/status.md` and the measured reports for current construction, screening, and source matching results.

For each run record: timestamp, hypothesis, Git commit, data manifest and hashes, model revision, configuration, random seed, hardware, dependency versions, token/execution budgets, cost, metrics, artifact paths, failures, and interpretation. Separate exploratory validation runs from final test evaluation. Never substitute expected results for measurements.

## 2026-10-10: training-source inventory

Executed `scripts/audit_sources.py` on the pinned first CodeContests training-shard manifest. Of 342 problems, 272 have both correct and incorrect C++ pools before execution filtering. Found four exact source hashes carrying both labels within a problem, spread across three problems. These must be quarantined; this is a data-quality observation, not a model result. The report includes the input manifest SHA-256. Synthetic and model-generated pools remain unbuilt.

## 2026-10-10: first controlled source training started

Reaudited the frozen matched exports: 221 examples and 59 problems per condition, zero context exclusions. Human full/target volume is 332,708/27,245 tokens per pass; mutation is 365,083/58,366. The configs freeze the same base Qwen3-4B, seed 20261010, rank-16 LoRA, 1e-4 learning rate, accumulation four, and three epochs with final-checkpoint selection. These are equal-example conditions, not equal-token conditions. Exact selected source hashes, per-problem counts, repair/split metadata, and audit hashes pass preparation checks.

Advanced the shared harness pin from 9008fc3 to 01130ea for explicit context-coverage guards and actual training-token counters. The live Torch 2.11.0 test passes for padding, ignored labels, evaluation calls, and gradient-checkpoint recomputation; its report hash matches the exact trainer bundled for both conditions. The source-study A100 session is separate from the live RL/control validation session. Human training started with 221 included examples, zero excluded, max sequence length 5,931, and 168 planned steps. No training completion or transfer outcome is claimed yet.

## 2026-10-10: equal-example human-source training completed

Completed 168 steps / three epochs in 464.2932 training seconds (465.6844 seconds including final saving/checks), with mean training loss 0.9370281 and peak allocated GPU memory 20,619,603,456 bytes. The exposure guard matches exactly 663 examples, 998,124 full tokens, and 81,735 target tokens. All result hashes are verified after downloading. The independent verifier matches all GPU token-audit rows against the pretraining local audit and confirms finite weights in all 504 adapter tensors, including 252 nonzero LoRA-B tensors. Adapter SHA-256: `3f1cdfbb4ba58092233296c15b1dec8edb2bc41dcfaf528c9e34317a2839b695`. Final selected weights, token audit, report, and history are archived locally; intermediate epoch checkpoints remain separately on the VM.

Moved the completed human bundle to `/content/source-human-completed-v1`, released its model/trainer GPU references, and installed the independently frozen mutation bundle. The mutation condition starts from the original pinned base, not the human adapter, with 221 included examples, zero excluded, and maximum sequence length 7,557. Both conditions still require held-out validation, equal-token controls, model-generated sources, and repeated seeds.

## 2026-10-10: matched mutation training completed and verified

The independently initialized mutation condition completed all 168 steps / three epochs in 485.0084 training seconds (486.2575 seconds including saving/checks), loss 0.9199665, peak allocated memory 23,900,360,192 bytes. Downloaded completion hashes match; all 504 adapter tensors are finite and 252 LoRA-B tensors are nonzero. The complete GPU token audit matches the frozen local audit, and measured exposure is exactly 663 examples, 1,095,249 input tokens, and 175,098 target tokens. Adapter SHA-256: `0c80d457b8b8908d504fa4f0412f69b7d71f05a2b87011cee7e72c50876af461`.

Prepared both evaluation conditions before observing either result. They share the exact 112 requests, repaired statements, screened human candidates, seed, and decoding caps; only the independently trained adapter differs. The evaluation protocol records checkpoint, request, harness, and training-report hashes in `configs/source-validation-v1.json`. Training-token volumes remain unequal and will not be described as a token-controlled comparison. No final-test programs are executed.

## 2026-10-10: matched human-source validation audited

The independently trained 221-example human-source checkpoint completes all 112 first-attempt predictions. Predicted-file SHA-256 `61a60e50d39e88c198a97e9bb8fa67cb72dd6a83f215e4b0e7ff055cce8d6a74` is verified after downloading. Judging finds 10 wrong answers, 84 accepted, 15 invalid inputs, one malformed response, and two runtime errors. All ten discoveries pass bounded independent oracles and 20 repeat wrong-answer executions, including an exhaustive two-runner assignment oracle for 938_B. Costs: 2,641 generated tokens, 132,877 prompt tokens, and 263.5454 generation seconds. Mutation inference remains active; no paired source-effect claim is made.

## 2026-10-10: mutation-source inference secured

All 112 predictions are downloaded and match completion SHA-256 `daf472dc481629fdfe3eae16f8545a00af60a3b61c8ec07c1b04db93c0d94c92`. Costs are 8,990 generated tokens and 894.4476 seconds, including three 2,048-token capped outputs, all retained in accounting. The CLI observation timed out after success; remote hashes were checked and artifacts collected without rerunning inference. Local independent judging is active. The source-comparison wrapper rejects a real human checkpoint substituted for the mutation condition; its positive execution remains pending the completed mutation round.

## 2026-10-10: first paired source-transfer result audited

Mutation-source judging finds 13/112, with 84 accepted outputs, 11 invalid inputs, three malformed responses, and one runtime error. All 13 positives pass independent semantic checks and 20 normal-exit wrong-answer repeats. The singleton 1030_E finding lies outside the prior exhaustive popcount bound; a direct invariant establishes zero feasible subarrays for any one positive integer, and the bounded oracle now handles that case explicitly. Fourteen oracle tests pass.

Compared with human-source 10/112, the equal-weight problem-mean mutation-minus-human difference is +2.63 percentage points, descriptive paired 19-problem bootstrap 95% interval [-5.26, 10.53]. This includes zero. Actual generation is 8,990 versus 2,641 tokens and 894.4476 versus 263.5454 seconds, with identical prompt volume 132,877. Equal-example training consumed 175,098 versus 81,735 target tokens. No equal-budget or general source-advantage claim follows.

The source-comparison wrapper initially rejected the mutation condition because its storage label is `synthetic_mutation` while its condition name is `mutation`; the explicit mapping is corrected without changing checkpoints, datasets, judgments, or metrics. It now requires exact positive-finding audit coverage, matching inputs/expected answers, and 20 successful repeat checks per finding. A deliberately incomplete audit is rejected without producing output. The new audited report reproduces every metric and cost in the earlier computation exactly and binds both audit hashes.

## 2026-10-10: whole-example token-budget controls launched

Freeze commit `2915a3e` records four independent-base conditions, their selection procedure, expected exposure and verifier. All prepared bundle hashes and occurrence sums were checked locally. Two selector tests pass. Synthetic verifier fixtures pass for a consistent result and reject a missing repeated occurrence, reversed occurrence order and incorrect measured exposure; these fixtures are not training results.

Allocated `icips-token-controls-v1` (A100-SXM4-40GB, Torch 2.11.0+cu130), verified the frozen exposure counter, and launched human-target. Downloaded pretraining GPU tokenization matches the complete ordered occurrence list (661 occurrences, 221 unique examples, 59 tasks, zero exclusions). Its 77,408 target tokens leave 2,592 tokens below the 80,000 cap because the next complete example costs 4,312. Expected optimizer steps are 166. Training completion and evaluation remain pending. W&B `a0n8e9xj` preserves all four frozen bundles and preparation/hook evidence.

## 2026-10-10: human target-cap checkpoint verified; mutation target-cap started

Human-target completed 166 optimizer steps / one epoch, 448.5086 training seconds (459.7395 including final checks/saving), loss 0.9359544, peak allocated memory 20,620,321,792 bytes. The downloaded archive SHA-256 is `d2eb62db54ab57260a61205ad1b60164fd2fa898354f39d9628af11961b12d12`; adapter SHA-256 is `f8379a2fc66c0822189690c8480a7064a29f5ad47956aee86a440471cc69aa57`. Completion hashes, all ordered GPU audit rows, and measured exposure (661 forwards/examples, 991,085 full tokens, 77,408 target tokens) match exactly. All 504 adapter tensors are finite and 252 LoRA-B tensors are nonzero. Canonical verification: `reports/source-human-target-cap-v1.json`; W&B `2se8dyun`.

Prepared its common 112-request first-attempt evaluation after verifying the checkpoint; no inference result yet. The four-condition evaluation protocol was frozen before any new validation. The preparer rejects the old equal-example checkpoint. The comparison wrapper binds initial requests, final training reports and checkpoints, measured exposure, exact positive-audit coverage, and 20 normal-exit wrong-answer repeats.

Preserved the remote completed human bundle at `/content/source-human-target-completed-v1`, released model/trainer references, and installed the independently frozen mutation-target bundle. Mutation-target started from the original pinned base, with 266 included occurrences, zero exclusions and 67 planned steps. It does not continue the human adapter. The two full-token controls and all four transfer evaluations remain pending.

## 2026-10-10: mutation target-cap verified; human full-token control launched

Mutation-target completed 67 steps / one epoch in 196.7918 training seconds (197.8834 including saving/checks), loss 1.0139794, peak allocated GPU memory 23,901,016,576 bytes. The CLI observation timed out after the final step; the existing VM contained the completed artifacts, and no training restart occurred. The new archival script verified frozen inputs, completed hashes, steps and exposure before packaging. Downloaded archive SHA-256: `deb09f4ef16c8fe25b0afbb0acfe0f5cf1872b6cb6aa177b0d33e2dcaabc990f`. Adapter SHA-256: `2481337e80fc6568c19d5b7a21d98d402c88deea67dd70c4118f2fd7c66862dc`.

Independent local verification confirms every ordered GPU token-audit occurrence, all 504 finite adapter tensors and 252 nonzero LoRA-B tensors, and exact exposure: 266 forwards/examples, 442,456 full tokens, 78,267 target tokens. Canonical report: `reports/source-mutation-target-cap-v1.json`; W&B `rmlvdrg6`. Its 112-request first-attempt evaluation is prepared, with no inference outcome yet.

Preserved the completed remote bundle at `/content/source-mutation-target-completed-v1` and launched human-full independently from the original base. Expected human-full exposure is 664 occurrences, 999,821 full tokens and 81,759 target tokens over 166 steps. Mutation-full remains pending. These token-cap controls do not equalize optimizer steps, both token axes, or wall time.

## 2026-10-10: human full-token control verified; mutation full-token control launched

Human-full completed 166 steps / one epoch in 457.9928 training seconds (459.1455 including final checks/saving), loss 0.9598384, peak allocated GPU memory 20,619,537,408 bytes. A terminal CLI observation timeout did not terminate the training: the existing VM contained completed artifacts, which were verified and archived without restarting. Downloaded archive SHA-256: `b206e78a3a4d5e18e987bf887a24974c771a367c29eb1ca06ab54c15404b1452`; adapter SHA-256: `a0c6bfd6476be54e84972893a718f28a0c8bcb2b85a62643d93ddcb330eb0f06`.

All ordered token-audit occurrences, completion hashes, 504 finite adapter tensors and 252 nonzero LoRA-B tensors pass local verification. Actual exposure matches exactly: 664 forwards/examples, 999,821 full tokens and 81,759 target tokens. Canonical report: `reports/source-human-full-cap-v1.json`; W&B `zbfdohyp`. Prepared the common 112-request evaluation; no inference result yet.

Preserved the completed bundle at `/content/source-human-full-completed-v1` and launched mutation-full from the original pinned base. Its frozen expected exposure is 606 occurrences, 999,625 full tokens and 155,037 target tokens over 152 optimizer steps. The three completed checkpoints and this fourth run remain subject to common held-out inference, independent judging and positive-finding audits.

## 2026-10-10: all four token-budget training controls verified; evaluation started

Mutation-full completed 152 steps / one epoch in 442.0835 training seconds (443.2453 including final checks/saving), loss 0.8944711, peak allocated GPU memory 23,901,013,504 bytes. A brief one-thread CPU-only AdamW resume diagnostic ran in a separate process during this GPU training session; the recorded wall time includes that operating context. The downloaded archive SHA-256 is `6e1bfc3b471c4b89304e71b92e71527e45fdaa4d86690b430504492fe0b20898`; adapter SHA-256 is `18209157032639ca4e2f98e9a546531cd429275329cb998e458cb7020eb7ffc7`.

All completion hashes, ordered GPU audit occurrences and actual exposure match: 606 forwards/examples, 999,625 full tokens and 155,037 target tokens. All 504 adapter tensors are finite, and 252 LoRA-B tensors are nonzero. Canonical report: `reports/source-mutation-full-cap-v1.json`; W&B `xl1m40jg`. The completed-training summary binds all four checkpoints and measured exposures. No training loss is used to select among them.

Preserved the completed remote bundle at `/content/source-mutation-full-completed-v1`, released its model/trainer references, and started human-target inference on the same VM using `/content/source-human-target-completed-v1/result/adapter`. The frozen inference runner, requests, manifest and runtime adapter path are archived in `outputs/source-token-caps-v1/inference-bundles/human-target`. Its wrapper verifies the exact file hashes; the runner independently verifies the checkpoint and request hashes. The first predictions are being saved; inference completion, judging and finding audits remain pending. All four common first-attempt evaluation bundles are prepared.

## 2026-10-10: first token-cap inference secured

Human-target completes all 112 first-attempt validation predictions. The CLI observer reports a timeout after the completion message; the saved completion, predictions and metadata are independently checked without restarting inference. Archive SHA-256 `abbb65652096c081c895a03ab5cfe7978c048056df67c108b95d351553b92a14`, predictions `8fb57bec97065210a18dcad28c008531769516b280e823ebaa4cda208084af86`. The archive is downloaded, checked, and extracted locally; independent judging is running. No discovery result is claimed yet. The next mutation-target bundle passes its frozen hash and starts on the same A100 after the previous root is preserved and model references released. The inference archive helper is committed at `13c4086`.

Completed prediction archive and backup report: https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/070cl4xv. The next mutation-target run has generated its first nine predictions; no new training or validation score is inferred from this progress.

## 2026-10-10: human target-cap first attempt independently audited

The completed condition finds 16/112. All sixteen positives across ten tasks pass bounded independent semantic/constraint checks and twenty normal-exit wrong-answer repeats. Costs: 11,624 generated tokens, 132,877 prompt tokens, 1,134.2593 generation seconds, four capped actions. Other outcomes: 77 accepted, 13 invalid input, four invalid JSON and two candidate runtime errors. Canonical report `reports/source-human-target-cap-first-attempt-audited-v1.json`; W&B https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/tu631bvh. The paired mutation condition remains in inference; an 80-row prefix is backed up locally. No source contrast is claimed yet. Initial-SFT checkpoint uploads/reassembly for the forthcoming RL diagnostic overlapped the mutation inference; generation times describe observed shared sessions.

## 2026-10-10: mutation target-cap inference secured

All 112 predictions complete with 9,555 generated tokens, 132,877 prompt tokens, 942.1446 generation seconds and three capped actions. Archive SHA-256 `9f1102b9651356e1d1e9749aafa90948f714db9a9de474f9feb8f26770f29f95`, prediction SHA-256 `b5d3edbed5581a8e9f7cf197b0edefd26ec9fe58209474332dd133170daee92c`. The downloaded archive, metadata, completion and prediction hashes pass checks. Independent local judging is active; positive audits and the paired source contrast remain pending. W&B backup: https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/hne1glw0. The GPU is temporarily used for the primary study's successful resume diagnostic and first fresh training rollout; both full-sequence-cap evaluation bundles remain queued, with frozen settings unchanged.

## 2026-10-10: target-token-cap paired comparison complete

Mutation finds 4/112 and all four discoveries (1030E, 1053C, 1107D, 709E) pass independent checks and twenty repeat wrong answers. The comparison binds both complete training conditions, frozen validation manifests and exact audit coverage: human 16/112 versus mutation 4/112. Mutation-minus-human equal-problem mean is -10.9649 percentage points; descriptive paired whole-problem 95% interval [-21.9298, -2.6316], 10,000 draws over nineteen problems. An actual audit mutated to nineteen repeat wrong answers is rejected before writing a comparison.

Canonical report `reports/source-target-cap-validation-audited-v1.json`. This common target cap leaves unequal occurrences (661/266), optimizer steps (166/67) and full-token exposure (991,085/442,456). Five pooled-count differences come from 379A. Single seed and development selection apply; no general source-quality or equal-compute claim follows. Full-sequence-budget controls, repeated seeds and model-generated source comparisons remain outstanding.

Paired report, both findings audits, training reports and frozen evaluation config are archived at https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/vrrqf9sn.

## 2026-10-11: runtime loss before full-sequence validation download

The original Colab runtime is authoritatively absent. All trained adapters and completed target-cap validation responses/audits remain secured. Human full-sequence-cap inference printed 112 completed actions and 4,852 generated tokens, but its response artifact was not downloaded; no outcomes are available or judged. Measured generation seconds are unavailable. Mutation full-sequence-cap inference has not run. Preserve the original frozen input bundles and record a recovery/hardware amendment before replay. Do not count unavailable cost as zero. The primary repository holds `reports/colab-runtime-loss-20261011-v1.json` and the archived session history: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/llo4q7si. Local GPU diagnostics now pass, permitting a fallback while new Colab allocations are rejected.

The updated manuscript is synced to Overleaf and a fresh remote diff is clean. Overleaf compilation returns `unavailable` on two attempts; local Tectonic compilation succeeds, including BibTeX, and extracted PDF text confirms the lost-work/replay disclosure. The local PDF is generated from the synchronized source and is not committed.

After a successful primary-project compile showed the service had recovered, a further secondary Overleaf compile also succeeds and downloads the updated 240.1-KB PDF. Both manuscripts now have successful remote compilation. The earlier transient `unavailable` attempts are retained above.

## 2026-10-11: full-token recovery frozen and human replay running

`configs/source-full-local-recovery-v1.json` is committed before replay. Both original input archives and trained adapters are preserved. Separate local bundles retain every original request and manifest byte; only filesystem paths and runtime package installation (replaced by strict installed-version checks) change. Both full-token conditions use RTX 4090 Laptop / Torch 2.11.0+cu130 / BF16 / SDPA, with the original seeds and sampling settings. Human replay is running; mutation is prepared. The lost 4,852-token A100 run remains separate, with unknown seconds and no available judgments.

A new verifier binds exact input/output identities, the amendment, actual hardware and prior lost costs. Full-cap paired analysis now requires both recovery verification reports and preserves their hardware limitations and lost costs in its result. Re-executing the target-cap paired analysis yields exactly the previous final comparison, including every per-problem count and bootstrap endpoint. Positive full-cap verification remains pending completed inference. A syntax-only check caught and corrected an extra closing parenthesis in the new verifier before use.

Human replay completes 112 responses with 4,877 generated / 132,877 prompt tokens and 188.7879 generation seconds. Recovery verification passes, including original request/manifest bytes, checkpoint, GPU/Torch, seeds, coverage and action accounting. Full archive SHA-256 `733f4aebafff5163fc886792b9af7a142c31ce731071d97f19fc902163a4203f` is secured at https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/d1b3c8ji before local judging. Mutation full-cap inference is now active on the same GPU. Two negative fixtures made from the actual human artifact reject wrong hardware and a changed seed even after resealing the prediction hash. The original artifacts remain unchanged.

## 2026-10-11: affected human target discovered; comparisons are diagnostic

A follow-up to a new RL reference disagreement identifies one invalid human training witness on 260_B: `32--020120` contains no valid date, violating the official existence/unique-mode guarantee. The supplied validator checks only alphabet and length, and the historical harness reproduces a wrong-answer label despite invalidity. The matched 221-example human set contains this target once; both human token-cap materializations contain it three times. All six mutation witnesses for that problem pass the targeted constraint audit. The primary original-SFT GPU token audit confirms the bad target was included. A copied canonical audit is retained in `reports/prophecy-training-constraint-audit-v1.json`.

Existing results remain development diagnostics with independently audited validation findings; they are not a clean source-effect estimate. Both manuscripts and abstracts disclose the defect. The comparison exporter now includes the data-correction audit and diagnostic-only limitation. Corrective work will version new semantic checks, a valid repaired witness, symmetric matching and retraining; no frozen source records are edited in place. Further online updates are held while the overall research goal continues.

Mutation full-cap inference completes all 112 responses, 2,341 generated tokens and 107.4203 seconds, with matching local hardware. Its complete archive is secured at https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/8zi2qv3h; recovery verification passes. Human judging completes with fourteen provisional positives and starts independent semantic/20-repeat audits. Mutation judging remains active. Neither count is yet a completed audited paired full-cap result.

All fourteen human full-cap positives pass independent bounded semantic checks and twenty normal-exit wrong-answer repeats each. These retain the known training-target defect and are labeled diagnostic findings. A valid repaired target for the defective 260_B human program also passes its independent constraints and twenty repeat checks in the primary repository; corrected source materialization and retraining have not yet occurred.

## 2026-10-11: full-cap paired diagnostic closed out

Mutation full-cap judging finds six positives, all passing independent semantic checks and twenty normal-exit wrong-answer repeats. The complete audited pair is human 14/112 versus mutation 6/112. Mutation minus human equal-weight problem mean is -7.0175 percentage points; descriptive paired whole-problem bootstrap 95% interval [-13.1579, -1.7544], nineteen problems and 10,000 draws. Canonical `reports/source-full-cap-validation-diagnostic-audited-v1.json` binds both inference recovery checks and all twenty positive audits, preserves the 4,852-token lost human run with unknown seconds, and labels the known human training-target defect explicitly. Removing the lost-cost record from a copied verification report is rejected before comparison output. This closes out historical diagnostics, not corrected-data efficacy.

The complete paired diagnostic, both recovery checks, all positive audits, omitted-cost rejection evidence and data-defect disclosure are archived at https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/8fwq1xh3.

## 2026-10-11: first broader semantic review and staged witness correction

Twenty-five further training problems receive a focused statement/validator review, with content hashes and enforcement notes in the primary repository. Three additional gaps are reproduced with actual supplied validators: 1506_F admits unreachable same-layer targets; 331_D2 admits a campus bound of 1001 despite D2 limits of 1000; 147_B admits 301 rooms despite the restored official limit of 300. All 23 stored human/mutation witnesses on these three tasks pass the specific supplements. 1311_C omits a per-letter answer bound, but the existing 8192-byte input cap proves total presses below that bound; changing the cap requires revisiting this conclusion.

Fifteen targeted tests pass, including agreement between the triangular delta criterion and exhaustive tiny paths. Twenty-five new reviews plus the existing 260_B audit leave 49 training tasks. The source-hash-bound 260_B repair overlay is materialized into separate candidate exports: 440 human / 223 mutation rows, with exactly one human target and its witness hash changed. An independent comparison confirms unchanged prompts/program identities and all mutation rows. Implemented supplements check 22 human and 13 mutation rows. Both manifests are explicitly not training-ready; matching, tokenizer exposure and broader review remain outstanding. The original online data hold is unchanged.

Focused review reports, reproduced omissions, exact first-audit helper bytes, correction overlay and both staged candidate datasets are archived at https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/z83i9yb4. This artifact retains the distinction between reviewed guarantees, implemented supplements and pending whole-dataset work.

## 2026-10-11: hack-domain distinction and four verified repairs

Eighteen further training problems receive focused statement/validator source review (`semantic-static-review-batch03-v1.json` in the primary repository), bringing coverage to 44/75, with 31 remaining. The official 1236A statement permits general contest inputs with 1..100 cases but restricts submitted hacks to one. The supplied validator admits multiple cases. Three human witnesses and one mutation witness use multiple cases; these are general-domain wrong answers, not evidence of valid single-case hacks.

The new executable audit extracts each original case separately and finds a single-case counterexample for every affected program. All four replacements pass the supplied validator, an independent enumeration of feasible counts of the two operations, both content-addressed references, and twenty normal-exit wrong-answer repeats. Seven local tests supplement the prior fifteen: the count oracle agrees with recursive state search on all 1,331 triples in [0,10]^3, and shape/domain checks distinguish general inputs from hacks. All 22 pass. No final-test execution or training occurred.

The new supplement enforces the stated single-case hack domain for future corrected protocols. Historical data are unchanged; the v1 candidate exports also contain these multi-case witnesses and require further correction. Repair evidence and progress are archived at https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/dzo77w3o. New exports, matching/tokenizer audits, the remaining reviews and retraining are still required.

## 2026-10-11: focused review complete and corrected cohort rebuilt

The final31 focused statement/validator reviews identify no additional omissions. Coverage is exactly75 training problems with no duplicates or omissions, using the previously verified formula-image repairs where needed. This is not a formal proof of all validators. The v2 repair overlay combines four human and one mutation replacement for unchanged source programs. New candidate exports contain440 human and223 mutation rows. Exact tokenization retains438/440 human and223/223 mutation rows. Deterministic matching again selects221 examples per source on59 problems; a separate identity comparison verifies all442 selected programs match the historical cohort. Corrected per-pass target tokens are27210 human and58331 mutation; total tokens332673 and365048. Equal examples remain unequal token exposure.

The first token reports (v2) mistakenly defaulted descriptive prompt metadata because candidate manifests inherit it by parent hash. Revised v3 audits verify the parent manifest and correctly record public_pass and the statement-repair hash; every per-row token count and eligibility is unchanged. The first matching attempt stopped at a report-writing Path type error after writing candidate files; its incomplete directory is preserved and the fixed script ran into a fresh canonical directory. Three resealed negative fixtures (omitted required repairs, duplicate source, mismatched witness hash) are rejected before export creation. Training remains held pending full validator replay and a corrected training protocol.

Full replay subsequently completed: all663 corrected inputs across75 training tasks pass supplied validators and applicable semantic supplements, with zero failures. Independent export comparison confirms only the five intended targets and witness hashes changed. Canonical evidence and all four candidate datasets are archived at https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/0uo95j5p. New corrected training/reward protocols and fresh runs remain required; no old online update was resumed.

## 2026-10-11: corrected data promoted and fresh SFT launched

The promotion script verifies coverage/report hashes, every candidate identity and witness against the663-row successful validator replay, supplemental checks, input byte limits and tokenizer provenance. It creates four separate supervised exports without changing historical artifacts. A new full-human recipe retains the original seed, three epochs, LoRA16/alpha32, learning rate1e-4, accumulation4, BF16 and8192-token no-truncation limit. Expected exposure is1314 examples/forwards,1880442 full tokens and177996 target tokens, with330 optimizer steps. Initialization is the pinned fresh Qwen3-4B base, not an affected checkpoint.

The local GPU was occupied by a different project, so it was left alone. Colab successfully allocated A100-SXM4-40GB with Torch2.11.0+cu130. The recipe and runtime wrapper were committed and pushed as primary6030705 before launch. `icips-corrected-sft-v2` is server-confirmed BUSY executing the frozen wrapper; local CLI handle54260 writes outputs/sft-human-semantic-v2/colab-training.log. This is launch evidence, not completion or efficacy. Frozen bundle/request and promotion evidence: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/vk1wz73l. The old online data hold remains active; corrected RL needs a separately frozen reward/training protocol after verified corrected SFT.

## 2026-10-11: corrected reward judge and integration check

Added a separate SemanticVerifiedJudge without changing historical VerifiedJudge. The8192-byte cap precedes parsing, preserving the1311_C constraint argument. Known invalid semantic inputs produce invalid_input with zero downstream executions; passing a supplement still requires the original validator, references and output checker. Unreviewed tasks are rejected before component compilation. Eleven new tests plus the prior22 pass (33 total). A real sandbox260B integration rejects32--020120 and accepts the verified01-01-2013 replacement as a normal-exit wrong answer from the same candidate.

The versioned corrected reward runner binds its code, supplemental code, review/validator evidence and allowed promoted source manifests, and verifies the original construction parent for reference/source provenance. The old runner and held online protocol are unchanged. This new runner has syntax checks but has not yet processed a complete fresh rollout batch; that integration remains required before corrected RL updates. Evidence: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/z5lns437. Corrected SFT is server-confirmed BUSY and has emitted training losses through at least step72/330; no completion or validation result is claimed.

## 2026-10-11: epoch-one recovery backup and final verifier prepared

Corrected SFT continues on the same A100 session, with observed losses through at least step171/330. The checkpoint at step110/epoch1 was downloaded without interrupting training. Its110 logged losses,504 adapter tensors and504 optimizer states pass finite/step checks; all252 LoRA B tensors are nonzero. Scheduler, RNG and training arguments are also retained, but resume equivalence is not yet tested. W&B recovery artifact: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/4mlpc6ac. This is not the selected endpoint.

A separate completion verifier and remote archive script are prepared and syntax-checked. The verifier will require exact dataset/token/exposure hashes,330 finite logged steps and all504 expected adapter names/shapes before declaring training complete. The final endpoint is still running; independent validation remains outstanding. No new scientific result requires a manuscript claim at this backup milestone.

## 2026-10-11: corrected validation protocol frozen

The initial corrected SFT validation pass is frozen before training completion: the same112 validation programs across19 problems, exact existing first-attempt requests/states, generation settings, seed and inference/judge script hashes. The preparer requires the independently verified final330-step corrected checkpoint and binds its adapter hash into a new manifest. It preserves episode state for subsequent four-attempt controls. An actual negative invocation using the epoch-one backup is rejected before creating any inference export. The final model has not yet been evaluated; final test remains untouched.

The epoch-one W&B upload is now confirmed complete (10 artifact files), retaining adapter, optimizer and recovery state. The existing SFT run has emitted losses through at least step245/330. The new protocol/preparer are ready for the verified final result, rather than an intermediate checkpoint.

## 2026-10-11: corrected SFT final checkpoint verified; validation launched

The original training CLI completed successfully at330 steps/epoch3. The downloaded126216748-byte result archive matches remote SHA256 e1f3c4fcbda7a36f85c063341dafd8e86e8a6860ae0c4ef554162f5943961420. Independent verification passes exact GPU tokenization,438 included/2 excluded examples on75 tasks,1314 forwards/examples,1880442 input tokens,177996 completion tokens,330 finite logged losses,504 expected finite adapter tensors and252 nonzero B tensors. Trainable parameter accounting also matches. Training seconds911.389974; peak allocated20620501504 bytes. The final adapter is b33e4423f655f47be776e08601ed782256de5c01bd47943bff329d41d3d8d831. W&B final report/history/archive upload: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/b7gq8s9y.

The verified result passes the pre-frozen validation preparer. Exactly the existing112 first-attempt requests are retained under outputs/episodes-sft-semantic-v2/round-000. Input archive SHA256 eb18bc667441a19cd7bd459ceee3cf947a6c8b4821d241c57792587446d555c4. The hash-checking runtime wrapper was committed as576d6a6 before launch; it runs the unchanged inference script and archives completion outputs. Existing A100 session icips-corrected-sft-v2 now executes validation, CLI handle47182, log outputs/episodes-sft-semantic-v2/round-000/colab-inference.log. No judged validation outcome or efficacy claim yet; no final-test execution. Old RL updates remain held until a separately frozen corrected protocol is ready.

Final corrected SFT W&B upload completed successfully (7 artifact files plus330-step history). Both remote PDFs compile with the verified training measurements; validation generation has started on the existing session.

## 2026-10-11: corrected inference preserved and source replication launched

Corrected SFT validation inference is complete and independently checked: 112 ordered responses across 19 validation problems, 3,430 generated tokens, 132,877 prompt tokens, 344.8 generation seconds and no token-cap truncations. The downloaded archive matches the server SHA-256. The CLI reported an observation timeout after successful server completion; no responses were regenerated. Execution judging is running, and all positive findings still require independent semantic and repeat audits. [Inference artifacts](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/3e0kgtq0).

Corrected matched-source training is running sequentially on a second A100 (`icips-source-semantic-v2`), starting each condition from the pinned fresh base model. Frozen inputs use 221 examples on 59 common tasks per source and the same three-epoch, 168-step recipe. Planned exposure is 81,630 human versus 174,993 mutation target tokens, and 998,019 versus 1,095,144 total input tokens. Equal examples do not equalize tokens. The input bundles and root-only trainer adaptations are archived in [W&B](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/7eycxdin); endpoint verification and common validation remain pending.

The corrected matched human-source endpoint is downloaded and independently verified: 168 steps over three epochs, 663 example forwards, 998,019 input tokens, 81,630 target tokens, 504 correctly shaped finite adapter tensors and 252 nonzero LoRA B tensors. Training took 471.9 seconds. Adapter SHA-256 is `5c0114c3dbb0e9f375afc1975e1ba30aa2728f1930f803a279d0450ffbb5302e`. The mutation condition is now training from a fresh base on the same A100. [Human endpoint artifacts](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/m2nacadc). No source-validation comparison is yet available.

## 2026-10-11: corrected baseline first attempt independently audited

Corrected full-human SFT first-attempt validation is complete and audited: 14/112 verified wrong answers across nine of 19 problems; 82 accepted responses, 14 invalid inputs and two candidate runtime errors. All 14 positives pass independent constraint/expected-output checks and 20 normal-exit wrong-answer repeats. Generation used 3,430 tokens and 344.8 seconds. This is a single-seed development baseline, not a demonstrated gain over a control. [Audited evidence](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/16yc85lo).

The corrected matched-source first-attempt validation protocol is frozen before inference. It preserves the same 112 requests, generation settings and seed; only independently verified final 168-step endpoints are eligible. Actual intermediate-checkpoint and wrong-condition fixtures are rejected before output creation. Human inputs are prepared; mutation preparation follows endpoint verification. [Frozen validation evidence](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/0m1g5dup).

## 2026-10-11: corrected source endpoints verified and paired inference launched

Both corrected matched-source endpoints are now downloaded and independently verified: each completed 168 steps and 663 example forwards on the same A100 from the same pinned fresh base and seed. Human exposure is 998,019 input/81,630 target tokens; mutation exposure is 1,095,144 input/174,993 target tokens. Training took 471.9 and 491.4 seconds respectively. Both have 504 correctly shaped finite adapter tensors and 252 nonzero LoRA B tensors. [Human archive](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/m2nacadc), [mutation archive](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/6kh6kaj2).

A local verifier initially rejected mutation because it compared the condition alias `mutation` to the canonical dataset label `synthetic_mutation`. The separately versioned fix changes only that mapping, passes on both endpoints, and reproduces the original human verification exactly apart from the verifier hash. The frozen validation protocol has an explicit verifier-only amendment; training data, recipes, checkpoints and inference settings are unchanged.

The training kernel was restarted after endpoint downloads and verification to release retained model memory. The same VM retains both adapters and frozen inputs. The paired validation runner is launched; local inference verification, judging and independent positive-finding audits remain required.

## 2026-10-11: corrected online schedule and resume check

The corrected online RLOO protocol is frozen for 32 rounds, 32 groups per round and four actions per group (4,096 fresh actions total), with the matched-success NLL control retaining its own optimizer state. The reward-independent schedule covers all 75 eligible training problems and 438 sources. Fresh tokenization of the promoted corrected export matches all prior per-row counts. Initialization is the independently verified corrected SFT endpoint; the semantic reward protocol and learning implementations are hash-bound. An isolated full-model save/reload/optimizer-resume diagnostic is launched on a separate A100 before any research update. [Frozen schedule and diagnostic inputs](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/y86vslum).

Corrected matched human-source inference completed and is independently verified: 112 responses, 2,576 generated tokens, 132,877 prompt tokens, 257.8 generation seconds and no truncations. Its archive is downloaded and saved in [W&B](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/gh4spwqg); local judging is running. Mutation inference continues on the same A100. Source performance and comparison remain pending.

The new A100 rejected two full-archive uploads with TLS EOF. Checksummed 16 MiB chunks transferred successfully and reconstructed the identical 126,216,748-byte checkpoint archive before diagnostic launch. No model training was repeated during transport recovery.

The first diagnostic CLI lost its connection during its own setup before dispatching the script; server status remained idle at the completed assembly step. Retrying on the same VM retained all input hashes and overwrite guards. The retry printed the diagnostic start marker and began fetching the pinned base weights; completion remains pending.

## 2026-10-11: corrected resume verification and audited human-source endpoint

The corrected full-model resume diagnostic has completed and is independently checked: saved/reloaded weights, optimizer moments and pre-update log probabilities agree exactly, and no-signal steps preserve state. The downloaded archive matches its server hash and contains 504 finite adapter tensors and 504 finite optimizer states. These synthetic diagnostic updates are excluded from research training. The first frozen 128-action corrected-policy rollout is launched from the untouched corrected SFT endpoint; no research optimizer update has executed. [Resume evidence](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/5q0i8q0u).

Corrected matched human-source validation is complete and audited: 14/112 discoveries, all independently checked and reproduced as 20 normal-exit wrong answers. Generation used 2,576 tokens and 257.8 seconds. [Audited human-source result](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/m5tu9f5l). Mutation validation is still executing; its CLI disconnected, but read-only Jupyter API inspection confirms the kernel is busy and byte-identical prefix growth confirms progress. Eighty completed responses are backed up. The CLI status label derives from local process tracking and must not be treated as authoritative kernel execution state.

## 2026-10-11: corrected paired source validation and complete RL samples

Corrected equal-example source validation is complete and independently audited: human 14/112 versus mutation 12/112. All 26 positives pass independent input/output checks and 20 normal-exit wrong-answer repeats. Mutation minus human has a problem-mean difference of -1.75 percentage points, with descriptive paired-bootstrap 95% interval [-8.77, 5.26] over 19 problems. This single-seed development result does not establish a source advantage. Human/mutation generation uses 2,576/13,787 tokens and 257.8/1,362.4 seconds; five mutation responses reach the cap and remain charged. Training target exposure also differs (81,630/174,993). Corrected token-budget controls and repeated seeds remain outstanding. [Audited comparison](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/od7p5mr9).

The first corrected RL sampling batch completes all 128 actions, using 9,186 generated tokens. Its archive and preserved prefix match exactly and are saved in [W&B](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/75340wyy). Corrected semantic judging yields 38 wrong-answer rewards among 128 eligible actions (15 mixed, 14 all-zero, three all-one groups). These are training signals, not independently audited validation findings. No corrected research optimizer update has completed. The detached paired-update launcher preserves separate branch outputs and refuses retries over existing state; 22 targeted provenance/judge/subprocess tests pass. The source-study A100 is released after both checkpoints and inference outputs were archived; the RL A100 remains allocated for the next updates.

## 2026-10-11: first corrected paired update verified

The first corrected online round is complete and independently verified for both branches. RLOO uses 128 sequences (60 with nonzero advantages); success-NLL uses the same 38 positive sequences and 979 completion tokens. Both perform one optimizer step on the A100, taking 46.2 and 21.5 seconds. Each endpoint has 504 finite changed adapter tensors and 504 correctly mapped finite AdamW states. All 979 shared pre-update token log probabilities agree exactly. Both complete archives match their remote hashes and are saved locally; [W&B evidence](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/dmybeykc) is fully synced, including both complete checkpoint/optimizer archives. These are training checks, not validation efficacy or the fixed 32-round endpoint.

The next fresh 128-action batch is sampling from the verified RLOO checkpoint. Wrong-round parents and the original SFT adapter are rejected before preparing outputs. The first client launch failed during DNS/bootstrap; no remote worker log existed. A guarded retry launched the sampler, and two completed actions were observed. Existing logs prevent duplicate launches. No final-test execution has occurred.
