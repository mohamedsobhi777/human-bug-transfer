# Source-transfer study: execution plan

## Corrected execution status — 2026-10-11

The construction and first-run sections below preserve the historical protocol. Their original targets and counts are superseded for new experiments by the corrected exports in the companion repository. Focused review of all 75 training problems repaired four human witnesses and one mutation witness without changing source identities; all corrected inputs pass the supplied validators and applicable supplements.

The corrected equal-example comparison is complete: human 14/112 versus mutation 12/112, with all positives independently audited and a descriptive problem-level interval that includes zero. All four corrected token-cap models are trained and independently verified. Their common first-attempt validation is running under `configs/source-token-cap-semantic-validation-v2.json`. Report the target-token and full-sequence-token contrasts separately, including realized exposure and inference costs; do not select a source ranking from whichever budget looks favorable.

The corrected comparison implementation is `scripts/compare_semantic_token_cap_validation.py`. It requires verified corrected checkpoints and predictions, exact first-attempt provenance, and complete independent positive-finding audits with twenty normal-exit wrong-answer repeats. Its statistical calculation uses the unchanged shared episode comparison. Historical completed rounds are rejected before analysis. For the recovered conditions described below, invoke it through `scripts/compare_semantic_token_cap_recovery_v3.py`, which additionally requires recovery verification and extra cost accounting.

### Confirmed runtime-loss recovery

The original human target-token condition is complete and independently audited at 11/112 discoveries. Its full original inference is retained and must not be replayed. The source A100 subsequently disappeared from the server assignment list. Mutation target-token inference logged 112 responses, but its original archive was lost before download; only the first 71 responses are retained. At least nine human full-token responses were also lost. Further full-token work before loss is unknown.

`configs/source-token-cap-semantic-recovery-v3.json` freezes the recovery policy. Preserve the 71 mutation-target responses byte-for-byte; infer only its unavailable 41 responses and the unavailable full-token conditions. Restore exact trained checkpoints, use the original ordered requests and per-request seeds on the matching A100/software environment, and record mixed provenance. Matching the recipe does not establish equivalence to the unavailable original responses. The runner never overwrites an existing output or automatically replays a failed partial run. Read-only response and completed-archive collectors run separately; a failed observation is not permission to restart inference.

Each recovered condition must pass these stages in order:

1. Collect the complete five-file recovery archive and verify its receipt, prefix bytes, and request binding.
2. Run the unchanged `scripts/verify_semantic_token_cap_inference.py` on the original round-000 manifest and recovered result. Save its usual `source-{condition}-cap-semantic-inference-verified-v2.json` report.
3. Run `scripts/verify_semantic_cap_recovery_v3.py` with that report and the same result. Save `source-{condition}-cap-recovery-inference-verified-v3.json`. This checks recovery provenance independently, including exact archive contents and additional known lost-work costs.
4. Use the unchanged shared execution judge, independently audit every positive, and require twenty normal-exit wrong-answer repetitions per positive.
5. Invoke `scripts/compare_semantic_token_cap_recovery_v3.py` separately for target and full budgets. It rechecks recovery evidence before delegating to the frozen paired comparison and attaches additional cost accounting.

Known lost generation includes 7,461 mutation-target tokens and at least 260 human full-token tokens. Report these in addition to the retained response costs; missing work and generation wall times remain unknown. Six execution/archive checks and an actual missing-recovery-evidence comparison rejection pass. Both recovered mutation-target and human-full inference pass complete inference and independent recovery verification. The target-token paired comparison is complete and all 17 positives are independently audited: human 11/112 versus mutation 6/112, with mutation-minus-human difference -4.82 percentage points and descriptive 95% problem-bootstrap interval [-10.53, 0.88]. This is inconclusive single-seed development evidence. The human full-token condition is being judged; mutation full-token inference and the audited full-token comparison remain pending.

Model-generated sources, repeated seeds, broader benchmarks, near-duplicate analysis and release/demo work remain open. The third source must use a versioned generator and preserve all generation/filtering costs; generated mistakes require the same independent witness and public-example gates as the other sources. A separate paper remains conditional on an independent contribution.

## Initial audit result

The first CodeContests training shard contains 272 problems with both correct and incorrect C++ source pools, before compilation or witness verification. Exact source hashing identifies four C++ program hashes assigned both correct and incorrect labels within the same problem, across three problems. These are conflicts in dataset labels, not proof of original judge errors; compilation settings, verdict types, and source collection may explain them.

Policy: quarantine conflicting labels before source construction and verify every retained wrong program with a valid wrong-answer witness. Do not train directly on imported verdict labels.

## Controlled source construction

1. Use a common problem pool for all source conditions.
2. Select and verify correct seed programs independently of test performance.
3. Produce bounded, reproducible source mutations with operator IDs and parent hashes. Mutations that fail compilation are a separate outcome, not semantic bugs.
4. Generate candidate mistakes with a versioned model/prompt and record token cost. Do not assume generated code is incorrect; require witnesses.
5. Sample human incorrect sources from the same problems, deduplicate, quarantine conflicting labels, and require passing all valid public examples before retaining a nontrivial wrong-answer candidate.
6. Match samples per problem and report both example-count and token-budget controls.
7. Split by problem before training; final human evaluation programs cannot appear in any training source.

Completed construction contains 441 human and 225 mutation records across 75 and 60 tasks respectively, before stability screening. Equal-count matching before stability filtering yields 223 examples per source on 60 tasks. Human repeat screening retains 440/441 records; mutation screening retains 223/225. Symmetric tokenizer filtering and matching yield 221 examples per source on 59 tasks. Both controlled training conditions are complete and independently verified; first-attempt human-source validation is audited, and mutation-source validation is being judged. No paired source-effect result exists yet. The initial three-task pilot is separate infrastructure development.

## Shared code

Use `configs/source-study.json` to identify the harness revision. Run the shared environment's `scripts/audit_data.py`, then:

```bash
python3 scripts/audit_sources.py --manifest ../counterexample-search-rl/data/manifests/train-shard-00000.json
```

The source audit uses only standard Python and stores aggregate/per-problem counts, not contestant source code. Updating the shared harness pin must be intentional and recorded in the experiment log.

## AST mutation implementation

`src/bugtransfer/mutations.py` uses pinned tree-sitter C++ parsing to locate binary operators and small numeric literals. Each proposal changes exactly one syntax location and records parent/source SHA-256, byte offsets, old/new tokens, and operator family. Comments and string literals (including raw strings) are not edited. Parse-error parents are excluded. Compilation and public-example/failure-witness checks occur downstream; no proposal is automatically labeled a bug.

After the shared verified pool is ready:

```bash
uv sync --extra dev
env -u PYTHONPATH uv run pytest -q
uv run python scripts/propose_mutations.py --verified-pool ../counterexample-search-rl/outputs/verified-pool-v1 --problem-pool ../counterexample-search-rl/data/pool --output outputs/mutation-proposals-v1
```

## First source-construction batch

The 12-task batch proposes mutations from one verified accepted parent per problem, using one binary-operator or small-integer edit. Its 603 proposals are not 603 verified bugs. This narrow mutation family and single-parent design are explicit limitations; they must not stand in for all synthetic errors. The matched-source audit selects equal counts on common problems deterministically by source hash. This controls problem coverage and example counts only, not token volume or difficulty. Model-generated sources and equal-token controls remain required for the intended study.

The expanded mutation pass uses `configs/training-generator-commands-v1.json` in the shared repository. It preserves the argument lists used by the original human construction before the seeded shuffle and eight-command cap. The parser repair changes the lists for three training problems (425_A, 1391_C, 1369_D), so silently using the new lists would change this part of the source-construction comparison. All arguments still run directly in the generator sandbox, never through a shell.

Future exports use the shared content-addressed statement repairs and the same public-pass-aware prompt for both sources. See the shared `docs/repaired-training-protocol.md`. The initial SFT development comparison jointly changed no training-source condition and is not evidence about human-versus-mutation transfer.

The token-eligible selection is frozen in `reports/matched-sources-token-eligible-v1.json`: 221 examples per source on 59 tasks. Human/mutation target volumes are 27,245/58,366 tokens. Equal-example runs must be labeled accordingly; equal full-token and target-token controls are separate conditions, not implied by matching example counts.

## Frozen first equal-example training pair

Use the matched repaired-statement exports with 221 examples each on 59 identical training problems. Reauditing the exact tokenizer finds zero context exclusions for either source. Initialize each condition independently from the pinned Qwen3-4B base (not the full-human SFT adapter), using seed 20261010, rank-16 LoRA, learning rate 1e-4, accumulation four, and three epochs. Select the final checkpoint before validation, using the existing shared SFT recipe. Separate configs pin dataset/manifest hashes and expected coverage; the shared trainer aborts if coverage differs.

The human condition has 332,708 full / 27,245 target tokens per epoch; mutation has 365,083 / 58,366. Instrument actual training forwards rather than describing dataset totals as measured compute. The frozen three-epoch expectation is 663 examples, 998,124 full / 81,735 target tokens for human and 1,095,249 / 175,098 for mutation. A mismatch invalidates the run. This is an equal-example comparison, not equal tokens, difficulty, or a complete source study. Model-generated sources, equal-token controls, repeated seeds, and held-out evaluation remain required.

The harness pin advances from 9008fc3 to 01130ea to include strict training-coverage guards and measured token exposure. Training bundles preserve exact trainer bytes and hashes. This update does not change prior construction or matched selections.

## Frozen source-comparison checks

`scripts/compare_source_validation.py` binds both completed first-attempt states to `configs/source-validation-v1.json`, checks their original round hashes and independently verified training-report hashes, and requires the expected checkpoint for each source. It rejects a human checkpoint supplied as the mutation condition. The training recipes must match except for source identity, dataset/manifest hashes, and token exposure. It then uses the shared problem-cluster comparison with human as control and mutation as treatment. The wrapper also requires exact positive-finding audit coverage, independent expected tokens, and 20 successful wrong-answer repeats per finding, and binds both audit and judgment hashes. An incomplete 19-repeat audit is rejected before writing a comparison. Equal examples do not imply equal input or target tokens.
