# Current state — 2026-10-10

Both private repositories and Overleaf manuscripts are maintained. No transfer training has started.

The shared CodeContests+ pool has 121 metadata-eligible tasks (78 train / 20 validation / 23 test), excluding the three development tasks. The first 12 training tasks yielded 72 human-source bugs that pass public examples and have independently checked wrong-answer witnesses. Cross-partition exact sources are quarantined. Shared validation construction has begun; final-test programs remain untouched.

The AST mutation pipeline produced 603 proposals from verified accepted parents on these same 12 tasks. It records source/parent hashes, edit locations, and operators. Three mutation tests pass. Verification completed: 37 retained mutations on 10 tasks, out of 481 considered proposals. Two tasks yielded no qualifying mutation. The common-problem audit selects 37 examples per source; matching token volume and difficulty remains outstanding. See `reports/matched-sources-initial-v1.json`.

Next: construct model-generated bugs, expand coverage, and match source conditions by problem and training volume. SFT/RL, held-out evaluation, comprehensive benchmarks, and the demo remain outstanding. See the shared repository's `docs/status.md` for the execution roadmap.

Mutation-construction W&B run: https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/yqydxr4e

The shared validation audit found a concrete missing solvability constraint in the 1291_E validator; that task remains excluded. Validator acceptance is not a complete validity proof. Constraint auditing remains necessary before final benchmark claims.

Expanded source construction: the remaining human batch finished, bringing the shared pool to 441 records on 75 training problems. Another 2,975 mutation proposals were generated from the 63 newly verified reference parents. Verification is running in the primary repository at `outputs/verified-mutations-rest-v1`, using frozen generator arguments from the original human run to keep candidate test inputs comparable despite the parser repair. Results and matched selection must be recomputed after that batch completes.
