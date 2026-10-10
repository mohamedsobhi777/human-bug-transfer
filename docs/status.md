# Current state — 2026-10-10

Both private repositories and Overleaf manuscripts are maintained. No transfer training has started.

The shared CodeContests+ pool has 121 metadata-eligible tasks (78 train / 20 validation / 23 test), excluding the three development tasks. The first 12 training tasks yielded 72 human-source bugs that pass public examples and have independently checked wrong-answer witnesses. Cross-partition exact sources are quarantined. Held-out programs have not been executed.

The AST mutation pipeline produced 603 proposals from verified accepted parents on these same 12 tasks. It records source/parent hashes, edit locations, and operators. Three mutation tests pass. Proposals are being checked by the shared eligibility harness; they are not yet training examples.

Next: finish mutation verification, construct model-generated bugs, expand coverage, and match source conditions by problem and training volume. SFT/RL, held-out evaluation, comprehensive benchmarks, and the demo remain outstanding. See the shared repository's `docs/status.md` for the execution roadmap.
