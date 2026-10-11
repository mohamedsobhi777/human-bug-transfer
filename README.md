# From Synthetic Bugs to Human Mistakes: Transfer in Counterexample Generation

**Status:** verified human and mutation pools constructed; symmetric stability and tokenizer filtering yields 221 examples per source on 59 tasks. Both equal-example source training runs are completed and verified; the first common held-out validation is complete. The first audited comparison finds 10/112 (human) and 13/112 (mutation), with uncertainty including zero and unequal token exposure; the subsequent common target-token-cap comparison finds 16/112 versus 4/112, favoring human training in that single-seed condition. The recovered full-sequence-cap diagnostic finds 14/112 versus 6/112, with all positives independently audited. A subsequently identified invalid human training target requires corrected-data replication; broader controls remain outstanding. See [current status](docs/status.md).

**Data correction (2026-10-11):** a statement-level audit found one invalid human training witness on 260B that the supplied validator and agreeing references accepted. It appears in the trained human conditions. Preserve existing results as development diagnostics; further online updates are held while semantic checks, corrected data and replication are prepared. Independently audited validation discoveries are not silently removed or relabeled.

## Research question

Which training bug sources produce counterexample generators that generalize to real human mistakes on unseen problems?

## Projects

- Private code repository: https://github.com/mohamedsobhi777/human-bug-transfer
- Overleaf manuscript: https://www.overleaf.com/project/6aca307b83c2fdefd7a61ae4
- Research protocol: [docs/research-plan.md](docs/research-plan.md)
- Experiment record: [docs/experiment-log.md](docs/experiment-log.md)
- Update workflow: [docs/workflow.md](docs/workflow.md)

## Layout

`paper/` contains the LaTeX manuscript and bibliography. `docs/` contains the protocol, decisions, and experiment history. `scripts/` implements source auditing, mutation construction, and matched selection. Training exports use the pinned shared harness.

## Scope

This paper studies data provenance and transfer, not a new RL algorithm. It is conditional on a substantial independent dataset or empirical finding; otherwise the study should be folded into the primary paper.

## Publication status

The manuscript uses a standard article layout for drafting. It is not yet formatted for conference submission. Author names and affiliations have not been supplied. The abstract is prospective and must be revised from verified results before submission.

No public license has been selected yet. Dataset and model licenses will be checked before redistribution. A public demo and open-source release are planned for later.

## Current executable work

See [source-study protocol](docs/source-study-protocol.md) and [measured source audit](reports/source-audit.json). The audit identifies paired C++ source pools and quarantinable exact-label conflicts.

Experiment tracking: https://wandb.ai/mohamedsobhi777/human-bug-transfer
