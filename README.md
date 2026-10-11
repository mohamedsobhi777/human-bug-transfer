# From Synthetic Bugs to Human Mistakes: Transfer in Counterexample Generation

**Status:** corrected equal-example human and mutation models are trained and independently verified (221 examples each across 59 tasks). Both completed the same 112-program first-attempt validation inference. All positive findings are independently audited: human 14/112 versus mutation 12/112. The problem-mean difference is inconclusive (95% descriptive interval includes zero); mutation inference uses 5.35 times as many generated tokens. All four corrected token-budget models are trained and verified; their common 112-program validation is resuming after a confirmed runtime loss, with preserved responses, exact checkpoint restoration and automatic local backups. The corrected target-token comparison is fully audited: human 11/112 versus mutation 6/112, with a descriptive problem-level interval that includes zero. The full-token comparison remains unfinished. Repeated seeds and broader evaluation remain outstanding. See [current status](docs/status.md).

**Data correction (2026-10-11):** focused review of all 75 training problems led to four human-witness repairs and one mutation-witness repair on 260B and 1236A, preserving program identities. All 663 corrected candidate inputs pass the supplied validators plus applicable semantic supplements. New runs use separately versioned corrected exports; earlier runs remain development diagnostics. Further updates under the historical online protocol remain held.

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
