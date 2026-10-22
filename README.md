# From Synthetic Bugs to Human Mistakes: Transfer in Counterexample Generation

**Status (2026-10-21):** all experiments for the ICIPS 2026 manuscript are complete. Every trained condition has five seeds, evaluated with eight samples per program on 19 validation and 22 held-out test problems, and every discovery is independently audited.
- **Equal examples:** human and mutation training are statistically indistinguishable (test −2.69 pp, 95% CI [−6.17, 0.63]).
- **Equal training-target tokens:** human data are clearly better. In a pre-registered four-new-seed replication on test, mutation − human is −8.58 pp [−14.39, −3.81], p = 1e-4.
- **Equal full-sequence tokens:** the gap is smaller and uncertain.
- **Online RLOO pilot:** it did not improve on SFT.

See [current status](docs/status.md), the [experiment log](docs/experiment-log.md), the [reproduction guide](docs/reproduce.md) and the [release checklist](docs/release-checklist.md).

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

The manuscript in `paper/` uses the Springer LNNS (llncs) format, is 13 pages long, and is synced to Overleaf. It still needs author names, affiliations and a release URL. The repository is private. The code is MIT-licensed (`LICENSE`); upstream data, model and testlib licenses are listed in `docs/release-checklist.md`.

## Demo

`scripts/demo.py` attacks a C++ program on any of the 41 supported held-out problems; `--list` prints them. These problems have a verified judge: a validator, two agreeing accepted references and a checker. The fine-tuned model samples inputs with the evaluation prompt and settings. The unchanged judge checks each one and reports the first input that makes the program give a wrong answer. Requires Docker and a CUDA GPU:

```
PY=../counterexample-search-rl/outputs/local-gpu-env-v1/bin/python
HF_HUB_OFFLINE=1 $PY scripts/demo.py --problem 691_D --example 4 --samples 4   # a recorded human submission
HF_HUB_OFFLINE=1 $PY scripts/demo.py --problem 691_D --program my_solution.cpp
```

Demo results are judge-verified but not independently audited. The sandbox is not hardened for public multi-tenant use.

## Current executable work

See [source-study protocol](docs/source-study-protocol.md) and [measured source audit](reports/source-audit.json). The audit identifies paired C++ source pools and quarantinable exact-label conflicts.

Experiment tracking: https://wandb.ai/mohamedsobhi777/human-bug-transfer
