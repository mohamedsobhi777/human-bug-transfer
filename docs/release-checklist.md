# Release checklist

The repositories stay private until the user decides to publish (AGENTS.md, docs/workflow.md). This list records what a release needs, so the decision can be made quickly. Items marked *verify* have not been checked against primary sources.

## Decisions for the user

- [ ] Publish `human-bug-transfer` and `counterexample-search-rl` (the shared harness it depends on), or a single merged artifact repository.
- [ ] Code license (none selected).
- [ ] Whether to release trained LoRA adapters (about 130 MB each). At minimum this means the human and mutation equal-example seed 20261010 adapters used by the demo.
- [ ] Release URL for the manuscript's reproducibility paragraph (currently `\todo{public URL}`).
- [ ] Author names and affiliations for the manuscript.

## Licenses to verify

- [ ] CodeContests+ (problems, submissions, validators, checkers) — *verify* the dataset license and whether it permits redistributing derived records. Reports contain problem ids, hashes and generated inputs. The `outputs/verified-*` pools (not tracked) contain full submission sources.
- [ ] Qwen3-4B — *verify* the license of the pinned revision `1cfa9a7208912126459214e8b04321603b3df60c` for adapter redistribution.
- [ ] testlib (`../counterexample-search-rl/data/dependencies/testlib`, untracked) — *verify* its license before vendoring it.

## Already in place

- No credentials, cookies or API keys are tracked in either repository. This was checked on 2026-10-21 by file-name and token-pattern scans of all tracked files.
- Run outputs, checkpoints and data downloads are untracked (`outputs/`, `wandb/`, `data/`).
- Frozen protocols (`configs/`), analysis scripts and reports cover every number in the manuscript, and the W&B runs are linked from `docs/status.md`.
- `scripts/demo.py` runs locally. Its Docker sandbox is not hardened for a public multi-tenant service, so a hosted demo would need a separate sandboxing design.

## Before tagging a release

- [ ] Replace absolute or sibling-relative paths (`../counterexample-search-rl`) with the pinned harness dependency.
- [ ] Add a top-level reproduction guide: environment, data download, pool construction, training, k-sample evaluation, analysis.
- [ ] Re-run the test suite in a fresh clone.
