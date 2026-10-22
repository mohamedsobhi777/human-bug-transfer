# Release checklist

The repositories stay private until the user decides to publish (AGENTS.md, docs/workflow.md). This list records what a release needs, so the decision can be made quickly. Items marked *verify* have not been checked against primary sources.

## Decisions for the user

- [ ] (2026-10-22: user chose to stay private for now.) Publish `human-bug-transfer` and `counterexample-search-rl` (the shared harness it depends on), or a single merged artifact repository.
- [x] Code license: MIT.
- [ ] Whether to release trained LoRA adapters (about 130 MB each). At minimum this means the human and mutation equal-example seed 20261010 adapters used by the demo.
- [ ] Release URL for the manuscript's reproducibility paragraph (currently `\todo{public URL}`).
- [ ] Author names and affiliations for the manuscript (the user will add them on Overleaf; pull before any push).

## Upstream licenses (checked 2026-10-21)

- **CodeContests+** (`ByteDance-Seed/Code-Contests-Plus`, `configs/ccplus.json`): the Hugging Face dataset card declares **CC BY 4.0**. A release must credit the dataset and indicate changes. The problems and submissions originate on Codeforces (via CodeContests, also CC BY 4.0; see `../counterexample-search-rl/docs/data-audit.md`). Releasing full submission sources (the untracked `outputs/verified-*` pools) therefore needs attribution and a check of platform-content rights. Releasing problem ids, hashes and generated inputs (what the tracked reports contain) avoids redistributing submissions.
- **Qwen3-4B**: the model card declares **Apache-2.0**. Adapters are derivative weights, so include the license notice and state the modifications.
- **testlib**: the repository is MIT-licensed. The vendored header v0.9.45 grants use, copying, modification and distribution "provided the above notices are retained" and that modifications are noted. Vendor it unmodified with its header.
- [x] Code license: MIT (chosen by the user 2026-10-22; `LICENSE` in both repositories). It covers this project's code only, not the upstream data, model weights or testlib.

## Already in place

- No credentials, cookies or API keys are tracked in either repository. This was checked on 2026-10-21 by file-name and token-pattern scans of all tracked files.
- Run outputs, checkpoints and data downloads are untracked (`outputs/`, `wandb/`, `data/`).
- Frozen protocols (`configs/`), analysis scripts and reports cover every number in the manuscript, and the W&B runs are linked from `docs/status.md`.
- `scripts/demo.py` runs locally. Its Docker sandbox is not hardened for a public multi-tenant service, so a hosted demo would need a separate sandboxing design.

## Before tagging a release

- [ ] Replace absolute or sibling-relative paths (`../counterexample-search-rl`) with the pinned harness dependency.
- [x] Reproduction guide: `docs/reproduce.md` (fresh-clone run still outstanding).
- [ ] Re-run the test suite in a fresh clone (in place on 2026-10-21: 17 passed here; 201 passed, 1 skipped in the harness).
