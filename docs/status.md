# Current source-transfer state — 2026-10-10

No controlled transfer-training comparison has been completed. The separate paper remains conditional on an independent contribution.

The shared initial human pool contains 441 records on 75 training tasks. A three-epoch human-source development SFT run completed on 439 context-eligible examples; this is a companion-project baseline, not a source-transfer result. Its validation is running.

The validation pool has 114 initial records on 19 tasks; repeated execution retains 112. Two candidates changed eligibility, including an uninitialized-variable program that produced the expected public output only 9/20 times. The training audit retains consistent outcomes for 440/441 candidates; six have variable witness-output tokens. A separate validator probe confirmed a missing solvability constraint on an excluded task. Initial witness verification is not a complete validity or determinism proof.

## Source construction

- Initial 12-task mutation batch: 603 proposals, 481 considered, 37 retained on 10 tasks.
- Initial deterministic matching: 37 human and 37 mutation examples, equal counts per common task. Token volume and difficulty are not yet matched.
- Expanded batch: 2,975 proposals from 63 additional verified accepted parents. Verification is running in the shared repository at `outputs/verified-mutations-rest-v1`.
- The expanded run freezes original human generator argument lists to avoid changing test-generation settings after the parser repair. See `docs/source-study-protocol.md`.
- Model-generated sources remain to be constructed. The initial 441 human records and 37 mutations pass the shared exact-overlap audit against 37,614 held-out source hashes. The export guard is implemented; the expanded batch still needs its retrospective audit. Stability filtering must apply consistently across sources.

Next: complete these audits and source pools, recompute common-task and equal-token selections, then run the controlled transfer comparisons and uncertainty analysis. Broader benchmarks, final-test evaluation, reproducibility release, and the demo remain outstanding. See the shared repository's `docs/status.md` for active job details.

Initial mutation evidence: https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/yqydxr4e
