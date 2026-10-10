# Research protocol — initial version, 2026-10-10

## Question and status

Which training bug sources produce counterexample generators that generalize to real human mistakes on unseen problems?

The user approved starting this research direction and creating its private code and Overleaf projects. Method details remain hypotheses to test. No novelty or performance claim has been established.

## Method

The study compares three training sources: mutations of verified correct programs, model-generated incorrect programs, and authentic incorrect contestant submissions. Every retained incorrect program must compile in the supported environment and have an independently verified failure witness. Compile failures are not treated as semantic bugs. Correctness labels inherited from a platform are treated as evidence to recheck, not as infallible ground truth.

Where possible, all three sources will cover the same training problems. We will control the number of examples per problem, training tokens, model initialization, optimization procedure, and inference budget. Equal-example and equal-token comparisons answer different questions and will be labeled separately. Source mixtures are secondary experiments after pure-source controls.

The primary evaluation uses held-out human submissions from unseen problems. A fixed training recipe will be chosen on validation data. The study will not tune source mixtures on final test performance. Near-duplicate code and overlapping problems across datasets will be checked before training.

## Evaluation

Primary outcomes are problem-averaged verified counterexample discovery and the gap between synthetic-source and human-source training. Results will include input validity and inference cost. Evaluation will use a common execution harness pinned to an immutable version, with the same oracle and validator rules across conditions.

We will audit a subset of bug labels and distinguish labels inferred automatically from labels reviewed by a person. Analyses by algorithm family and bug category will report sample counts and uncertainty; small subgroups will be treated as exploratory. Confidence intervals will be clustered by problem. Actual annotation and data-construction effort will be recorded to assess the practical cost of different training sources.

Potential confounders include differences in bug difficulty, programming language, problem coverage, and the models used to synthesize errors. We will explicitly examine whether conclusions survive matching or stratification on observable factors. Limitations include residual pretraining contamination and incomplete access to authentic contestant histories.

## Milestones

1. Read the closest related work in full and build a contribution/overlap matrix.
2. Audit data availability, licenses, problem overlap, and trustworthy validators/oracles.
3. Freeze a small development pilot and run conventional and untrained-model baselines.
4. Measure token, execution, memory, and wall-clock costs before choosing final model size and run counts.
5. Freeze the main split manifests, metrics, and experiment configurations before training comparisons.
6. Run the controlled study, audit failures, and preserve immutable artifacts.
7. Write results and limitations from logged evidence; release reproducible artifacts and a supported-problem demo when ready.

## Separation from companion paper

This paper studies data provenance and transfer, not a new RL algorithm. It is conditional on a substantial independent dataset or empirical finding; otherwise the study should be folded into the primary paper.

## Resources

RTX 4090 Laptop GPU, approximately USD 700 Nebius credits, and Colab Pro are available. The user is open to expanding compute. Shared Qwen3-4B supervised development baselines have completed on a Colab A100. Both equal-example source conditions and their first validation are complete; all four token-budget training controls are complete and shared validation has started. Current matched sets and token budgets are recorded in `docs/status.md`.

## Initial related work

- CodeHacker: https://arxiv.org/abs/2602.20213
- Test Cases Scaling: https://arxiv.org/abs/2609.03955
- UOJ-Bench: https://proceedings.mlr.press/v306/xu26co.html
- CodeContests data: https://github.com/google-deepmind/code_contests

These are starting points verified during the initial discussion, not a complete literature review.
