# Fitting and fidelity

## Logic-S

The circuit consumes `[X, t]`. Outcome min/max are learned on training rows;
the scaled targets are fit with factual MSE and mapped back to outcome units.
Validation outcomes are not clipped. The public wrapper calls the same
`ConstrainedRMVSLearner` fitting body as the original array-based runner.

## Logic-T

Each treatment arm gets a separate circuit and outcome min/max transform.
The original T helper uses `ConstrainedRMVEffectLearner` as a scalar-regression
kernel, with quantiles `(0, 1)`, unit weights, and factual MSE. Its validation
targets are clipped to each training arm's outcome range. This asymmetry with
S is preserved. No Robinson target is constructed, despite the private
kernel's historical name. Public prediction is the treated outcome minus the
control outcome, including unequal arm scales and offsets.

## Cross-fitting

All rows supplied to `fit` are development rows. The optional covariate scaler
is fitted once on those rows. Treatment-stratified folds define each member's
training and checkpoint-selection sets. S members use seeds
`seed + 100000*fold`; T adds `10000*arm`. The prediction ensemble is the
arithmetic mean of the original-scale potential outcomes.

For correction, within-arm residual screening and inner greedy CV are run on
the stored held-out predictions. Searches on each outer training subset are
evaluated on the corresponding held-out subset. A final search uses every
development residual and is accepted only when its discovery gate, pooled
acceptance improvement, and complexity margin pass. Foldwise candidate
predictions are evaluated even if that fold's inner gate rejected the candidate;
this matches the source protocol. The final gate governs deployment.

Checkpoint selection uses held-out outcomes, and an OOF prediction for a row
in one fold can come from a base model trained on rows used to assess another
fold's correction. This procedure is not fully nested sample splitting. Its
internal acceptance statistic is a model-selection diagnostic, not an unbiased
estimate of generalization or individualized causal accuracy.

## Symbolic search

The factual correction is `b0 + z @ bz + t*(ba + z @ baz)`.
The fitted contrast correction is `ba + z @ baz`. The search chooses at most
six expressions by default, from at most 48 screened covariates. Screening
scores are maximum absolute within-arm residual correlations. The candidate
coefficient solver and vectorized fold-local projection routines are preserved.
Search folds are clamped to the smaller arm size, with at least two required.

The factual discovery gate compares candidate error with a CV intercept/arm
baseline. It can accept prognostic improvement without demonstrating useful
heterogeneity. `minimum_effect_improvement` is an optional additional diagnostic
gate inherited from the source; its default is disabled. Neither gate proves
causal validity or treatment-effect calibration.

Standalone SR initializes from two arm means fitted on all supplied development
rows. It retains the original pooled CV-only acceptance rule. Single-model
Logic correction additionally uses separately supplied acceptance rows.

## Preprocessing and reproducibility

High-level estimators accept finite numeric matrices. They do not infer
categorical encoding or missing-data policies. By default, single-model scaling
is fitted on training rows, whereas ensemble/SR scaling uses all development
rows. Values outside the fitted range are clipped; all model inputs become
float32. `preprocess=False` lets a study supply a fixed, already transformed
design, as in the paper's archived protocols.

Defaults describe a reusable research API; they are not a complete named
benchmark configuration. To reproduce a particular experiment, also match its
partitions, preprocessing, seeds, objective options, search thresholds, and
device. The original training seed behavior is preserved, including PyTorch RNG
seeding. Thread counts and GPU availability are left to the caller. CPU/GPU and
library-version differences may change training trajectories.

## Certificate scope

Each hardened circuit is compiled, treatment is specialized with exact rational
substitution, and logical normalization is performed with rational arithmetic.
Pruning deletes only branches whose scaled control/treated sensitivities match
throughout the unit box and the full deletion segment. The proof handles
reconvergent branches and clamp crossings conservatively.

Every saved certificate contains the original and retained DAGs and evidence
for each deletion. Loading replays the exact equalities and checks retained
nodes, counts, scales, offsets, preprocessing, and correction. Hashes detect
inconsistent payloads; they are not an authorship signature. A user who changes
the source model has created a different certificate problem.

Logical normalization and contrast pruning are separate stages. Before/after
pruning counts start after normalization. The public exact pruner has zero
budget and the full unit-box domain. Approximate-budget and narrower-domain
experiments remain available through low-level FormulaDAG utilities, with
their own scope and bounds; they are not the same certificate interface.

