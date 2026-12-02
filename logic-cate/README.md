# logic-cate

Sparse Riesz–Łukasiewicz logic models for binary-treatment research, restricted
symbolic regression, and exact pruning of fitted treatment contrasts.

This is a standalone extraction of the paper's numerical core. It has three
runtime dependencies: NumPy, scikit-learn, and PyTorch. No benchmark datasets,
result archives, nuisance-model packages, or paper scripts are needed.

The working distribution name is `logic-cate`; the import is `logic_cate`.
Version `0.1.0a1` is a local research preview. It has not been published to PyPI.

## Install

From this folder, using Python 3.11 or later:

```bash
python -m pip install .
python examples/quickstart.py
```

For development, use `python -m pip install -e ".[dev]"` and `python -m pytest`.

## Fit a model

`X` is a finite numeric array of shape `(n, d)`. `treatment` and `outcome` are
vectors of shape `(n,)`. Treatment must be coded 0/1. Outcomes may be continuous
or binary. Encode categorical features and impute missing values before fitting.
Keep your evaluation/test set outside every call to `fit`.

```python
from logic_cate import LogicS, LogicT, LogicConfig

config = LogicConfig(n_clauses=8, k=2, epochs=100, device="cpu")
model = LogicS(config=config, random_state=42)
model.fit(X_train, t_train, y_train,
          validation_data=(X_valid, t_valid, y_valid))

effect = model.predict_effect(X_test)       # mu1 - mu0, in outcome units
outcomes = model.predict_potential_outcomes(X_test)
factual = model.predict_outcome(X_test, t_test)
```

Use `LogicT` for separate arm circuits. `predict(X)` is an alias for
`predict_effect(X)`, not a factual-outcome prediction. Negative effects mean
lower predicted outcomes under treatment; the clinical meaning depends on how
the outcome was coded.

If `validation_data` is omitted, a treatment-stratified 80/20 split is made
inside the supplied development data. The covariate min/max transform is fitted
on the resulting training rows and clips future values to `[0, 1]`. Set
`preprocess=False` to supply your own fixed unit-box representation. The package
never silently reads, partitions, or downloads a dataset.

## Cross-fit ensemble and additive correction

```python
from logic_cate import CrossFittedLogic, SymbolicConfig

model = CrossFittedLogic(
    learner="s", n_splits=3, config=config,
    correction=SymbolicConfig(max_terms=6, max_features=48),
    random_state=42,
).fit(X_development, t_development, y_development)

effect = model.predict_effect(X_test)
base_effect = model.predict_effect(X_test, base_only=True)
print(model.acceptance_)  # factual-loss gate diagnostics
```

Set `learner="t"` for Logic-T. Omit `correction` to fit a base ensemble. Members'
potential outcomes are averaged, then an accepted symbolic correction is added.
No DR or propensity nuisance fits are used.

The ensemble preserves the existing research protocol: a member's held-out
fold is also its early-stopping/checkpoint-selection fold. The residual
predictions are out of gradient training, but **not independent of model
selection**. Correction gating reuses those residuals across folds; it is not
a fully nested external validation estimate. Report generalization on a
separate test set. See [protocol details](docs/protocol.md).

For a single `LogicS` or `LogicT` with `correction=SymbolicConfig(...)`, pass
`discovery_data=(X_d, t_d, y_d)` and `acceptance_data=(X_a, t_a, y_a)` to `fit`.
These are explicit separate partitions, in addition to training and validation.
The library cannot infer whether separately supplied arrays contain overlapping
patients; ensuring disjoint partitions is the caller's responsibility.

## Standalone restricted symbolic regression

```python
from logic_cate import SymbolicRegressor, SymbolicConfig

sr = SymbolicRegressor(config=SymbolicConfig(max_terms=6, max_features=48),
                       random_state=42)
sr.fit(X_development, t_development, y_development)
effect = sr.predict_effect(X_test)
print(sr.search_.correction.expressions)
print(sr.search_.accepted)
```

This is the treatment-structured restricted search from the repository. It
starts with training-arm means, screens within-arm residual correlations,
and greedily fits `[1, z, t, t*z]` with cross-validation and complexity penalties.
Its dictionary contains variables, squares, cubes, sine/cosine, pairwise
products/sums/differences, and bounded exponential interactions. `max_terms`
counts selected expressions, not individual coefficients. Rejected candidates
fall back to the arm means. The search requires at least one nonconstant
candidate; constant-only inputs raise a clear error.

`search_correction(X_unit, t, y, mu0, mu1, ...)` exposes the same search for any
base model. Its `CorrectionSearch` result carries both the proposed correction
and a gate decision. A proposed expression is not automatically an accepted one.
Screening uses within-arm residual correlations, not the largest neural weights.

## Export and certify a contrast

```python
from logic_cate import CertifiedContrast

export = model.export(feature_names=feature_names)
certified = export.prune()
print(certified.nodes_before, certified.nodes_after, certified.error_bound)
print(certified.verify())
certified.save("contrast.json")

loaded = CertifiedContrast.load("contrast.json")  # independently replays evidence
effect = loaded.predict_effect(X_test)
```

The certificate proves zero change in the **exported treatment contrast** over
the full preprocessed unit box. It includes each arm's outcome scale and offset,
arithmetic ensemble averaging, and the unchanged active symbolic correction.
It treats exported floating-point coefficients as exact binary rational values.
Runtime float32 neural predictions and float64 exported evaluations can differ
by roundoff; the zero proof bound is not a promise of bitwise equality to the
neural runtime.

Pruning can alter both arm outputs while preserving their difference.
`CertifiedContrast` therefore provides effect prediction, not replacement
outcome predictions. It does not certify estimated effects against causal truth.
Node counts are distinct base nodes per fold, summed across members; they
exclude preprocessing, outcome transforms, averaging, and symbolic correction.
Some models admit no deletions. That is a valid zero-reduction result.

The JSON snapshot is portable inference and proof data; it is not a resumable
training checkpoint. Refit from your arrays/configuration to train further.

## Build your own model

```python
import torch
from logic_cate import LogicDNF

block = LogicDNF(n_features=10, n_clauses=8, k=2)
truth_values = block(torch.rand(32, 10))
block.harden()
formula = block.compile()[0]
print(formula.to_text())
```

`LogicDNF` is the original PyTorch hard top-k block, with signed weighted
conjunctions, a nonnegative disjunction head, and straight-through gradients.
It exposes required/forbidden literal masks and polarity constraints. `fit_logic`
exposes the existing trainer, including BCE/MSE and sample-weight options.
High-level S/T estimators use factual MSE, including for binary outcomes;
symbolic corrections are not clipped probabilities.

`logic_cate.logic` exports the logic units, `Node`, `FormulaDAG`, and primitive
operators. `logic_cate.interpretation` provides low-level arm/ensemble
decomposition, fitted variable roles, and bounded float-graph pruning.
`PredicateTransformer` converts accepted expressions to train-scaled predicates
for an explicit vocabulary-expansion refit; see
[the composition example](examples/predicate_expansion.py). A refit is a new
model and needs its own assessment and certificate.

Hard top-k constrains literals per clause. It does not guarantee a globally
small feature set or a compact final ensemble. Extracted DAG edges describe
computation, not a discovered structural causal model.

## Scope and provenance

See [protocol](docs/protocol.md), [extraction](docs/extraction.md), and
`SOURCE_PROVENANCE.json`. This package provides the reusable methods; the
separate replication bundle reproduces the paper's dataset-specific protocols.

Before publishing, choose and verify the distribution name, set authorship and
repository links, select a license with the rights holders, and test the desired
Python/PyTorch platform matrix. No license or authorship has been invented for
this extraction. The package currently carries no open-source license grant.


## Correction-only replay

Reuse saved neural predictions without fitting the base again:

```python
from logic_cate import SymbolicConfig, fit_holdout_correction

config = SymbolicConfig(ridge_alpha=0.01, library="interactions")
fitted = fit_holdout_correction(
    X_discovery, t_discovery, y_discovery, mu0_discovery, mu1_discovery,
    acceptance_data=(X_acceptance, t_acceptance, y_acceptance, mu0_acceptance, mu1_acceptance),
    config=config, random_state=42,
)
predictions = fitted.predict_potential_outcomes(X_test, mu0_test, mu1_test)
```

Correction search takes preprocessed numeric features in `[0,1]`.
`fit_crossfit_correction` takes development features, treatment, outcome, and
out-of-fold base predictions. It performs nested correction acceptance and the
final development fit; the caller owns base-model cross-fitting.
`library` is `full`, `quadratic` (variables, squares, products), or
`interactions` (variables and products). Ridge alpha defaults to zero, preserving
OLS behavior. Positive ridge uses pooled training-fold feature scaling and an
unpenalized intercept throughout search and acceptance. Selection still uses
factual outcome loss.

`logic_cate.artifacts` supplies deterministic JSON and numeric NPZ serialization
and SHA-256 verification. The companion paper drivers use public APIs.
